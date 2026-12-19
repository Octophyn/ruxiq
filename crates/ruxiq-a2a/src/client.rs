use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use futures_util::{Stream, StreamExt};
use reqwest::Url;
use ruxiq_tools::{Risk, Tool, ToolContext, ToolError, ToolOutput, ToolSpec};
use serde_json::{Value, json};

use crate::error::A2aError;
use crate::server::new_id;
use crate::types::*;

type Result<T> = std::result::Result<T, A2aError>;

/// What `message/send` returns: a task, or (for simple agents) just a message.
#[derive(Debug, Clone, PartialEq)]
pub enum Sent {
    /// The server created a task.
    Task(Task),
    /// The server answered directly.
    Message(Message),
}

/// How to send a message.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct SendOptions {
    /// Continue this conversation.
    pub context_id: Option<String>,
    /// Answer this task, which is waiting for input.
    pub task_id: Option<String>,
    /// Ask the server to answer only when the task has finished.
    pub blocking: bool,
}

impl SendOptions {
    /// Continues the conversation `id`.
    pub fn context(mut self, id: impl Into<String>) -> Self {
        self.context_id = Some(id.into());
        self
    }

    /// Answers the task `id`, which is waiting for input.
    pub fn task(mut self, id: impl Into<String>) -> Self {
        self.task_id = Some(id.into());
        self
    }

    /// Waits for the task to finish before answering.
    pub fn blocking(mut self) -> Self {
        self.blocking = true;
        self
    }
}

/// A connection to a remote A2A agent.
pub struct A2aClient {
    http: reqwest::Client,
    card: AgentCard,
    endpoint: String,
    token: Option<String>,
    next_id: AtomicU64,
}

fn origin(u: &Url) -> String {
    format!(
        "{}://{}:{}",
        u.scheme(),
        u.host_str().unwrap_or(""),
        u.port_or_known_default().unwrap_or(0)
    )
}

/// Follows redirects only within the origin of the original request (at most
/// five): credentials sent as custom headers (`x-api-key`, `api-key`, …) are not
/// stripped by the HTTP client on a redirect, so another host must never get them.
fn same_origin_redirects() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        let same = attempt
            .previous()
            .first()
            .is_some_and(|first| first.origin() == attempt.url().origin());
        if same && attempt.previous().len() <= 5 {
            attempt.follow()
        } else {
            attempt.stop()
        }
    })
}

impl A2aClient {
    /// Reads the agent card under `base_url` (`/.well-known/agent-card.json`, or the older `agent.json`).
    ///
    /// The card names the endpoint to call. A card served from one host that points elsewhere is refused
    /// (a hostile card could aim you at an internal address); use [`connect_trusting_card`](Self::connect_trusting_card)
    /// if the endpoint is legitimately elsewhere.
    pub async fn connect(base_url: &str) -> Result<Self> {
        Self::connect_inner(base_url, None, false).await
    }

    /// Like [`connect`](Self::connect), sending `token` as a bearer token.
    pub async fn connect_with_token(base_url: &str, token: &str) -> Result<Self> {
        Self::connect_inner(base_url, Some(token.to_string()), false).await
    }

    /// Like [`connect`](Self::connect), but follows the card's endpoint wherever it points. Use only for cards you trust.
    pub async fn connect_trusting_card(base_url: &str, token: Option<&str>) -> Result<Self> {
        Self::connect_inner(base_url, token.map(String::from), true).await
    }

    async fn connect_inner(
        base_url: &str,
        token: Option<String>,
        trust_card: bool,
    ) -> Result<Self> {
        // no total timeout on the client: a blocking send lasts as long as the remote task, and a stream as long
        // as it has events. Each request sets its own limit instead.
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .redirect(same_origin_redirects())
            .build()
            .map_err(|e| A2aError::Transport(e.to_string()))?;
        let base = base_url.trim_end_matches('/');
        let mut card: Option<AgentCard> = None;
        let mut last = String::new();
        for path in ["/.well-known/agent-card.json", "/.well-known/agent.json"] {
            let mut req = http.get(format!("{base}{path}")).timeout(RPC_TIMEOUT);
            if let Some(t) = &token {
                req = req.bearer_auth(t);
            }
            match req.send().await {
                Ok(r) if r.status().is_success() => {
                    card = Some(
                        r.json()
                            .await
                            .map_err(|e| A2aError::Card(format!("not a valid agent card: {e}")))?,
                    );
                    break;
                }
                Ok(r) => last = format!("{path}: HTTP {}", r.status()),
                Err(e) => last = format!("{path}: {e}"),
            }
        }
        let card = card.ok_or_else(|| A2aError::Card(format!("no agent card found ({last})")))?;
        let (b, c) = (
            Url::parse(base).map_err(|e| A2aError::Card(e.to_string()))?,
            Url::parse(&card.url)
                .map_err(|e| A2aError::Card(format!("the card's url is invalid: {e}")))?,
        );
        if !trust_card && origin(&b) != origin(&c) {
            return Err(A2aError::Card(format!(
                "the card at {base} points to {}, a different host; refusing to follow it",
                card.url
            )));
        }
        Ok(Self {
            http,
            endpoint: card.url.clone(),
            card,
            token,
            next_id: AtomicU64::new(1),
        })
    }

    /// The remote agent's card.
    pub fn card(&self) -> &AgentCard {
        &self.card
    }

    /// Posts a JSON-RPC call; `limit` bounds the whole exchange, `None` only the connection (for streams).
    async fn post(
        &self,
        method: &str,
        params: Value,
        limit: Option<Duration>,
    ) -> Result<reqwest::Response> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut req = self
            .http
            .post(&self.endpoint)
            .json(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        if let Some(l) = limit {
            req = req.timeout(l);
        }
        if let Some(t) = &self.token {
            req = req.bearer_auth(t);
        }
        let resp = req.send().await.map_err(transport)?;
        if !resp.status().is_success() {
            return Err(A2aError::Transport(format!(
                "the agent answered HTTP {}",
                resp.status()
            )));
        }
        Ok(resp)
    }

    async fn rpc(&self, method: &str, params: Value) -> Result<Value> {
        self.rpc_within(method, params, RPC_TIMEOUT).await
    }

    async fn rpc_within(&self, method: &str, params: Value, limit: Duration) -> Result<Value> {
        let v: Value = self
            .post(method, params, Some(limit))
            .await?
            .json()
            .await
            .map_err(|e| {
                if e.is_timeout() {
                    A2aError::Timeout
                } else {
                    A2aError::Protocol(format!("the answer is not JSON: {e}"))
                }
            })?;
        result_of(v)
    }

    fn message(text: &str, opts: &SendOptions) -> Value {
        let mut m = Message::new(Role::User, text, new_id("msg"));
        m.context_id = opts.context_id.clone();
        m.task_id = opts.task_id.clone();
        json!({"message": m, "configuration": {"blocking": opts.blocking, "acceptedOutputModes": ["text/plain"]}})
    }

    /// Sends `text` (`message/send`).
    pub async fn send(&self, text: &str, opts: &SendOptions) -> Result<Sent> {
        self.send_within(text, opts, RPC_TIMEOUT).await
    }

    async fn send_within(&self, text: &str, opts: &SendOptions, limit: Duration) -> Result<Sent> {
        let v = self
            .rpc_within("message/send", Self::message(text, opts), limit)
            .await?;
        match Event::from_value(v).map_err(A2aError::Protocol)? {
            Event::Task(t) => Ok(Sent::Task(t)),
            Event::Message(m) => Ok(Sent::Message(m)),
            _ => Err(A2aError::Protocol(
                "message/send returned an update, not a task or message".into(),
            )),
        }
    }

    /// Sends and waits for the task to finish (or to need input), polling if the server answered early.
    pub async fn send_and_wait(
        &self,
        text: &str,
        opts: &SendOptions,
        timeout: Duration,
    ) -> Result<Task> {
        let mut o = opts.clone();
        o.blocking = true;
        let deadline = tokio::time::Instant::now() + timeout;
        // the server holds a blocking send until the task is done: the whole wait may go to it
        let mut task = match self.send_within(text, &o, timeout).await? {
            Sent::Task(t) => t,
            Sent::Message(m) => {
                // an agent that answers with a plain message has no task: wrap it
                return Ok(Task {
                    id: m.task_id.clone().unwrap_or_else(|| new_id("task")),
                    context_id: m.context_id.clone().unwrap_or_default(),
                    status: TaskStatus {
                        state: TaskState::Completed,
                        message: Some(m),
                        timestamp: None,
                    },
                    artifacts: vec![],
                    history: vec![],
                    kind: "task".into(),
                });
            }
        };
        while !task.status.state.is_terminal()
            && task.status.state != TaskState::InputRequired
            && task.status.state != TaskState::AuthRequired
        {
            if tokio::time::Instant::now() >= deadline {
                return Err(A2aError::Timeout);
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
            task = self.get_task(&task.id).await?;
        }
        Ok(task)
    }

    /// Reads a task (`tasks/get`).
    pub async fn get_task(&self, id: &str) -> Result<Task> {
        match Event::from_value(self.rpc("tasks/get", json!({"id": id})).await?)
            .map_err(A2aError::Protocol)?
        {
            Event::Task(t) => Ok(t),
            _ => Err(A2aError::Protocol("tasks/get did not return a task".into())),
        }
    }

    /// Cancels a task (`tasks/cancel`).
    pub async fn cancel_task(&self, id: &str) -> Result<Task> {
        match Event::from_value(self.rpc("tasks/cancel", json!({"id": id})).await?)
            .map_err(A2aError::Protocol)?
        {
            Event::Task(t) => Ok(t),
            _ => Err(A2aError::Protocol(
                "tasks/cancel did not return a task".into(),
            )),
        }
    }

    /// Sends and streams what happens: the task, status updates, and artifact updates, ending with a final status.
    pub async fn stream(
        &self,
        text: &str,
        opts: &SendOptions,
    ) -> Result<impl Stream<Item = Result<Event>> + use<>> {
        let resp = self
            .post("message/stream", Self::message(text, opts), None)
            .await?;
        // a server that cannot stream answers with an ordinary JSON-RPC error
        if resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|c| c.starts_with("application/json"))
        {
            let v: Value = resp
                .json()
                .await
                .map_err(|e| A2aError::Protocol(e.to_string()))?;
            return Err(result_of(v)
                .err()
                .unwrap_or(A2aError::Protocol("expected an event stream".into())));
        }
        let mut bytes = resp.bytes_stream();
        Ok(async_stream::try_stream! {
            let mut buf = String::new();
            loop {
                // servers send keep-alives while a task works; silence this long means the connection is dead
                let next = tokio::time::timeout(STREAM_IDLE, bytes.next())
                    .await
                    .map_err(|_| A2aError::Transport(format!("the event stream was silent for {} s", STREAM_IDLE.as_secs())))?;
                let Some(chunk) = next else { break };
                buf.push_str(&String::from_utf8_lossy(&chunk.map_err(|e| A2aError::Transport(e.to_string()))?).replace("\r\n", "\n"));
                while let Some(i) = buf.find("\n\n") {
                    let block: String = buf.drain(..i + 2).collect();
                    let data: String = block.lines().filter_map(|l| l.strip_prefix("data:")).map(str::trim_start).collect::<Vec<_>>().join("\n");
                    if data.is_empty() {
                        continue;
                    }
                    let v: Value = serde_json::from_str(&data).map_err(|e| A2aError::Protocol(format!("a bad event: {e}")))?;
                    yield Event::from_value(result_of(v)?).map_err(A2aError::Protocol)?;
                }
            }
        })
    }
}

/// The limit for ordinary calls (reading the card, `tasks/get`, `tasks/cancel`, a non-blocking send).
const RPC_TIMEOUT: Duration = Duration::from_secs(60);
/// How long an event stream may stay silent (servers send keep-alives every 15 s).
const STREAM_IDLE: Duration = Duration::from_secs(90);

fn transport(e: reqwest::Error) -> A2aError {
    if e.is_timeout() {
        A2aError::Timeout
    } else {
        A2aError::Transport(e.to_string())
    }
}

fn result_of(v: Value) -> Result<Value> {
    if let Some(e) = v.get("error") {
        return Err(A2aError::Rpc {
            code: e["code"].as_i64().unwrap_or(-32000),
            message: e["message"].as_str().unwrap_or("unknown error").to_string(),
        });
    }
    v.get("result")
        .cloned()
        .ok_or_else(|| A2aError::Protocol("the answer has neither result nor error".into()))
}

/// A remote A2A agent used as a tool: input is a task, output is the remote agent's answer.
/// A remote agent that needs input or fails reports that as a tool error the calling model can read.
pub struct A2aTool {
    client: Arc<A2aClient>,
    spec: ToolSpec,
    timeout: Duration,
}

impl A2aTool {
    /// Named after the remote agent's card unless `name` is given; the description comes from the card.
    pub fn new(client: Arc<A2aClient>, name: Option<&str>) -> Self {
        let card = client.card();
        let name = name.map(String::from).unwrap_or_else(|| {
            let n: String = card
                .name
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            n.chars().take(64).collect()
        });
        // the card is written by someone else and goes into a prompt: keep it short
        let mut description: String = card.description.chars().take(600).collect();
        if !card.skills.is_empty() {
            description.push_str(&format!(
                " Skills: {}.",
                card.skills
                    .iter()
                    .map(|s| s.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        let mut spec = ToolSpec::new(
            name,
            description,
            json!({"type": "object", "properties": {"task": {"type": "string", "description": "What you want the remote agent to do, with all the context it needs."}}, "required": ["task"], "additionalProperties": false}),
        );
        spec.tags = vec!["a2a".into(), "agent".into()];
        spec.risk = Risk::Sensitive; // someone else's agent, someone else's rules
        spec.timeout_ms = Some(125_000);
        Self {
            client,
            spec,
            timeout: Duration::from_secs(120),
        }
    }

    /// How long to wait for the remote task to finish (default 120 s).
    pub fn timeout(mut self, t: Duration) -> Self {
        self.timeout = t;
        self.spec.timeout_ms = Some((t + Duration::from_secs(5)).as_millis() as u64);
        self
    }
}

#[async_trait]
impl Tool for A2aTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(
        &self,
        _ctx: &ToolContext,
        input: Value,
    ) -> std::result::Result<ToolOutput, ToolError> {
        let task = input["task"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidInput("`task` must be a string".into()))?;
        let t = self
            .client
            .send_and_wait(task, &SendOptions::default(), self.timeout)
            .await
            .map_err(|e| match e {
                A2aError::Timeout => ToolError::Timeout(self.timeout),
                A2aError::Transport(m) => ToolError::transient(m),
                other => ToolError::failed(other.to_string()),
            })?;
        match t.status.state {
            TaskState::Completed => Ok(ToolOutput::text(t.text())),
            TaskState::InputRequired | TaskState::AuthRequired => Err(ToolError::failed(format!(
                "the remote agent needs more from you before it can continue: {}",
                t.text()
            ))),
            TaskState::Canceled => Err(ToolError::Cancelled),
            state => Err(ToolError::failed(format!(
                "the remote agent ended {state:?}: {}",
                t.text()
            ))),
        }
    }
}
