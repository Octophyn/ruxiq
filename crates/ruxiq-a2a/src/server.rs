//! Serving a Ruxiq agent to other agents over A2A.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures_util::StreamExt;
use ruxiq_agent::{
    Agent, AgentEvent, Decision, RunControl, RunOptions, RunOwner, RunReport, RunState, RunStatus,
    RunStream,
};
use ruxiq_serve::Authenticator;
use ruxiq_tools::Principal;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::store::{InMemoryTasks, TaskRecord, TaskStore};
use crate::types::*;

const TASK_NOT_FOUND: i64 = -32001;
const TASK_NOT_CANCELABLE: i64 = -32002;
const PUSH_NOT_SUPPORTED: i64 = -32003;
const UNSUPPORTED_PART: i64 = -32005;
const INVALID_PARAMS: i64 = -32602;
const METHOD_NOT_FOUND: i64 = -32601;
const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const INTERNAL: i64 = -32603;
/// The server is at its limit of tasks in progress.
const BUSY: i64 = -32000;

static SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) fn new_id(prefix: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{prefix}-{nanos:x}-{}", SEQ.fetch_add(1, Ordering::Relaxed))
}

fn now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // RFC 3339 in UTC without a date library
    let (days, rem) = (secs / 86_400, secs % 86_400);
    let (mut y, mut d) = (1970i64, days as i64);
    loop {
        let len = if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 {
            366
        } else {
            365
        };
        if d < len {
            break;
        }
        d -= len;
        y += 1;
    }
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let months = [
        31,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    let mut m = 0;
    while d >= months[m] {
        d -= months[m];
        m += 1;
    }
    format!(
        "{y:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        m + 1,
        d + 1,
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

struct Inner {
    agent: Arc<Agent>,
    card: AgentCard,
    auth: Option<Arc<dyn Authenticator>>,
    allow_anonymous: bool,
    tasks: Arc<dyn TaskStore>,
    /// Controls of the tasks this process is running.
    controls: Mutex<HashMap<String, RunControl>>,
    max_tasks: usize,
}

/// An A2A server for one agent: publishes its card and answers `message/send`, `message/stream`,
/// `tasks/get` and `tasks/cancel`.
///
/// * A `contextId` is a conversation: later messages with the same id continue it.
/// * A tool call that needs a person's approval puts the task in `input-required`; the client answers with a message
///   naming the `taskId`, either text ("yes" approves, anything else declines) or a data part
///   `{"decisions": [{"call_id": "...", "decision": "approve"}]}`.
/// * Tasks, with their owners, and each context's conversation are kept in a [`TaskStore`]: in memory by default
///   (the newest `max_tasks`), or in SQLite or PostgreSQL with [`task_store`](Self::task_store) so they survive
///   restarts and can be shared by several instances. A running task can be cancelled only through the instance
///   running it.
#[derive(Clone)]
pub struct A2aServer {
    inner: Arc<Inner>,
}

impl A2aServer {
    /// `url` is where this server will be reachable (the JSON-RPC endpoint), published in the card.
    pub fn new(
        agent: Arc<Agent>,
        name: impl Into<String>,
        description: impl Into<String>,
        url: impl Into<String>,
    ) -> Self {
        let card = AgentCard {
            name: name.into(),
            description: description.into(),
            url: url.into(),
            version: "1.0.0".into(),
            protocol_version: PROTOCOL_VERSION.into(),
            capabilities: Capabilities {
                streaming: true,
                push_notifications: false,
                state_transition_history: false,
            },
            default_input_modes: vec!["text/plain".into()],
            default_output_modes: vec!["text/plain".into()],
            skills: vec![],
            security_schemes: None,
            security: None,
        };
        Self {
            inner: Arc::new(Inner {
                agent,
                card,
                auth: None,
                allow_anonymous: false,
                tasks: Arc::new(InMemoryTasks::new()),
                controls: Mutex::new(HashMap::new()),
                max_tasks: 1000,
            }),
        }
    }

    fn edit(mut self, f: impl FnOnce(&mut Inner)) -> Self {
        let inner = Arc::get_mut(&mut self.inner).expect("configure the server before sharing it");
        f(inner);
        self
    }

    /// The version on the card.
    pub fn version(self, v: impl Into<String>) -> Self {
        self.edit(|i| i.card.version = v.into())
    }

    /// Advertises something the agent is good at.
    pub fn skill(self, skill: Skill) -> Self {
        self.edit(|i| i.card.skills.push(skill))
    }

    /// Requires callers to authenticate (bearer token). The card advertises the scheme.
    pub fn authenticator(self, auth: Arc<dyn Authenticator>) -> Self {
        self.edit(|i| {
            i.auth = Some(auth);
            i.card.security_schemes = Some(json!({"bearer": {"type": "http", "scheme": "bearer"}}));
            i.card.security = Some(json!([{"bearer": []}]));
        })
    }

    /// Serves callers without authentication, or whose credentials carry no identity (no subject and no tenant).
    ///
    /// **Off by default**: a server with no [`authenticator`](Self::authenticator) refuses every message with 401 until you either
    /// set one or call this. Anonymous callers run with no permissions and their tasks have no owner, so anyone who can reach
    /// the URL can use the agent. The agent card stays public either way.
    pub fn allow_anonymous(self, allow: bool) -> Self {
        self.edit(|i| i.allow_anonymous = allow)
    }

    /// Keeps at most this many tasks (default 1000); older ones, and conversations only they used, are dropped.
    pub fn max_tasks(self, n: usize) -> Self {
        self.edit(|i| i.max_tasks = n.max(1))
    }

    /// Where tasks and conversations are kept (default: in memory).
    pub fn task_store(self, store: Arc<dyn TaskStore>) -> Self {
        self.edit(|i| i.tasks = store)
    }

    /// The card this server publishes.
    pub fn card(&self) -> &AgentCard {
        &self.inner.card
    }

    /// Routes: the card at `/.well-known/agent-card.json` (also `/.well-known/agent.json`) and JSON-RPC at `/`.
    /// Mount it under a path with `Router::nest`.
    pub fn router(&self) -> Router {
        if self.inner.auth.is_none() && !self.inner.allow_anonymous {
            tracing::error!(agent = %self.inner.card.name, "A2A server has no authenticator: every message will be refused until `authenticator(..)` or `allow_anonymous(true)` is set");
        }
        Router::new()
            .route("/.well-known/agent-card.json", get(card_handler))
            .route("/.well-known/agent.json", get(card_handler))
            .route("/", post(rpc_handler))
            .with_state(self.clone())
    }
}

async fn card_handler(State(s): State<A2aServer>) -> Json<AgentCard> {
    Json(s.inner.card.clone())
}

fn rpc_ok(id: &Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn rpc_err(id: &Value, code: i64, message: impl Into<String>) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
}

struct RpcError(i64, String);

#[derive(Deserialize)]
struct SendParams {
    message: Message,
    #[serde(default)]
    configuration: Option<Configuration>,
}

#[derive(Deserialize, Default)]
struct Configuration {
    #[serde(default)]
    blocking: bool,
    #[serde(default, rename = "historyLength")]
    history_length: Option<usize>,
}

async fn rpc_handler(
    State(s): State<A2aServer>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    let principal = match &s.inner.auth {
        Some(a) => match a.authenticate(&headers).await {
            Ok(p) => p,
            Err(e) => {
                let status = if e.forbidden {
                    StatusCode::FORBIDDEN
                } else {
                    StatusCode::UNAUTHORIZED
                };
                return (status, Json(json!({"error": e.message}))).into_response();
            }
        },
        None if s.inner.allow_anonymous => Principal::anonymous(),
        None => {
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({"error": "this A2A server has no authenticator configured; set one with `authenticator(..)`, or opt in to anonymous access with `allow_anonymous(true)`"})),
            )
                .into_response();
        }
    };
    if !s.inner.allow_anonymous && !ruxiq_serve::has_identity(&principal) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"error": ruxiq_serve::NO_IDENTITY})),
        )
            .into_response();
    }
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return Json(rpc_err(
                &Value::Null,
                PARSE_ERROR,
                format!("not valid JSON: {e}"),
            ))
            .into_response();
        }
    };
    let id = req.get("id").cloned().unwrap_or(Value::Null);
    if req["jsonrpc"] != "2.0" || !req["method"].is_string() {
        return Json(rpc_err(
            &id,
            INVALID_REQUEST,
            "expected a JSON-RPC 2.0 request with a method",
        ))
        .into_response();
    }
    let params = req.get("params").cloned().unwrap_or(Value::Null);
    let method = req["method"].as_str().unwrap_or("").to_string();
    let reply = |r: Result<Value, RpcError>| {
        Json(match r {
            Ok(v) => rpc_ok(&id, v),
            Err(RpcError(c, m)) => rpc_err(&id, c, m),
        })
    };
    match method.as_str() {
        "message/send" => reply(s.send(params, principal).await).into_response(),
        "message/stream" => match s.stream(params, principal).await {
            Ok(rx) => {
                let id = id.clone();
                let events = futures_util::stream::unfold(rx, |mut rx| async {
                    rx.recv().await.map(|e| (e, rx))
                })
                .map(move |e: Event| {
                    Ok::<_, Infallible>(
                        SseEvent::default().data(rpc_ok(&id, e.to_value()).to_string()),
                    )
                });
                Sse::new(events)
                    .keep_alive(KeepAlive::default())
                    .into_response()
            }
            Err(RpcError(c, m)) => Json(rpc_err(&id, c, m)).into_response(),
        },
        "tasks/get" => reply(s.get(params, &principal).await).into_response(),
        "tasks/cancel" => reply(s.cancel(params, &principal).await).into_response(),
        m if m.starts_with("tasks/pushNotificationConfig") => reply(Err(RpcError(
            PUSH_NOT_SUPPORTED,
            "push notifications are not supported".into(),
        )))
        .into_response(),
        other => reply(Err(RpcError(
            METHOD_NOT_FOUND,
            format!("method `{other}` is not supported"),
        )))
        .into_response(),
    }
}

impl A2aServer {
    async fn snapshot(&self, id: &str, history: Option<usize>) -> Result<Option<Task>, RpcError> {
        Ok(self
            .inner
            .tasks
            .get_task(id)
            .await
            .map_err(internal)?
            .map(|r| {
                let mut t = r.task;
                if let Some(n) = history {
                    let skip = t.history.len().saturating_sub(n);
                    t.history.drain(..skip);
                } else {
                    t.history.clear();
                }
                t
            }))
    }

    async fn update(&self, id: &str, f: impl FnOnce(&mut TaskRecord)) -> Result<(), RpcError> {
        if let Some(mut r) = self.inner.tasks.get_task(id).await.map_err(internal)? {
            f(&mut r);
            self.inner.tasks.put_task(&r).await.map_err(internal)?;
        }
        Ok(())
    }

    fn controls(&self) -> std::sync::MutexGuard<'_, HashMap<String, RunControl>> {
        self.inner
            .controls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Reads the message and starts (or resumes) the run. Returns the task id, its context, and the running agent.
    async fn begin(
        &self,
        params: Value,
        principal: Principal,
    ) -> Result<(String, RunStream, Option<Configuration>), RpcError> {
        let p: SendParams = serde_json::from_value(params)
            .map_err(|e| RpcError(INVALID_PARAMS, format!("bad params: {e}")))?;
        if p.message.role != Role::User {
            return Err(RpcError(
                INVALID_PARAMS,
                "only messages with role `user` can be sent".into(),
            ));
        }
        if p.message
            .parts
            .iter()
            .any(|x| matches!(x, Part::File { .. }))
        {
            return Err(RpcError(
                UNSUPPORTED_PART,
                "this agent accepts text and data parts, not files".into(),
            ));
        }
        let text = p.message.text();
        let control = RunControl::new();
        let owner = RunOwner::of(&principal);
        let caller = principal.clone();
        let mut opts = RunOptions::new()
            .control(control.clone())
            .principal(principal);
        let agent = self.inner.agent.clone();

        let store = &self.inner.tasks;
        let (task_id, run) = if let Some(tid) = &p.message.task_id {
            let mut rec = store
                .get_task(tid)
                .await
                .map_err(internal)?
                .filter(|r| r.owner.as_ref().is_none_or(|o| o.permits(&caller)))
                .ok_or_else(|| RpcError(TASK_NOT_FOUND, format!("there is no task `{tid}`")))?;
            if rec.task.status.state != TaskState::InputRequired {
                return Err(RpcError(
                    INVALID_PARAMS,
                    format!(
                        "task `{tid}` is {:?} and cannot take more input; send a new message with its contextId to continue the conversation",
                        rec.task.status.state
                    ),
                ));
            }
            let ctx = rec.task.context_id.clone();
            // taking it means a second answer to the same question finds nothing to resume
            let state = store
                .take_context(&ctx)
                .await
                .map_err(internal)?
                .ok_or_else(|| {
                    RpcError(
                        TASK_NOT_FOUND,
                        "the state of this task is no longer available".into(),
                    )
                })?;
            let decisions = match decisions_from(&p.message, &state) {
                Ok(d) => d,
                Err(e) => {
                    store.put_context(&ctx, &state).await.map_err(internal)?;
                    return Err(e);
                }
            };
            opts.metadata.insert("a2a_context".into(), json!(ctx));
            let run = agent.stream_resume(state, decisions, opts);
            rec.task.status = TaskStatus {
                state: TaskState::Working,
                message: None,
                timestamp: Some(now()),
            };
            rec.task.history.push(p.message.clone());
            store.put_task(&rec).await.map_err(internal)?;
            self.controls().insert(tid.clone(), control);
            (tid.clone(), run)
        } else {
            // tasks in progress are never evicted to make room, so their number is what is bounded
            if self.controls().len() >= self.inner.max_tasks {
                return Err(RpcError(
                    BUSY,
                    format!(
                        "this agent is already working on {} tasks; try again later",
                        self.inner.max_tasks
                    ),
                ));
            }
            let ctx = p
                .message
                .context_id
                .clone()
                .unwrap_or_else(|| new_id("ctx"));
            let prior = store.take_context(&ctx).await.map_err(internal)?;
            // a context belongs to whoever started it; for anyone else it does not exist
            if let Some(s) = &prior
                && !s.accessible_by(&caller)
            {
                store.put_context(&ctx, s).await.map_err(internal)?;
                return Err(RpcError(
                    TASK_NOT_FOUND,
                    format!("there is no context `{ctx}`"),
                ));
            }
            let prior = prior.filter(|s| s.status == RunStatus::Completed);
            opts.metadata.insert("a2a_context".into(), json!(ctx));
            let run = match prior {
                Some(state) => agent.stream_reply(state, text, opts),
                None => agent.stream(text, opts),
            };
            let tid = new_id("task");
            let mut msg = p.message.clone();
            msg.context_id = Some(ctx.clone());
            msg.task_id = Some(tid.clone());
            let task = Task {
                id: tid.clone(),
                context_id: ctx.clone(),
                status: TaskStatus {
                    state: TaskState::Working,
                    message: None,
                    timestamp: Some(now()),
                },
                artifacts: vec![],
                history: vec![msg],
                kind: "task".into(),
            };
            store
                .put_task(&TaskRecord::new(task, owner))
                .await
                .map_err(internal)?;
            self.controls().insert(tid.clone(), control);
            store.prune(self.inner.max_tasks).await.map_err(internal)?;
            (tid, run)
        };
        Ok((task_id, run, p.configuration))
    }

    /// Consumes a run, keeping the task up to date and (optionally) reporting events.
    async fn drive(
        self,
        task_id: String,
        mut run: RunStream,
        tx: Option<mpsc::UnboundedSender<Event>>,
    ) {
        let ctx = match self.snapshot(&task_id, None).await {
            Ok(Some(t)) => t.context_id,
            _ => String::new(),
        };
        let send = |e: Event| {
            if let Some(tx) = &tx {
                let _ = tx.send(e);
            }
        };
        let status_update =
            |state: TaskState, text: Option<String>, is_final: bool, task_id: &str, ctx: &str| {
                Event::Status(StatusUpdate {
                    task_id: task_id.into(),
                    context_id: ctx.into(),
                    status: TaskStatus {
                        state,
                        message: text.map(|t| agent_message(t, task_id, ctx)),
                        timestamp: Some(now()),
                    },
                    is_final,
                    kind: "status-update".into(),
                })
            };
        while let Some(ev) = run.next().await {
            match ev {
                AgentEvent::TextDelta { delta, .. } => send(Event::Artifact(ArtifactUpdate {
                    task_id: task_id.clone(),
                    context_id: ctx.clone(),
                    artifact: Artifact {
                        artifact_id: "answer".into(),
                        name: Some("answer".into()),
                        parts: vec![Part::text(delta)],
                    },
                    append: true,
                    last_chunk: false,
                    kind: "artifact-update".into(),
                })),
                AgentEvent::ToolCallStarted { tool, .. } => send(status_update(
                    TaskState::Working,
                    Some(format!("Using `{tool}`…")),
                    false,
                    &task_id,
                    &ctx,
                )),
                _ => {}
            }
        }
        let report = run.finish().await;
        let (state, message, artifacts, run_state) = match report {
            Ok(r) => outcome(r),
            Err(e) => (TaskState::Failed, Some(e.to_string()), vec![], None),
        };
        if let Some(rs) = run_state
            && let Err(e) = self.inner.tasks.put_context(&ctx, &rs).await
        {
            tracing::error!(task = %task_id, error = %e, "could not save the conversation of an A2A task");
        }
        let saved = self
            .update(&task_id, |r| {
                r.task.status = TaskStatus {
                    state,
                    message: message.clone().map(|t| agent_message(t, &task_id, &ctx)),
                    timestamp: Some(now()),
                };
                if !artifacts.is_empty() {
                    r.task.artifacts = artifacts.clone();
                }
                if let Some(m) = &r.task.status.message {
                    r.task.history.push(m.clone());
                }
            })
            .await;
        if let Err(RpcError(_, e)) = saved {
            tracing::error!(task = %task_id, error = %e, "could not save an A2A task");
        }
        self.controls().remove(&task_id);
        for a in artifacts {
            send(Event::Artifact(ArtifactUpdate {
                task_id: task_id.clone(),
                context_id: ctx.clone(),
                artifact: a,
                append: false,
                last_chunk: true,
                kind: "artifact-update".into(),
            }));
        }
        send(status_update(state, message, true, &task_id, &ctx));
    }

    async fn send(&self, params: Value, principal: Principal) -> Result<Value, RpcError> {
        let (task_id, run, config) = self.begin(params, principal).await?;
        let config = config.unwrap_or_default();
        let handle = tokio::spawn(self.clone().drive(task_id.clone(), run, None));
        if config.blocking {
            let _ = handle.await;
        }
        let task = self
            .snapshot(&task_id, config.history_length)
            .await?
            .ok_or_else(|| RpcError(INTERNAL, "the task disappeared".into()))?;
        Ok(serde_json::to_value(task).unwrap_or_default())
    }

    async fn stream(
        &self,
        params: Value,
        principal: Principal,
    ) -> Result<mpsc::UnboundedReceiver<Event>, RpcError> {
        let (task_id, run, _) = self.begin(params, principal).await?;
        let (tx, rx) = mpsc::unbounded_channel();
        let first = self
            .snapshot(&task_id, Some(1))
            .await?
            .ok_or_else(|| RpcError(INTERNAL, "the task disappeared".into()))?;
        let _ = tx.send(Event::Task(first));
        tokio::spawn(self.clone().drive(task_id, run, Some(tx)));
        Ok(rx)
    }

    async fn get(&self, params: Value, caller: &Principal) -> Result<Value, RpcError> {
        let id = params["id"]
            .as_str()
            .ok_or_else(|| RpcError(INVALID_PARAMS, "`id` is required".into()))?;
        self.check_owner(id, caller).await?;
        let history = params["historyLength"].as_u64().map(|n| n as usize);
        let t = self
            .snapshot(id, history)
            .await?
            .ok_or_else(|| RpcError(TASK_NOT_FOUND, format!("there is no task `{id}`")))?;
        Ok(serde_json::to_value(t).unwrap_or_default())
    }

    /// A task started by someone else looks exactly like a task that does not exist.
    async fn check_owner(&self, id: &str, caller: &Principal) -> Result<TaskRecord, RpcError> {
        match self.inner.tasks.get_task(id).await.map_err(internal)? {
            Some(r) if r.owner.as_ref().is_none_or(|o| o.permits(caller)) => Ok(r),
            _ => Err(RpcError(TASK_NOT_FOUND, format!("there is no task `{id}`"))),
        }
    }

    async fn cancel(&self, params: Value, caller: &Principal) -> Result<Value, RpcError> {
        let id = params["id"]
            .as_str()
            .ok_or_else(|| RpcError(INVALID_PARAMS, "`id` is required".into()))?
            .to_string();
        let rec = self.check_owner(&id, caller).await?;
        let state = rec.task.status.state;
        if state.is_terminal() {
            return Err(RpcError(
                TASK_NOT_CANCELABLE,
                format!("task `{id}` is already {state:?}"),
            ));
        }
        let control = self.controls().get(&id).cloned();
        match control {
            Some(c) => {
                c.cancel();
                // let the run wind down so the answer reflects the outcome
                for _ in 0..100 {
                    if self
                        .snapshot(&id, None)
                        .await?
                        .is_some_and(|t| t.status.state.is_terminal())
                    {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                }
            }
            // waiting for input: nothing is running, so cancelling is just recording it
            None if state == TaskState::InputRequired => {
                self.inner
                    .tasks
                    .take_context(&rec.task.context_id)
                    .await
                    .map_err(internal)?;
                self.update(&id, |r| {
                    r.task.status = TaskStatus {
                        state: TaskState::Canceled,
                        message: None,
                        timestamp: Some(now()),
                    }
                })
                .await?;
            }
            None => {
                return Err(RpcError(
                    TASK_NOT_CANCELABLE,
                    format!(
                        "task `{id}` is running on another instance of this server; cancel it there"
                    ),
                ));
            }
        }
        let t = self
            .snapshot(&id, None)
            .await?
            .ok_or_else(|| RpcError(TASK_NOT_FOUND, format!("there is no task `{id}`")))?;
        Ok(serde_json::to_value(t).unwrap_or_default())
    }
}

fn internal(e: crate::A2aError) -> RpcError {
    RpcError(INTERNAL, e.to_string())
}

fn agent_message(text: String, task_id: &str, ctx: &str) -> Message {
    let mut m = Message::new(Role::Agent, text, new_id("msg"));
    m.task_id = Some(task_id.into());
    m.context_id = Some(ctx.into());
    m
}

type Outcome = (TaskState, Option<String>, Vec<Artifact>, Option<RunState>);

fn outcome(r: RunReport) -> Outcome {
    match &r.status {
        RunStatus::Completed => {
            let text = r.output.clone().unwrap_or_default();
            (
                TaskState::Completed,
                Some(text.clone()),
                vec![Artifact {
                    artifact_id: "answer".into(),
                    name: Some("answer".into()),
                    parts: vec![Part::text(text)],
                }],
                Some(r.state),
            )
        }
        RunStatus::WaitingApproval => {
            let list: Vec<String> = r
                .pending_approvals
                .iter()
                .map(|p| format!("`{}` with {} (because {})", p.tool, p.arguments, p.reason))
                .collect();
            (
                TaskState::InputRequired,
                Some(format!(
                    "Approval needed to run: {}. Reply \"approve\" to allow it, or anything else to decline.",
                    list.join("; ")
                )),
                vec![],
                Some(r.state),
            )
        }
        RunStatus::Cancelled => (
            TaskState::Canceled,
            Some("The task was cancelled.".into()),
            vec![],
            None,
        ),
        RunStatus::Failed { reason } => (TaskState::Failed, Some(reason.clone()), vec![], None),
        other => (
            TaskState::Failed,
            Some(format!("The agent stopped: {other:?}")),
            vec![],
            None,
        ),
    }
}

/// Reads the answer to an approval request: a data part with explicit decisions, or text.
fn decisions_from(m: &Message, state: &RunState) -> Result<Vec<(String, Decision)>, RpcError> {
    for p in &m.parts {
        if let Part::Data { data } = p
            && let Some(list) = data["decisions"].as_array()
        {
            return list
                .iter()
                .map(|d| {
                    let id = d["call_id"]
                        .as_str()
                        .ok_or_else(|| {
                            RpcError(INVALID_PARAMS, "a decision needs a `call_id`".into())
                        })?
                        .to_string();
                    let decision: Decision = serde_json::from_value(d.clone())
                        .map_err(|e| RpcError(INVALID_PARAMS, format!("bad decision: {e}")))?;
                    Ok((id, decision))
                })
                .collect();
        }
    }
    let text = m.text();
    let yes = matches!(
        text.trim()
            .to_lowercase()
            .trim_matches(|c: char| !c.is_alphanumeric()),
        "approve" | "approved" | "yes" | "y" | "ok" | "allow" | "go ahead"
    );
    Ok(state
        .awaiting_approval()
        .iter()
        .map(|c| {
            (
                c.call.id.clone(),
                if yes {
                    Decision::Approve
                } else {
                    Decision::Deny {
                        reason: if text.trim().is_empty() {
                            "declined".into()
                        } else {
                            text.clone()
                        },
                    }
                },
            )
        })
        .collect())
}
