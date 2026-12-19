use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use ruxiq_agent::{
    Agent, AgentEvent, Decision, RunControl, RunOptions, RunOwner, RunReport, RunState, RunStatus,
    RunStream,
};
use ruxiq_obs::Metrics;
use ruxiq_tools::Principal;

use crate::NO_IDENTITY;
use futures_util::{Stream, StreamExt};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::auth::Authenticator;

type Active = Arc<Mutex<HashMap<String, (String, RunControl, Option<RunOwner>)>>>;

#[derive(Clone)]
pub(crate) struct AppState {
    agents: Arc<BTreeMap<String, Arc<Agent>>>,
    auth: Arc<dyn Authenticator>,
    metrics: Option<Arc<Metrics>>,
    active: Active,
    pub(crate) cancel_on_disconnect: bool,
    require: Option<Arc<str>>,
    allow_anonymous: bool,
    #[cfg(feature = "graph")]
    pub(crate) graphs: crate::graphs::Graphs,
}

/// An HTTP server for agents: run them, stream their events (SSE, NDJSON or WebSocket), answer approval
/// requests, cancel runs, and expose metrics. Every request is authenticated and runs as the principal the
/// [`Authenticator`] returns.
pub struct Server {
    agents: BTreeMap<String, Arc<Agent>>,
    auth: Arc<dyn Authenticator>,
    metrics: Option<Arc<Metrics>>,
    cancel_on_disconnect: bool,
    body_limit: usize,
    mounts: Vec<(String, Router)>,
    require: Option<String>,
    allow_anonymous: bool,
    #[cfg(feature = "graph")]
    graphs: crate::graphs::Graphs,
}

impl Server {
    /// A server with no agents or graphs yet, authenticating requests with `auth`.
    pub fn new(auth: Arc<dyn Authenticator>) -> Self {
        Self {
            agents: BTreeMap::new(),
            auth,
            metrics: None,
            cancel_on_disconnect: true,
            body_limit: 1 << 20,
            mounts: vec![],
            require: None,
            allow_anonymous: false,
            #[cfg(feature = "graph")]
            graphs: Default::default(),
        }
    }

    /// Serves `agent` under `/v1/agents/{name}`.
    pub fn agent(mut self, name: impl Into<String>, agent: Arc<Agent>) -> Self {
        self.agents.insert(name.into(), agent);
        self
    }

    /// Serves `graph` under `/v1/graphs/{name}`, with its own name. It needs a checkpoint store.
    ///
    /// Callers have threads of their own (keyed by tenant and subject) under `/v1/graphs/{name}/threads/{thread}`:
    /// `POST .../runs` and `POST .../stream` to run, `GET .../state` and `GET .../history` to look, `POST .../state` to
    /// edit (off by default, see [`graph_state_edits`](Self::graph_state_edits)), `POST .../cancel`, `DELETE`.
    ///
    /// Clients see the whole state, and may set any of it with their input unless the graph restricts that with
    /// [`StateGraph::client_fields`](ruxiq_graph::StateGraph::client_fields).
    #[cfg(feature = "graph")]
    pub fn graph(mut self, graph: impl ruxiq_graph::AnyGraph + 'static) -> Self {
        self.graphs.threads.add(Arc::new(graph));
        self
    }

    /// Like [`require_permission`](Self::require_permission) for graphs, with `{graph}` for the graph's name. Without it
    /// the permission required for agents applies to graphs too, with the graph's name for `{agent}`.
    #[cfg(feature = "graph")]
    pub fn require_graph_permission(mut self, template: impl Into<String>) -> Self {
        self.graphs.require = Some(template.into());
        self
    }

    /// Lets callers edit the state of their threads (`POST .../state`), which can take the graph past any step or
    /// check. Off by default: switch it on for debugging, or when callers are trusted with it.
    #[cfg(feature = "graph")]
    pub fn graph_state_edits(mut self, allow: bool) -> Self {
        self.graphs.edits = allow;
        self
    }

    /// Exposes these metrics at `GET /metrics` (register the same `Metrics` as an observer on the agents).
    pub fn metrics(mut self, m: Arc<Metrics>) -> Self {
        self.metrics = Some(m);
        self
    }

    /// Whether a streaming run stops when its client disconnects (default yes: nobody is listening).
    pub fn cancel_on_disconnect(mut self, on: bool) -> Self {
        self.cancel_on_disconnect = on;
        self
    }

    /// Largest request body accepted, in bytes (default 1 MiB).
    pub fn body_limit(mut self, bytes: usize) -> Self {
        self.body_limit = bytes;
        self
    }

    /// Requires callers to hold a permission to use an agent (answered with 403 otherwise). `{agent}` stands for
    /// the agent's name, so `"agents:{agent}:run"` gives each agent its own permission, and a principal with
    /// `*` may use all of them.
    pub fn require_permission(mut self, template: impl Into<String>) -> Self {
        self.require = Some(template.into());
        self
    }

    /// Accepts callers whose credentials carry **no identity** (neither a subject nor a tenant).
    ///
    /// By default such a caller is refused with 403: their runs would have no owner, so anyone could read, approve or
    /// cancel them. Allow it only for local development or when every caller is equally trusted.
    pub fn allow_anonymous(mut self, allow: bool) -> Self {
        self.allow_anonymous = allow;
        self
    }

    /// Serves another router under `path` (for example an A2A server). It does its own authentication.
    pub fn mount(mut self, path: impl Into<String>, router: Router) -> Self {
        self.mounts.push((path.into(), router));
        self
    }

    /// The API as an axum `Router`, to mount in your own application.
    pub fn router(self) -> Router {
        let mounts = self.mounts;
        let state = AppState {
            agents: Arc::new(self.agents),
            auth: self.auth,
            metrics: self.metrics,
            active: Active::default(),
            cancel_on_disconnect: self.cancel_on_disconnect,
            require: self.require.map(Into::into),
            allow_anonymous: self.allow_anonymous,
            #[cfg(feature = "graph")]
            graphs: self.graphs,
        };
        let app = Router::new()
            .route("/healthz", get(|| async { "ok" }))
            .route("/metrics", get(metrics))
            .route("/v1/agents", get(list_agents))
            .route("/v1/agents/{name}/run", post(run))
            .route("/v1/agents/{name}/stream", post(stream))
            .route("/v1/agents/{name}/ws", get(ws))
            .route("/v1/agents/{name}/runs/{id}", get(get_run))
            .route("/v1/agents/{name}/runs/{id}/approvals", post(approvals))
            .route("/v1/agents/{name}/runs/{id}/cancel", post(cancel));
        #[cfg(feature = "graph")]
        let app = app.merge(crate::graphs::routes());
        let mut app = app
            .layer(DefaultBodyLimit::max(self.body_limit))
            .with_state(state);
        for (path, router) in mounts {
            app = app.nest(&path, router);
        }
        app
    }

    /// Serves until the process ends.
    pub async fn serve(self, listener: tokio::net::TcpListener) -> std::io::Result<()> {
        axum::serve(listener, self.router()).await
    }

    /// Serves until `shutdown` completes, letting requests in flight finish.
    pub async fn serve_with_shutdown(
        self,
        listener: tokio::net::TcpListener,
        shutdown: impl std::future::Future<Output = ()> + Send + 'static,
    ) -> std::io::Result<()> {
        axum::serve(listener, self.router())
            .with_graceful_shutdown(shutdown)
            .await
    }

    /// Serves over TLS until the process ends. The configuration is loaded (and checked) before serving starts.
    #[cfg(feature = "tls")]
    pub async fn serve_tls(
        self,
        listener: tokio::net::TcpListener,
        tls: &crate::TlsConfig,
    ) -> std::io::Result<()> {
        let listener = crate::TlsListener::new(listener, tls)?;
        axum::serve(listener, self.router()).await
    }

    /// Serves over TLS until `shutdown` completes, letting requests in flight finish.
    #[cfg(feature = "tls")]
    pub async fn serve_tls_with_shutdown(
        self,
        listener: tokio::net::TcpListener,
        tls: &crate::TlsConfig,
        shutdown: impl std::future::Future<Output = ()> + Send + 'static,
    ) -> std::io::Result<()> {
        let listener = crate::TlsListener::new(listener, tls)?;
        axum::serve(listener, self.router())
            .with_graceful_shutdown(shutdown)
            .await
    }

    /// Serves on any [`axum::serve::Listener`] (a Unix socket, a custom TLS stack…) until `shutdown` completes.
    pub async fn serve_on<L>(
        self,
        listener: L,
        shutdown: impl std::future::Future<Output = ()> + Send + 'static,
    ) -> std::io::Result<()>
    where
        L: axum::serve::Listener,
        L::Addr: std::fmt::Debug,
    {
        axum::serve(listener, self.router())
            .with_graceful_shutdown(shutdown)
            .await
    }

    /// Binds a TCP listener for [`serve`](Self::serve).
    pub async fn bind(addr: SocketAddr) -> std::io::Result<tokio::net::TcpListener> {
        tokio::net::TcpListener::bind(addr).await
    }
}

// ------------------------------------------------------------------ errors and helpers

pub(crate) struct ApiError(pub StatusCode, pub String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": self.1}))).into_response()
    }
}

pub(crate) type ApiResult<T> = Result<T, ApiError>;

impl AppState {
    pub(crate) async fn principal(&self, headers: &HeaderMap) -> ApiResult<Principal> {
        let principal = self.auth.authenticate(headers).await.map_err(|e| {
            ApiError(
                if e.forbidden {
                    StatusCode::FORBIDDEN
                } else {
                    StatusCode::UNAUTHORIZED
                },
                e.message,
            )
        })?;
        if !self.allow_anonymous && !crate::has_identity(&principal) {
            return Err(ApiError(StatusCode::FORBIDDEN, NO_IDENTITY.into()));
        }
        Ok(principal)
    }

    /// Authenticates, then checks the caller may use `agent` if a permission is required.
    async fn principal_for(&self, headers: &HeaderMap, agent: &str) -> ApiResult<Principal> {
        let needed = self.require.as_ref().map(|t| t.replace("{agent}", agent));
        self.principal_with(headers, needed).await
    }

    /// Authenticates, then checks the caller holds the permission, if one is needed.
    pub(crate) async fn principal_with(
        &self,
        headers: &HeaderMap,
        needed: Option<String>,
    ) -> ApiResult<Principal> {
        let principal = self.principal(headers).await?;
        if let Some(needed) = needed
            && principal.missing(std::slice::from_ref(&needed)).is_some()
        {
            return Err(ApiError(
                StatusCode::FORBIDDEN,
                format!("this request needs the permission `{needed}`"),
            ));
        }
        Ok(principal)
    }

    /// The permission template for agents.
    #[cfg(feature = "graph")]
    pub(crate) fn agent_permission(&self) -> Option<&str> {
        self.require.as_deref()
    }

    fn agent(&self, name: &str) -> ApiResult<Arc<Agent>> {
        self.agents
            .get(name)
            .cloned()
            .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("there is no agent `{name}`")))
    }

    fn options(
        &self,
        principal: Principal,
        headers: &HeaderMap,
        metadata: Option<Value>,
        control: RunControl,
    ) -> RunOptions {
        let mut opts = RunOptions::new().control(control).principal(principal);
        if let Some(Value::Object(m)) = metadata {
            opts.metadata = m;
        }
        // a caller's trace continues through the agent's spans
        if let Some(tp) = headers.get("traceparent").and_then(|v| v.to_str().ok()) {
            opts.metadata.insert("traceparent".into(), json!(tp));
        }
        opts
    }
}

fn report_json(r: &RunReport) -> Value {
    json!({
        "run_id": r.run_id, "status": r.status, "output": r.output,
        "pending_approvals": r.pending_approvals, "usage": r.usage, "steps": r.steps,
    })
}

fn event_name(e: &AgentEvent) -> String {
    serde_json::to_value(e)
        .ok()
        .and_then(|v| v["event"].as_str().map(String::from))
        .unwrap_or_else(|| "event".into())
}

#[derive(Deserialize)]
struct RunBody {
    input: String,
    metadata: Option<Value>,
}

// ------------------------------------------------------------------ plain endpoints

async fn list_agents(State(st): State<AppState>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    st.principal(&headers).await?;
    Ok(Json(
        json!({"agents": st.agents.keys().collect::<Vec<_>>()}),
    ))
}

async fn metrics(State(st): State<AppState>, headers: HeaderMap) -> ApiResult<Response> {
    st.principal(&headers).await?;
    let Some(m) = &st.metrics else {
        return Err(ApiError(
            StatusCode::NOT_FOUND,
            "metrics are not enabled".into(),
        ));
    };
    Ok((
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        m.render_prometheus(),
    )
        .into_response())
}

async fn run(
    State(st): State<AppState>,
    Path(name): Path<String>,
    headers: HeaderMap,
    Json(body): Json<RunBody>,
) -> ApiResult<Json<Value>> {
    let principal = st.principal_for(&headers, &name).await?;
    let agent = st.agent(&name)?;
    let opts = st.options(principal, &headers, body.metadata, RunControl::new());
    let report = agent
        .run_with(body.input, opts)
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(report_json(&report)))
}

async fn get_run(
    State(st): State<AppState>,
    Path((name, id)): Path<(String, String)>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    let principal = st.principal_for(&headers, &name).await?;
    let state = load(&st, &name, &id, &principal).await?;
    Ok(Json(json!({
        "run_id": state.run_id, "status": state.status, "output": state.output,
        "usage": state.usage, "timeline": state.timeline(),
        "pending_approvals": state.awaiting_approval().iter().map(|p| json!({"call_id": p.call.id, "tool": p.call.name, "arguments": p.call.arguments})).collect::<Vec<_>>(),
    })))
}

async fn load(st: &AppState, name: &str, id: &str, caller: &Principal) -> ApiResult<RunState> {
    let agent = st.agent(name)?;
    match agent.load_run(id).await {
        // someone else's run looks exactly like a run that does not exist
        Ok(Some(s)) if s.accessible_by(caller) => Ok(s),
        Ok(Some(_)) => Err(ApiError(
            StatusCode::NOT_FOUND,
            format!("there is no saved run `{id}`"),
        )),
        Ok(None) => Err(ApiError(
            StatusCode::NOT_FOUND,
            format!("there is no saved run `{id}`"),
        )),
        Err(ruxiq_agent::AgentError::Config(m)) => Err(ApiError(StatusCode::NOT_IMPLEMENTED, m)),
        Err(e) => Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())),
    }
}

#[derive(Deserialize)]
struct ApprovalBody {
    decisions: Vec<ApprovalItem>,
}

#[derive(Deserialize)]
struct ApprovalItem {
    call_id: String,
    #[serde(flatten)]
    decision: Decision,
}

async fn approvals(
    State(st): State<AppState>,
    Path((name, id)): Path<(String, String)>,
    headers: HeaderMap,
    Json(body): Json<ApprovalBody>,
) -> ApiResult<Json<Value>> {
    let principal = st.principal_for(&headers, &name).await?;
    let state = load(&st, &name, &id, &principal).await?;
    let agent = st.agent(&name)?;
    let opts = st.options(principal, &headers, None, RunControl::new());
    let decisions = body
        .decisions
        .into_iter()
        .map(|d| (d.call_id, d.decision))
        .collect();
    match agent.resume(state, decisions, opts).await {
        Ok(report) => Ok(Json(report_json(&report))),
        Err(ruxiq_agent::AgentError::State(m)) => Err(ApiError(StatusCode::CONFLICT, m)),
        Err(e) => Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())),
    }
}

async fn cancel(
    State(st): State<AppState>,
    Path((name, id)): Path<(String, String)>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    let principal = st.principal_for(&headers, &name).await?;
    let control = st
        .active
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id)
        .filter(|(agent, _, owner)| {
            *agent == name && owner.as_ref().is_none_or(|o| o.permits(&principal))
        })
        .map(|(_, c, _)| c.clone());
    match control {
        Some(c) => {
            c.cancel();
            Ok(Json(json!({"cancelled": true})))
        }
        None => {
            // maybe another instance is running it: ask through the shared run store
            let agent = st.agent(&name)?;
            let running = matches!(agent.load_run(&id).await, Ok(Some(s)) if s.accessible_by(&principal) && s.status == ruxiq_agent::RunStatus::Running);
            if running && matches!(agent.request_cancel(&id).await, Ok(true)) {
                return Ok(Json(json!({"cancelled": true, "requested": true})));
            }
            Err(ApiError(
                StatusCode::NOT_FOUND,
                format!("run `{id}` is not in progress"),
            ))
        }
    }
}

// ------------------------------------------------------------------ streaming

pub(crate) struct Frame {
    pub name: String,
    pub data: String,
}

/// Cancels the run when the client goes away, and forgets the run when it ends.
struct RunGuard {
    control: RunControl,
    active: Active,
    run_id: Option<String>,
    cancel: bool,
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        if let Some(id) = &self.run_id {
            self.active
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(id);
        }
        if self.cancel {
            self.control.cancel();
        }
    }
}

fn frames(
    st: AppState,
    agent_name: String,
    mut run: RunStream,
    control: RunControl,
    owner: Option<RunOwner>,
) -> impl Stream<Item = Frame> + Send {
    async_stream::stream! {
        let mut guard = RunGuard { control: control.clone(), active: st.active.clone(), run_id: None, cancel: st.cancel_on_disconnect };
        while let Some(ev) = run.next().await {
            if let AgentEvent::RunStarted { run_id, .. } = &ev {
                st.active.lock().unwrap_or_else(|e| e.into_inner()).insert(run_id.clone(), (agent_name.clone(), control.clone(), owner.clone()));
                guard.run_id = Some(run_id.clone());
            }
            yield Frame { name: event_name(&ev), data: serde_json::to_string(&ev).unwrap_or_default() };
        }
        match run.finish().await {
            Ok(report) => yield Frame { name: "report".into(), data: report_json(&report).to_string() },
            Err(e) => yield Frame { name: "error".into(), data: json!({"error": e.to_string()}).to_string() },
        }
        guard.cancel = false; // finished by itself
    }
}

async fn stream(
    State(st): State<AppState>,
    Path(name): Path<String>,
    headers: HeaderMap,
    Json(body): Json<RunBody>,
) -> ApiResult<Response> {
    let principal = st.principal_for(&headers, &name).await?;
    let agent = st.agent(&name)?;
    let control = RunControl::new();
    let owner = RunOwner::of(&principal);
    let opts = st.options(principal, &headers, body.metadata, control.clone());
    let run = agent.stream(body.input, opts);
    let frames = frames(st, name, run, control, owner);
    Ok(respond(&headers, frames))
}

/// Sends frames as Server-Sent Events, or as NDJSON if the client asks for it.
pub(crate) fn respond(
    headers: &HeaderMap,
    frames: impl Stream<Item = Frame> + Send + 'static,
) -> Response {
    let ndjson = headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|a| a.contains("application/x-ndjson"));
    if ndjson {
        let lines = frames.map(|f| {
            // one JSON object per line; the report is tagged like the events
            let line = if f.name == "report" || f.name == "error" {
                let mut v: Value = serde_json::from_str(&f.data).unwrap_or(Value::Null);
                v["event"] = json!(f.name);
                v.to_string()
            } else {
                f.data
            };
            Ok::<_, Infallible>(format!("{line}\n"))
        });
        let mut resp = Response::new(Body::from_stream(lines));
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/x-ndjson"),
        );
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        return resp;
    }
    let events = frames.map(|f| Ok::<_, Infallible>(Event::default().event(f.name).data(f.data)));
    Sse::new(events)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

// ------------------------------------------------------------------ websocket

/// Messages a WebSocket client sends.
#[derive(Deserialize, Default)]
struct ClientMsg {
    /// A new message: starts a run, or continues the conversation after a finished one.
    input: Option<String>,
    /// Answers to approval requests of a run that is waiting.
    decisions: Option<Vec<ApprovalItem>>,
    #[serde(default)]
    cancel: bool,
}

async fn ws(
    upgrade: WebSocketUpgrade,
    State(st): State<AppState>,
    Path(name): Path<String>,
    headers: HeaderMap,
) -> ApiResult<Response> {
    let principal = st.principal_for(&headers, &name).await?;
    let agent = st.agent(&name)?;
    let traceparent = headers
        .get("traceparent")
        .and_then(|v| v.to_str().ok())
        .map(String::from);
    Ok(upgrade
        .on_upgrade(move |socket| ws_session(socket, st, name, agent, principal, traceparent)))
}

async fn send(socket: &mut WebSocket, v: &Value) -> bool {
    socket
        .send(Message::Text(v.to_string().into()))
        .await
        .is_ok()
}

async fn ws_session(
    mut socket: WebSocket,
    st: AppState,
    name: String,
    agent: Arc<Agent>,
    principal: Principal,
    traceparent: Option<String>,
) {
    let mut last: Option<RunState> = None;
    while let Some(Ok(frame)) = socket.recv().await {
        let Message::Text(text) = frame else {
            if matches!(frame, Message::Close(_)) {
                return;
            }
            continue;
        };
        let msg: ClientMsg = match serde_json::from_str(&text) {
            Ok(m) => m,
            Err(e) => {
                if !send(
                    &mut socket,
                    &json!({"event": "error", "error": format!("bad message: {e}")}),
                )
                .await
                {
                    return;
                }
                continue;
            }
        };
        let control = RunControl::new();
        let mut opts = RunOptions::new()
            .control(control.clone())
            .principal(principal.clone());
        if let Some(tp) = &traceparent {
            opts.metadata.insert("traceparent".into(), json!(tp));
        }
        let mut run = match (msg.input, msg.decisions, last.take()) {
            (Some(input), None, Some(state)) if state.status == RunStatus::Completed => {
                agent.stream_reply(state, input, opts)
            }
            (Some(input), None, _) => agent.stream(input, opts),
            (None, Some(decisions), Some(state)) if state.status == RunStatus::WaitingApproval => {
                agent.stream_resume(
                    state,
                    decisions
                        .into_iter()
                        .map(|d| (d.call_id, d.decision))
                        .collect(),
                    opts,
                )
            }
            (None, Some(_), _) => {
                if !send(
                    &mut socket,
                    &json!({"event": "error", "error": "no run is waiting for approval"}),
                )
                .await
                {
                    return;
                }
                continue;
            }
            (None, None, state) => {
                last = state;
                if msg.cancel {
                    continue; // nothing is running between turns
                }
                if !send(
                    &mut socket,
                    &json!({"event": "error", "error": "send `input` or `decisions`"}),
                )
                .await
                {
                    return;
                }
                continue;
            }
            (Some(_), Some(_), state) => {
                last = state;
                if !send(&mut socket, &json!({"event": "error", "error": "send either `input` or `decisions`, not both"})).await {
                    return;
                }
                continue;
            }
        };
        let mut guard = RunGuard {
            control: control.clone(),
            active: st.active.clone(),
            run_id: None,
            cancel: true,
        };
        loop {
            tokio::select! {
                ev = run.next() => match ev {
                    Some(ev) => {
                        if let AgentEvent::RunStarted { run_id, .. } = &ev {
                            st.active.lock().unwrap_or_else(|e| e.into_inner()).insert(run_id.clone(), (name.clone(), control.clone(), RunOwner::of(&principal)));
                            guard.run_id = Some(run_id.clone());
                        }
                        if !send(&mut socket, &serde_json::to_value(&ev).unwrap_or_default()).await {
                            return; // the guard cancels the run
                        }
                    }
                    None => break,
                },
                incoming = socket.recv() => match incoming {
                    Some(Ok(Message::Text(t))) => {
                        if serde_json::from_str::<ClientMsg>(&t).is_ok_and(|m| m.cancel) {
                            control.cancel();
                        }
                    }
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => return,
                    _ => {}
                },
            }
        }
        match run.finish().await {
            Ok(report) => {
                let mut v = report_json(&report);
                v["event"] = json!("report");
                last = Some(report.state);
                if !send(&mut socket, &v).await {
                    return;
                }
            }
            Err(e) => {
                if !send(
                    &mut socket,
                    &json!({"event": "error", "error": e.to_string()}),
                )
                .await
                {
                    return;
                }
            }
        }
        guard.cancel = false;
    }
}
