//! The threads API: conversations with graphs.

use std::collections::{BTreeMap, BTreeSet};

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::{Stream, StreamExt};
use ruxiq_graph::{DoubleText, GraphError, GraphInput, RunConfig, StreamMode, Threads};
use ruxiq_tools::{CancelToken, Principal};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};

use crate::server::{ApiError, ApiResult, AppState, Frame, respond};

/// The graphs a server runs and how callers may use them.
#[derive(Clone, Default)]
pub(crate) struct Graphs {
    pub threads: Threads,
    pub require: Option<String>,
    pub edits: bool,
}

pub(crate) fn routes() -> Router<AppState> {
    let t = "/v1/graphs/{graph}/threads/{thread}";
    Router::new()
        .route("/v1/graphs", get(list_graphs))
        .route("/v1/graphs/{graph}", get(describe))
        .route("/v1/graphs/{graph}/threads", get(list_threads).post(create))
        .route(t, delete(remove))
        .route(&format!("{t}/runs"), post(run))
        .route(&format!("{t}/stream"), post(stream))
        .route(&format!("{t}/state"), get(state).post(edit))
        .route(&format!("{t}/history"), get(history))
        .route(&format!("{t}/cancel"), post(cancel))
}

impl From<GraphError> for ApiError {
    fn from(e: GraphError) -> Self {
        let status = match &e {
            GraphError::NotFound(_) => StatusCode::NOT_FOUND,
            GraphError::Request(_) => StatusCode::BAD_REQUEST,
            GraphError::Busy | GraphError::Concurrent => StatusCode::CONFLICT,
            GraphError::NoStore(_) => StatusCode::NOT_IMPLEMENTED,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        };
        ApiError(status, e.to_string())
    }
}

impl AppState {
    /// Who is calling, if they may use this graph.
    async fn graph_caller(&self, headers: &HeaderMap, graph: &str) -> ApiResult<Principal> {
        let needed = match &self.graphs.require {
            Some(t) => Some(t.replace("{graph}", graph)),
            None => self.agent_permission().map(|t| t.replace("{agent}", graph)),
        };
        self.principal_with(headers, needed).await
    }

    fn graph(&self, name: &str) -> ApiResult<&std::sync::Arc<dyn ruxiq_graph::AnyGraph>> {
        self.graphs
            .threads
            .get(name)
            .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("there is no graph `{name}`")))
    }
}

/// Keeps `null` apart from a missing field.
fn present<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(d).map(Some)
}

/// Exactly one of `input`, `resume` and `answers`; none of them continues the thread.
#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct RunBody {
    /// An update to the state, which starts the graph.
    #[serde(deserialize_with = "present")]
    input: Option<Value>,
    /// The answer to the open interrupt.
    #[serde(deserialize_with = "present")]
    resume: Option<Value>,
    /// Answers by interrupt id.
    answers: Option<BTreeMap<String, Value>>,
    checkpoint_id: Option<String>,
    double_text: DoubleText,
    recursion_limit: Option<usize>,
    metadata: Map<String, Value>,
    modes: BTreeSet<StreamMode>,
    interrupt_before: Vec<String>,
    interrupt_after: Vec<String>,
}

impl RunBody {
    fn split(
        self,
        thread: String,
        principal: Principal,
        headers: &HeaderMap,
    ) -> ApiResult<(GraphInput<Value>, RunConfig, DoubleText)> {
        let input = match (self.input, self.resume, self.answers) {
            (Some(i), None, None) => GraphInput::Update(i),
            (None, Some(r), None) => GraphInput::Resume(r),
            (None, None, Some(a)) => GraphInput::ResumeMany(a),
            (None, None, None) => GraphInput::Continue,
            _ => {
                return Err(ApiError(
                    StatusCode::BAD_REQUEST,
                    "send only one of `input`, `resume` and `answers`".into(),
                ));
            }
        };
        let mut cfg = RunConfig::thread(thread)
            .principal(principal)
            .modes(self.modes)
            .interrupt_before(self.interrupt_before)
            .interrupt_after(self.interrupt_after);
        cfg.checkpoint = self.checkpoint_id;
        cfg.recursion_limit = self.recursion_limit;
        cfg.metadata = self.metadata;
        // a caller's trace continues through the graph's agents
        if let Some(tp) = headers.get("traceparent").and_then(|v| v.to_str().ok()) {
            cfg.metadata.insert("traceparent".into(), json!(tp));
        }
        Ok((input, cfg, self.double_text))
    }
}

/// Cancels the run when the client goes away.
struct OnDisconnect(CancelToken, bool);

impl OnDisconnect {
    /// The run ended by itself.
    fn finished(&mut self) {
        self.1 = false;
    }
}

impl Drop for OnDisconnect {
    fn drop(&mut self) {
        if self.1 {
            self.0.cancel();
        }
    }
}

async fn list_graphs(State(st): State<AppState>, headers: HeaderMap) -> ApiResult<Json<Value>> {
    st.principal(&headers).await?;
    Ok(Json(
        json!({"graphs": st.graphs.threads.names().collect::<Vec<_>>()}),
    ))
}

async fn describe(
    State(st): State<AppState>,
    Path(graph): Path<String>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    st.graph_caller(&headers, &graph).await?;
    let g = st.graph(&graph)?;
    Ok(Json(json!({
        "name": g.name(), "nodes": g.node_names(), "mermaid": g.mermaid(),
    })))
}

const MAX_PAGE: usize = 100;

#[derive(Deserialize)]
struct ThreadPage {
    after: Option<String>,
    limit: Option<usize>,
}

async fn list_threads(
    State(st): State<AppState>,
    Path(graph): Path<String>,
    Query(page): Query<ThreadPage>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    let principal = st.graph_caller(&headers, &graph).await?;
    let limit = page.limit.unwrap_or(MAX_PAGE).min(MAX_PAGE);
    let threads = st
        .graph(&graph)?
        .threads(&principal, page.after.as_deref(), limit)
        .await?;
    Ok(Json(json!({"threads": threads})))
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct CreateBody {
    /// Start as a copy of this thread...
    fork: Option<String>,
    /// ...as it was at this checkpoint.
    checkpoint_id: Option<String>,
}

/// Gives a new thread id. Nothing is stored until the thread is run, unless it is a fork.
async fn create(
    State(st): State<AppState>,
    Path(graph): Path<String>,
    headers: HeaderMap,
    body: Option<Json<CreateBody>>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    let principal = st.graph_caller(&headers, &graph).await?;
    let g = st.graph(&graph)?;
    let Json(body) = body.unwrap_or_default();
    let id = Threads::new_thread_id();
    match body.fork {
        Some(from) => {
            let mut cfg = RunConfig::thread(from).principal(principal);
            cfg.checkpoint = body.checkpoint_id;
            g.fork_thread(&cfg, &id).await?;
        }
        None if body.checkpoint_id.is_some() => {
            return Err(ApiError(
                StatusCode::BAD_REQUEST,
                "`checkpoint_id` goes with `fork`".into(),
            ));
        }
        None => {}
    }
    Ok((StatusCode::CREATED, Json(json!({"thread_id": id}))))
}

async fn remove(
    State(st): State<AppState>,
    Path((graph, thread)): Path<(String, String)>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    let principal = st.graph_caller(&headers, &graph).await?;
    st.graph(&graph)?;
    let cfg = RunConfig::thread(thread).principal(principal);
    let deleted = st.graphs.threads.delete_thread(&graph, &cfg).await?;
    Ok(Json(json!({"deleted": deleted})))
}

async fn run(
    State(st): State<AppState>,
    Path((graph, thread)): Path<(String, String)>,
    headers: HeaderMap,
    Json(body): Json<RunBody>,
) -> ApiResult<Json<Value>> {
    let principal = st.graph_caller(&headers, &graph).await?;
    let (input, cfg, policy) = body.split(thread, principal, &headers)?;
    let mut guard = OnDisconnect(cfg.cancel.clone(), st.cancel_on_disconnect);
    let run = st.graphs.threads.run(&graph, input, cfg, policy).await?;
    guard.finished();
    Ok(Json(serde_json::to_value(run).unwrap_or_default()))
}

async fn stream(
    State(st): State<AppState>,
    Path((graph, thread)): Path<(String, String)>,
    headers: HeaderMap,
    Json(body): Json<RunBody>,
) -> ApiResult<Response> {
    let principal = st.graph_caller(&headers, &graph).await?;
    let (input, cfg, policy) = body.split(thread, principal, &headers)?;
    let guard = OnDisconnect(cfg.cancel.clone(), st.cancel_on_disconnect);
    let run = st.graphs.threads.stream(&graph, input, cfg, policy).await?;
    Ok(respond(&headers, frames(run, guard)))
}

fn frames(
    mut run: ruxiq_graph::GraphStream<Value>,
    mut guard: OnDisconnect,
) -> impl Stream<Item = Frame> + Send {
    async_stream::stream! {
        while let Some(ev) = run.next().await {
            yield Frame { name: ev.data.name().into(), data: serde_json::to_string(&ev).unwrap_or_default() };
        }
        let end = run.finish().await;
        guard.finished();
        match end {
            Ok(r) => yield Frame { name: "report".into(), data: serde_json::to_string(&r).unwrap_or_default() },
            Err(e) => yield Frame { name: "error".into(), data: json!({"error": e.to_string()}).to_string() },
        }
    }
}

#[derive(Deserialize)]
struct At {
    checkpoint_id: Option<String>,
}

async fn state(
    State(st): State<AppState>,
    Path((graph, thread)): Path<(String, String)>,
    Query(at): Query<At>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    let principal = st.graph_caller(&headers, &graph).await?;
    let mut cfg = RunConfig::thread(&thread).principal(principal);
    cfg.checkpoint = at.checkpoint_id;
    // someone else's thread looks exactly like one that does not exist
    let snapshot = st.graph(&graph)?.state(&cfg).await?.ok_or_else(|| {
        ApiError(
            StatusCode::NOT_FOUND,
            format!("there is no thread `{thread}`, or no such checkpoint in it"),
        )
    })?;
    Ok(Json(serde_json::to_value(snapshot).unwrap_or_default()))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EditBody {
    update: Value,
    as_node: Option<String>,
    checkpoint_id: Option<String>,
}

async fn edit(
    State(st): State<AppState>,
    Path((graph, thread)): Path<(String, String)>,
    headers: HeaderMap,
    Json(body): Json<EditBody>,
) -> ApiResult<Json<Value>> {
    let principal = st.graph_caller(&headers, &graph).await?;
    if !st.graphs.edits {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            "this server does not allow editing the state of threads".into(),
        ));
    }
    let mut cfg = RunConfig::thread(thread).principal(principal);
    cfg.checkpoint = body.checkpoint_id;
    let snapshot = st
        .graphs
        .threads
        .update_state(&graph, &cfg, body.update, body.as_node.as_deref())
        .await?;
    Ok(Json(serde_json::to_value(snapshot).unwrap_or_default()))
}

#[derive(Deserialize)]
struct HistoryPage {
    /// Only checkpoints with a smaller `seq`.
    before: Option<u64>,
    limit: Option<usize>,
}

async fn history(
    State(st): State<AppState>,
    Path((graph, thread)): Path<(String, String)>,
    Query(page): Query<HistoryPage>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    let principal = st.graph_caller(&headers, &graph).await?;
    let cfg = RunConfig::thread(thread).principal(principal);
    let limit = page.limit.unwrap_or(20).min(MAX_PAGE);
    let history = st.graph(&graph)?.history(&cfg, page.before, limit).await?;
    Ok(Json(json!({"history": history})))
}

async fn cancel(
    State(st): State<AppState>,
    Path((graph, thread)): Path<(String, String)>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    let principal = st.graph_caller(&headers, &graph).await?;
    let cfg = RunConfig::thread(&thread).principal(principal);
    if st.graphs.threads.cancel(&graph, &cfg)? {
        Ok(Json(json!({"cancelled": true})))
    } else {
        Err(ApiError(
            StatusCode::NOT_FOUND,
            format!("no run of thread `{thread}` is in progress here"),
        ))
    }
}
