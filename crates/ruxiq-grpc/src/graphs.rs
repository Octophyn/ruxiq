//! The threads API: conversations with graphs.

use std::pin::Pin;
use std::sync::Arc;

use futures_util::{Stream, StreamExt};
use ruxiq_graph::{
    AnyGraph, DoubleText, GraphError, GraphInput, RunConfig, Snapshot, StreamMode, Threads,
};
use ruxiq_tools::{CancelToken, Principal};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tonic::metadata::MetadataMap;
use tonic::{Request, Response, Status};

use crate::pb;
use crate::server::Inner;

/// The graphs a server runs and how callers may use them.
#[derive(Default)]
pub(crate) struct Graphs {
    pub threads: Threads,
    pub require: Option<String>,
    pub edits: bool,
}

/// The gRPC service for graphs, made by [`GrpcServer::into_services`](crate::GrpcServer::into_services).
#[derive(Clone)]
pub struct GraphApi {
    pub(crate) inner: Arc<Inner>,
}

type Reply<T> = Result<Response<T>, Status>;
type EventStream = Pin<Box<dyn Stream<Item = Result<pb::GraphEvent, Status>> + Send>>;

const MAX_PAGE: usize = 100;

fn status(e: GraphError) -> Status {
    let text = e.to_string();
    match e {
        GraphError::NotFound(_) => Status::not_found(text),
        GraphError::Request(_) => Status::invalid_argument(text),
        GraphError::Busy | GraphError::Concurrent => Status::aborted(text),
        GraphError::NoStore(_) => Status::unimplemented(text),
        _ => Status::internal(text),
    }
}

fn json<T: DeserializeOwned>(field: &str, text: &str) -> Result<T, Status> {
    serde_json::from_str(text)
        .map_err(|e| Status::invalid_argument(format!("`{field}` is not valid: {e}")))
}

fn some(s: String) -> Option<String> {
    Some(s).filter(|s| !s.is_empty())
}

/// The snake_case name of a serde enum without data.
fn name(v: impl serde::Serialize) -> String {
    serde_json::to_value(v)
        .ok()
        .and_then(|v| v.as_str().map(String::from))
        .unwrap_or_default()
}

fn interrupts(list: Vec<ruxiq_graph::Interrupt>) -> Vec<pb::Interrupt> {
    list.into_iter()
        .map(|i| pb::Interrupt {
            id: i.id,
            node: i.node,
            payload_json: i.payload.to_string(),
            rejected: i.rejected.unwrap_or_default(),
        })
        .collect()
}

fn report(r: ruxiq_graph::GraphRun<Value>) -> pb::GraphRun {
    pb::GraphRun {
        status: name(r.status),
        state_json: r.state.to_string(),
        interrupts: interrupts(r.interrupts),
        next: r.next,
        steps: r.steps as u32,
        thread_id: r.thread_id.unwrap_or_default(),
        checkpoint_id: r.checkpoint_id.unwrap_or_default(),
    }
}

fn thread_state(s: Snapshot<Value>) -> pb::ThreadState {
    pb::ThreadState {
        state_json: s.state.to_string(),
        next: s.next,
        interrupts: interrupts(s.interrupts),
        errors: s.errors.into_iter().collect(),
        checkpoint_id: s.checkpoint_id,
        parent_id: s.parent_id.unwrap_or_default(),
        seq: s.seq,
        step: s.step,
        source: name(s.source),
        created_ms: s.created_ms,
    }
}

fn thread(id: String, principal: Principal) -> Result<RunConfig, Status> {
    if id.is_empty() {
        return Err(Status::invalid_argument("`thread_id` is missing"));
    }
    Ok(RunConfig::thread(id).principal(principal))
}

/// What a run request asks for.
fn split(
    r: pb::RunThreadRequest,
    principal: Principal,
    md: &MetadataMap,
) -> Result<(String, GraphInput<Value>, RunConfig, DoubleText), Status> {
    use pb::run_thread_request::Action;
    let input = match &r.action {
        Some(Action::InputJson(j)) => GraphInput::Update(json("input_json", j)?),
        Some(Action::ResumeJson(j)) => GraphInput::Resume(json("resume_json", j)?),
        Some(Action::AnswersJson(j)) => GraphInput::ResumeMany(json("answers_json", j)?),
        None => GraphInput::Continue,
    };
    let policy = match r.double_text.as_str() {
        "" => DoubleText::default(),
        p => serde_json::from_value(json!(p)).map_err(|_| {
            Status::invalid_argument(
                "`double_text` is not one of reject, enqueue, interrupt, rollback",
            )
        })?,
    };
    let modes = r
        .modes
        .iter()
        .map(|m| m.parse::<StreamMode>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(Status::invalid_argument)?;
    let mut cfg = thread(r.thread_id, principal)?
        .modes(modes)
        .interrupt_before(r.interrupt_before)
        .interrupt_after(r.interrupt_after);
    cfg.checkpoint = some(r.checkpoint_id);
    cfg.recursion_limit = Some(r.recursion_limit as usize).filter(|n| *n > 0);
    if !r.metadata_json.is_empty() {
        cfg.metadata = json("metadata_json", &r.metadata_json)?;
    }
    if let Some(tp) = md.get("traceparent").and_then(|v| v.to_str().ok()) {
        cfg.metadata.insert("traceparent".into(), json!(tp));
    }
    Ok((r.graph, input, cfg, policy))
}

/// Cancels the run when the client goes away.
struct OnDisconnect(Option<CancelToken>);

impl OnDisconnect {
    fn finished(&mut self) {
        self.0 = None;
    }
}

impl Drop for OnDisconnect {
    fn drop(&mut self) {
        if let Some(t) = &self.0 {
            t.cancel();
        }
    }
}

impl GraphApi {
    async fn caller(&self, md: &MetadataMap, graph: &str) -> Result<Principal, Status> {
        let needed = match &self.inner.graphs.require {
            Some(t) => Some(t.replace("{graph}", graph)),
            None => self.inner.agent_permission(graph),
        };
        self.inner.authorize_with(md, needed).await
    }

    fn threads(&self) -> &Threads {
        &self.inner.graphs.threads
    }

    fn graph(&self, name: &str) -> Result<&Arc<dyn AnyGraph>, Status> {
        self.threads()
            .get(name)
            .ok_or_else(|| Status::not_found(format!("there is no graph `{name}`")))
    }
}

#[tonic::async_trait]
impl pb::graph_service_server::GraphService for GraphApi {
    async fn list_graphs(
        &self,
        r: Request<pb::ListGraphsRequest>,
    ) -> Reply<pb::ListGraphsResponse> {
        self.inner.authorize_with(r.metadata(), None).await?;
        Ok(Response::new(pb::ListGraphsResponse {
            graphs: self.threads().names().map(String::from).collect(),
        }))
    }

    async fn list_threads(
        &self,
        r: Request<pb::ListThreadsRequest>,
    ) -> Reply<pb::ListThreadsResponse> {
        let principal = self.caller(r.metadata(), &r.get_ref().graph).await?;
        let r = r.into_inner();
        let limit = match r.limit as usize {
            0 => MAX_PAGE,
            n => n.min(MAX_PAGE),
        };
        let thread_ids = self
            .graph(&r.graph)?
            .threads(&principal, some(r.after).as_deref(), limit)
            .await
            .map_err(status)?;
        Ok(Response::new(pb::ListThreadsResponse { thread_ids }))
    }

    async fn create_thread(
        &self,
        r: Request<pb::CreateThreadRequest>,
    ) -> Reply<pb::CreateThreadResponse> {
        let principal = self.caller(r.metadata(), &r.get_ref().graph).await?;
        let r = r.into_inner();
        let g = self.graph(&r.graph)?;
        let thread_id = Threads::new_thread_id();
        if !r.fork.is_empty() {
            let mut cfg = thread(r.fork, principal)?;
            cfg.checkpoint = some(r.checkpoint_id);
            g.fork_thread(&cfg, &thread_id).await.map_err(status)?;
        } else if !r.checkpoint_id.is_empty() {
            return Err(Status::invalid_argument("`checkpoint_id` goes with `fork`"));
        }
        Ok(Response::new(pb::CreateThreadResponse { thread_id }))
    }

    async fn run_thread(&self, r: Request<pb::RunThreadRequest>) -> Reply<pb::GraphRun> {
        let principal = self.caller(r.metadata(), &r.get_ref().graph).await?;
        let md = r.metadata().clone();
        let (graph, input, cfg, policy) = split(r.into_inner(), principal, &md)?;
        let mut guard = OnDisconnect(Some(cfg.cancel.clone()));
        let run = self.threads().run(&graph, input, cfg, policy).await;
        guard.finished();
        Ok(Response::new(report(run.map_err(status)?)))
    }

    type StreamThreadStream = EventStream;

    async fn stream_thread(&self, r: Request<pb::RunThreadRequest>) -> Reply<EventStream> {
        let principal = self.caller(r.metadata(), &r.get_ref().graph).await?;
        let md = r.metadata().clone();
        let (graph, input, cfg, policy) = split(r.into_inner(), principal, &md)?;
        let mut guard = OnDisconnect(Some(cfg.cancel.clone()));
        let mut run = self
            .threads()
            .stream(&graph, input, cfg, policy)
            .await
            .map_err(status)?;
        Ok(Response::new(Box::pin(async_stream::stream! {
            use ruxiq_graph::EventData;
            while let Some(ev) = run.next().await {
                let text = match &ev.data {
                    EventData::Message { delta, .. } | EventData::Reasoning { delta, .. } => delta.clone(),
                    _ => String::new(),
                };
                yield Ok(pb::GraphEvent {
                    kind: ev.data.name().into(),
                    text,
                    json: serde_json::to_string(&ev).unwrap_or_default(),
                    report: None,
                });
            }
            let end = run.finish().await;
            guard.finished();
            yield Ok(match end {
                Ok(r) => pb::GraphEvent {
                    kind: "report".into(),
                    text: String::new(),
                    json: serde_json::to_string(&r).unwrap_or_default(),
                    report: Some(report(r)),
                },
                Err(e) => pb::GraphEvent {
                    kind: "error".into(),
                    text: String::new(),
                    json: json!({"error": e.to_string()}).to_string(),
                    report: None,
                },
            });
        })))
    }

    async fn get_state(&self, r: Request<pb::GetStateRequest>) -> Reply<pb::ThreadState> {
        let principal = self.caller(r.metadata(), &r.get_ref().graph).await?;
        let r = r.into_inner();
        let mut cfg = thread(r.thread_id, principal)?;
        cfg.checkpoint = some(r.checkpoint_id);
        // someone else's thread looks exactly like one that does not exist
        match self.graph(&r.graph)?.state(&cfg).await.map_err(status)? {
            Some(s) => Ok(Response::new(thread_state(s))),
            None => Err(Status::not_found(
                "there is no such thread, or no such checkpoint in it",
            )),
        }
    }

    async fn get_history(
        &self,
        r: Request<pb::GetHistoryRequest>,
    ) -> Reply<pb::GetHistoryResponse> {
        let principal = self.caller(r.metadata(), &r.get_ref().graph).await?;
        let r = r.into_inner();
        let limit = match r.limit as usize {
            0 => 20,
            n => n.min(MAX_PAGE),
        };
        let history = self
            .graph(&r.graph)?
            .history(&thread(r.thread_id, principal)?, r.before, limit)
            .await
            .map_err(status)?;
        Ok(Response::new(pb::GetHistoryResponse {
            history: history.into_iter().map(thread_state).collect(),
        }))
    }

    async fn update_state(&self, r: Request<pb::UpdateStateRequest>) -> Reply<pb::ThreadState> {
        let principal = self.caller(r.metadata(), &r.get_ref().graph).await?;
        if !self.inner.graphs.edits {
            return Err(Status::permission_denied(
                "this server does not allow editing the state of threads",
            ));
        }
        let r = r.into_inner();
        let mut cfg = thread(r.thread_id, principal)?;
        cfg.checkpoint = some(r.checkpoint_id);
        let update = json("update_json", &r.update_json)?;
        let s = self
            .threads()
            .update_state(&r.graph, &cfg, update, some(r.as_node).as_deref())
            .await
            .map_err(status)?;
        Ok(Response::new(thread_state(s)))
    }

    async fn cancel_thread(&self, r: Request<pb::ThreadRef>) -> Reply<pb::CancelResponse> {
        let principal = self.caller(r.metadata(), &r.get_ref().graph).await?;
        let r = r.into_inner();
        let cancelled = self
            .threads()
            .cancel(&r.graph, &thread(r.thread_id, principal)?)
            .map_err(status)?;
        Ok(Response::new(pb::CancelResponse { cancelled }))
    }

    async fn delete_thread(&self, r: Request<pb::ThreadRef>) -> Reply<pb::DeleteThreadResponse> {
        let principal = self.caller(r.metadata(), &r.get_ref().graph).await?;
        let r = r.into_inner();
        let deleted = self
            .threads()
            .delete_thread(&r.graph, &thread(r.thread_id, principal)?)
            .await
            .map_err(status)?;
        Ok(Response::new(pb::DeleteThreadResponse { deleted }))
    }
}
