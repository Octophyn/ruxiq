use std::collections::{BTreeMap, HashMap};
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use futures_util::{Stream, StreamExt};
use ruxiq_agent::{
    Agent, AgentEvent, Decision, RunControl, RunOptions, RunOwner, RunReport, RunState, RunStatus,
    RunStream,
};
use ruxiq_serve::Authenticator;
use ruxiq_tools::Principal;
use tonic::metadata::MetadataMap;
use tonic::{Request, Response, Status, Streaming};

use crate::pb;
use crate::pb::agent_service_server::{AgentService, AgentServiceServer};

type Active = Arc<Mutex<HashMap<String, (String, RunControl, Option<RunOwner>)>>>;
type EventStream = Pin<Box<dyn Stream<Item = Result<pb::Event, Status>> + Send>>;

/// Serves agents over gRPC.
pub struct GrpcServer {
    agents: BTreeMap<String, Arc<Agent>>,
    auth: Arc<dyn Authenticator>,
    require: Option<String>,
    allow_anonymous: bool,
    #[cfg(feature = "graph")]
    graphs: crate::graphs::Graphs,
}

impl GrpcServer {
    /// A service with no agents yet, authenticating callers with `auth`.
    pub fn new(auth: Arc<dyn Authenticator>) -> Self {
        Self {
            agents: BTreeMap::new(),
            auth,
            require: None,
            allow_anonymous: false,
            #[cfg(feature = "graph")]
            graphs: Default::default(),
        }
    }

    /// Serves `agent` under `name`.
    pub fn agent(mut self, name: impl Into<String>, agent: Arc<Agent>) -> Self {
        self.agents.insert(name.into(), agent);
        self
    }

    /// Callers need this permission per agent (`{agent}` is replaced by the agent's name), as with the HTTP server.
    pub fn require_permission(mut self, template: impl Into<String>) -> Self {
        self.require = Some(template.into());
        self
    }

    /// Accepts callers whose credentials carry no identity (neither subject nor tenant). Refused by default (`PERMISSION_DENIED`):
    /// their runs would have no owner. See `ruxiq_serve::Server::allow_anonymous`.
    pub fn allow_anonymous(mut self, allow: bool) -> Self {
        self.allow_anonymous = allow;
        self
    }

    /// Serves `graph` under its own name through the `GraphService`. It needs a checkpoint store. Clients see the whole
    /// state, and may set any of it with their input unless the graph restricts that with
    /// [`StateGraph::client_fields`](ruxiq_graph::StateGraph::client_fields).
    #[cfg(feature = "graph")]
    pub fn graph(mut self, graph: impl ruxiq_graph::AnyGraph + 'static) -> Self {
        self.graphs.threads.add(Arc::new(graph));
        self
    }

    /// Callers need this permission per graph (`{graph}` is replaced by its name). Without it the permission required
    /// for agents applies to graphs too, with the graph's name for `{agent}`.
    #[cfg(feature = "graph")]
    pub fn require_graph_permission(mut self, template: impl Into<String>) -> Self {
        self.graphs.require = Some(template.into());
        self
    }

    /// Lets callers edit the state of their threads (`UpdateState`), which can take the graph past any step or check.
    /// Off by default.
    #[cfg(feature = "graph")]
    pub fn graph_state_edits(mut self, allow: bool) -> Self {
        self.graphs.edits = allow;
        self
    }

    fn into_inner(self) -> Arc<Inner> {
        Arc::new(Inner {
            agents: self.agents,
            auth: self.auth,
            require: self.require,
            active: Active::default(),
            allow_anonymous: self.allow_anonymous,
            #[cfg(feature = "graph")]
            graphs: self.graphs,
        })
    }

    /// The tonic service for agents, to add to a `tonic::transport::Server`.
    pub fn into_service(self) -> AgentServiceServer<Service> {
        AgentServiceServer::new(Service {
            inner: self.into_inner(),
        })
    }

    /// The tonic services for agents and for graphs, to add to a `tonic::transport::Server`.
    #[cfg(feature = "graph")]
    pub fn into_services(
        self,
    ) -> (
        AgentServiceServer<Service>,
        crate::pb::graph_service_server::GraphServiceServer<crate::GraphApi>,
    ) {
        let inner = self.into_inner();
        (
            AgentServiceServer::new(Service {
                inner: inner.clone(),
            }),
            crate::pb::graph_service_server::GraphServiceServer::new(crate::GraphApi { inner }),
        )
    }

    fn router(self) -> tonic::transport::server::Router {
        let mut server = tonic::transport::Server::builder();
        #[cfg(feature = "graph")]
        {
            let (agents, graphs) = self.into_services();
            server.add_service(agents).add_service(graphs)
        }
        #[cfg(not(feature = "graph"))]
        server.add_service(self.into_service())
    }

    /// Serves on `listener` until `shutdown` completes.
    pub async fn serve_with_shutdown(
        self,
        listener: tokio::net::TcpListener,
        shutdown: impl std::future::Future<Output = ()> + Send,
    ) -> Result<(), tonic::transport::Error> {
        self.router()
            .serve_with_incoming_shutdown(
                tokio_stream::wrappers::TcpListenerStream::new(listener),
                shutdown,
            )
            .await
    }

    /// Serves over TLS (HTTP/2 through ALPN) on `listener` until `shutdown` completes. The TLS files are loaded and
    /// checked before serving starts; handlers can read the client's certificate from
    /// [`TlsConnectInfo`](crate::TlsConnectInfo) in the request extensions.
    #[cfg(feature = "tls")]
    pub async fn serve_tls_with_shutdown(
        self,
        listener: tokio::net::TcpListener,
        tls: &ruxiq_serve::TlsConfig,
        shutdown: impl std::future::Future<Output = ()> + Send,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        use futures_util::StreamExt;
        let incoming =
            ruxiq_serve::TlsListener::with_alpn(listener, tls, ruxiq_serve::tls::ALPN_H2)?
                .into_stream()
                .map(|s| s.map(crate::tls::GrpcTlsStream));
        self.router()
            .serve_with_incoming_shutdown(incoming, shutdown)
            .await?;
        Ok(())
    }
}

pub(crate) struct Inner {
    agents: BTreeMap<String, Arc<Agent>>,
    auth: Arc<dyn Authenticator>,
    require: Option<String>,
    active: Active,
    allow_anonymous: bool,
    #[cfg(feature = "graph")]
    pub(crate) graphs: crate::graphs::Graphs,
}

#[derive(Clone)]
pub struct Service {
    inner: Arc<Inner>,
}

fn headers(md: &MetadataMap) -> tonic::codegen::http::HeaderMap {
    md.clone().into_headers()
}

impl Inner {
    /// The permission needed to use `agent`, if any.
    pub(crate) fn agent_permission(&self, agent: &str) -> Option<String> {
        self.require.as_ref().map(|t| t.replace("{agent}", agent))
    }

    async fn authorize(&self, md: &MetadataMap, agent: Option<&str>) -> Result<Principal, Status> {
        self.authorize_with(md, agent.and_then(|a| self.agent_permission(a)))
            .await
    }

    /// Authenticates, then checks the caller holds the permission, if one is needed.
    pub(crate) async fn authorize_with(
        &self,
        md: &MetadataMap,
        needed: Option<String>,
    ) -> Result<Principal, Status> {
        let principal = self.auth.authenticate(&headers(md)).await.map_err(|e| {
            if e.forbidden {
                Status::permission_denied(e.message)
            } else {
                Status::unauthenticated(e.message)
            }
        })?;
        if !self.allow_anonymous && !ruxiq_serve::has_identity(&principal) {
            return Err(Status::permission_denied(ruxiq_serve::NO_IDENTITY));
        }
        if let Some(needed) = needed
            && principal.missing(std::slice::from_ref(&needed)).is_some()
        {
            return Err(Status::permission_denied(format!(
                "this call needs the permission `{needed}`"
            )));
        }
        Ok(principal)
    }

    fn agent(&self, name: &str) -> Result<Arc<Agent>, Status> {
        self.agents
            .get(name)
            .cloned()
            .ok_or_else(|| Status::not_found(format!("there is no agent `{name}`")))
    }
}

fn options(
    principal: Principal,
    md: &MetadataMap,
    metadata: HashMap<String, String>,
    control: RunControl,
) -> RunOptions {
    let mut opts = RunOptions::new().control(control).principal(principal);
    for (k, v) in metadata {
        opts.metadata.insert(k, v.into());
    }
    if let Some(tp) = md.get("traceparent").and_then(|v| v.to_str().ok()) {
        opts.metadata.insert("traceparent".into(), tp.into());
    }
    opts
}

fn status_name(s: &RunStatus) -> &'static str {
    s.as_str()
}

fn response(r: &RunReport) -> pb::RunResponse {
    pb::RunResponse {
        run_id: r.run_id.clone(),
        status: status_name(&r.status).into(),
        detail: match &r.status {
            RunStatus::Failed { reason } => reason.clone(),
            RunStatus::LimitReached { limit } => format!("{limit:?} limit"),
            _ => String::new(),
        },
        output: r.output.clone(),
        pending_approvals: r
            .pending_approvals
            .iter()
            .map(|p| pb::ApprovalRequest {
                call_id: p.call_id.clone(),
                tool: p.tool.clone(),
                arguments_json: p.arguments.to_string(),
                reason: p.reason.clone(),
                risk: format!("{:?}", p.risk).to_lowercase(),
            })
            .collect(),
        total_tokens: r.usage.total_tokens,
        steps: r.steps as u32,
    }
}

fn event(ev: &AgentEvent, run_id: &str) -> pb::Event {
    let json = serde_json::to_value(ev).unwrap_or_default();
    let kind = json["event"].as_str().unwrap_or("event").to_string();
    let text = if let AgentEvent::TextDelta { delta, .. } = ev {
        delta.clone()
    } else {
        String::new()
    };
    pb::Event {
        kind,
        run_id: run_id.into(),
        text,
        json: json.to_string(),
        report: None,
    }
}

fn decisions(list: Vec<pb::Decision>) -> Result<Vec<(String, Decision)>, Status> {
    list.into_iter()
        .map(|d| match d.decision.as_str() {
            "approve" => Ok((d.call_id, Decision::Approve)),
            "deny" => Ok((
                d.call_id,
                Decision::Deny {
                    reason: if d.reason.is_empty() {
                        "declined".into()
                    } else {
                        d.reason
                    },
                },
            )),
            other => Err(Status::invalid_argument(format!(
                "a decision is `approve` or `deny`, not `{other}`"
            ))),
        })
        .collect()
}

/// Cancels the run when the client goes away.
struct Guard {
    control: RunControl,
    active: Active,
    run_id: Option<String>,
    cancel: bool,
}

impl Drop for Guard {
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

fn events(
    inner: Arc<Inner>,
    agent: String,
    mut run: RunStream,
    control: RunControl,
    owner: Option<RunOwner>,
) -> impl Stream<Item = Result<pb::Event, Status>> + Send {
    async_stream::stream! {
        let mut guard = Guard { control: control.clone(), active: inner.active.clone(), run_id: None, cancel: true };
        let mut run_id = String::new();
        while let Some(ev) = run.next().await {
            if let AgentEvent::RunStarted { run_id: id, .. } = &ev {
                run_id = id.clone();
                inner.active.lock().unwrap_or_else(|e| e.into_inner()).insert(id.clone(), (agent.clone(), control.clone(), owner.clone()));
                guard.run_id = Some(id.clone());
            }
            yield Ok(event(&ev, &run_id));
        }
        match run.finish().await {
            Ok(report) => yield Ok(pb::Event { kind: "report".into(), run_id: report.run_id.clone(), text: String::new(), json: String::new(), report: Some(response(&report)) }),
            Err(e) => yield Err(Status::internal(e.to_string())),
        }
        guard.cancel = false;
    }
}

#[tonic::async_trait]
impl AgentService for Service {
    type StreamStream = EventStream;
    type ChatStream = EventStream;

    async fn list_agents(
        &self,
        req: Request<pb::ListAgentsRequest>,
    ) -> Result<Response<pb::ListAgentsResponse>, Status> {
        self.inner.authorize(req.metadata(), None).await?;
        Ok(Response::new(pb::ListAgentsResponse {
            agents: self.inner.agents.keys().cloned().collect(),
        }))
    }

    async fn run(&self, req: Request<pb::RunRequest>) -> Result<Response<pb::RunResponse>, Status> {
        let principal = self
            .inner
            .authorize(req.metadata(), Some(&req.get_ref().agent))
            .await?;
        let agent = self.inner.agent(&req.get_ref().agent)?;
        let opts = options(
            principal,
            req.metadata(),
            req.get_ref().metadata.clone(),
            RunControl::new(),
        );
        let report = agent
            .run_with(req.into_inner().input, opts)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        Ok(Response::new(response(&report)))
    }

    async fn stream(
        &self,
        req: Request<pb::RunRequest>,
    ) -> Result<Response<Self::StreamStream>, Status> {
        let principal = self
            .inner
            .authorize(req.metadata(), Some(&req.get_ref().agent))
            .await?;
        let agent = self.inner.agent(&req.get_ref().agent)?;
        let control = RunControl::new();
        let owner = RunOwner::of(&principal);
        let opts = options(
            principal,
            req.metadata(),
            req.get_ref().metadata.clone(),
            control.clone(),
        );
        let name = req.get_ref().agent.clone();
        let run = agent.stream(req.into_inner().input, opts);
        Ok(Response::new(Box::pin(events(
            self.inner.clone(),
            name,
            run,
            control,
            owner,
        ))))
    }

    async fn chat(
        &self,
        req: Request<Streaming<pb::ChatMessage>>,
    ) -> Result<Response<Self::ChatStream>, Status> {
        let md = req.metadata().clone();
        let mut incoming = req.into_inner();
        let inner = self.inner.clone();
        // the first message names the agent; everything is authorised before anything runs
        let first = incoming
            .message()
            .await?
            .ok_or_else(|| Status::invalid_argument("send a first message naming the agent"))?;
        let principal = inner.authorize(&md, Some(&first.agent)).await?;
        let name = first.agent.clone();
        let agent = inner.agent(&name)?;
        Ok(Response::new(Box::pin(async_stream::stream! {
            let mut last: Option<RunState> = None;
            let mut pending = Some(first);
            loop {
                let msg = match pending.take() {
                    Some(m) => m,
                    None => match incoming.message().await {
                        Ok(Some(m)) => m,
                        _ => break,
                    },
                };
                let control = RunControl::new();
                let opts = options(principal.clone(), &md, HashMap::new(), control.clone());
                let run = if !msg.decisions.is_empty() {
                    match (last.take(), decisions(msg.decisions.clone())) {
                        (Some(state), Ok(d)) if state.status == RunStatus::WaitingApproval => agent.stream_resume(state, d, opts),
                        (_, Err(e)) => { yield Err(e); continue; }
                        _ => { yield Err(Status::failed_precondition("no run is waiting for approval")); continue; }
                    }
                } else if !msg.input.is_empty() {
                    match last.take() {
                        Some(state) if state.status == RunStatus::Completed => agent.stream_reply(state, msg.input.clone(), opts),
                        _ => agent.stream(msg.input.clone(), opts),
                    }
                } else {
                    continue; // a cancel with nothing running, or an empty message
                };
                let mut run = run;
                let mut guard = Guard { control: control.clone(), active: inner.active.clone(), run_id: None, cancel: true };
                let mut run_id = String::new();
                let mut closed = false;
                loop {
                    tokio::select! {
                        ev = run.next() => match ev {
                            Some(ev) => {
                                if let AgentEvent::RunStarted { run_id: id, .. } = &ev {
                                    run_id = id.clone();
                                    inner.active.lock().unwrap_or_else(|e| e.into_inner()).insert(id.clone(), (name.clone(), control.clone(), RunOwner::of(&principal)));
                                    guard.run_id = Some(id.clone());
                                }
                                yield Ok(event(&ev, &run_id));
                            }
                            None => break,
                        },
                        more = incoming.message() => match more {
                            Ok(Some(m)) if m.cancel => control.cancel(),
                            Ok(Some(_)) => {} // input while a run is going is ignored; send it after the report
                            _ => { closed = true; break; }
                        },
                    }
                }
                if closed {
                    return; // the guard cancels the run
                }
                match run.finish().await {
                    Ok(report) => {
                        yield Ok(pb::Event { kind: "report".into(), run_id: report.run_id.clone(), text: String::new(), json: String::new(), report: Some(response(&report)) });
                        last = Some(report.state);
                    }
                    Err(e) => yield Err(Status::internal(e.to_string())),
                }
                guard.cancel = false;
            }
        })))
    }

    async fn approve(
        &self,
        req: Request<pb::ApproveRequest>,
    ) -> Result<Response<pb::RunResponse>, Status> {
        let principal = self
            .inner
            .authorize(req.metadata(), Some(&req.get_ref().agent))
            .await?;
        let agent = self.inner.agent(&req.get_ref().agent)?;
        let state = match agent.load_run(&req.get_ref().run_id).await {
            Ok(Some(s)) if s.accessible_by(&principal) => s,
            Ok(Some(_)) | Ok(None) => {
                return Err(Status::not_found(format!(
                    "there is no saved run `{}`",
                    req.get_ref().run_id
                )));
            }
            Err(ruxiq_agent::AgentError::Config(m)) => return Err(Status::failed_precondition(m)),
            Err(e) => return Err(Status::internal(e.to_string())),
        };
        let opts = options(principal, req.metadata(), HashMap::new(), RunControl::new());
        let d = decisions(req.into_inner().decisions)?;
        match agent.resume(state, d, opts).await {
            Ok(r) => Ok(Response::new(response(&r))),
            Err(ruxiq_agent::AgentError::State(m)) => Err(Status::failed_precondition(m)),
            Err(e) => Err(Status::internal(e.to_string())),
        }
    }

    async fn cancel(
        &self,
        req: Request<pb::CancelRequest>,
    ) -> Result<Response<pb::CancelResponse>, Status> {
        let principal = self
            .inner
            .authorize(req.metadata(), Some(&req.get_ref().agent))
            .await?;
        let r = req.into_inner();
        let control = self
            .inner
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&r.run_id)
            .filter(|(a, _, owner)| {
                *a == r.agent && owner.as_ref().is_none_or(|o| o.permits(&principal))
            })
            .map(|(_, c, _)| c.clone());
        match control {
            Some(c) => {
                c.cancel();
                Ok(Response::new(pb::CancelResponse { cancelled: true }))
            }
            None => {
                // maybe another instance is running it: ask through the shared run store
                let agent = self.inner.agent(&r.agent)?;
                let running = matches!(agent.load_run(&r.run_id).await, Ok(Some(s)) if s.accessible_by(&principal) && s.status == ruxiq_agent::RunStatus::Running);
                if running && matches!(agent.request_cancel(&r.run_id).await, Ok(true)) {
                    return Ok(Response::new(pb::CancelResponse { cancelled: true }));
                }
                Err(Status::not_found(format!(
                    "run `{}` is not in progress",
                    r.run_id
                )))
            }
        }
    }
}
