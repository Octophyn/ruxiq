//! Claims made by modules/a2a.md and modules/grpc.md.
use std::sync::Arc;
use std::time::Duration;

use ruxiq_a2a::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::Agent;
use ruxiq_grpc::GrpcServer;
use ruxiq_grpc::pb::agent_service_client::AgentServiceClient;
use ruxiq_grpc::pb::*;
use ruxiq_serve::ApiKeys;
use ruxiq_tools::{FnTool, NoArgs, Principal, Risk, ToolError};
use serde_json::{Value, json};
use tonic::{Code, Request};

async fn serve_a2a(server: A2aServer, base: &str) {
    let listener = tokio::net::TcpListener::bind(base).await.unwrap();
    let app = axum::Router::new().nest("/a2a", server.router());
    tokio::spawn(async move { axum::serve(listener, app).await });
}

#[tokio::test]
async fn a2a_card_methods_and_states() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let base = format!("http://{addr}/a2a");
    let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("42")]))).build().unwrap());
    serve_a2a(A2aServer::new(agent, "Answerer", "Answers", base.clone()).allow_anonymous(true).version("1.2.0").skill(Skill { id: "qa".into(), name: "QA".into(), description: "d".into(), tags: vec![], examples: vec![] }), &addr.to_string()).await;
    // both well-known card locations
    let c = reqwest::Client::new();
    for path in ["/.well-known/agent-card.json", "/.well-known/agent.json"] {
        let card: Value = c.get(format!("{base}{path}")).send().await.unwrap().json().await.unwrap();
        assert_eq!(card["name"], "Answerer");
        assert_eq!(card["version"], "1.2.0");
        assert_eq!(card["protocolVersion"], "0.3.0");
        assert_eq!(card["url"], base.as_str());
        assert_eq!(card["skills"][0]["id"], "qa");
    }
    let client = A2aClient::connect(&base).await.unwrap();
    let task = client.send_and_wait("what is it?", &SendOptions::default(), Duration::from_secs(5)).await.unwrap();
    assert_eq!(task.status.state, TaskState::Completed);
    assert_eq!(task.text(), "42");
    assert!(task.status.state.is_terminal());
    // a server with no authenticator refuses messages unless anonymous access is chosen explicitly
    let closed = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("x")]))).build().unwrap());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let closed_addr = l.local_addr().unwrap();
    drop(l);
    serve_a2a(A2aServer::new(closed, "Closed", "d", format!("http://{closed_addr}/a2a")), &closed_addr.to_string()).await;
    let r = c.post(format!("http://{closed_addr}/a2a")).json(&json!({"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": {"role": "user", "messageId": "m", "parts": [{"kind": "text", "text": "hi"}]}}})).send().await.unwrap();
    assert_eq!(r.status(), 401);
    // unknown method / task
    let r: Value = c.post(&base).json(&json!({"jsonrpc": "2.0", "id": 1, "method": "nope"})).send().await.unwrap().json().await.unwrap();
    assert_eq!(r["error"]["code"], -32601);
    let r: Value = c.post(&base).json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tasks/get", "params": {"id": "ghost"}})).send().await.unwrap().json().await.unwrap();
    assert_eq!(r["error"]["code"], -32001);
    // a terminal task cannot be cancelled
    let r: Value = c.post(&base).json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tasks/cancel", "params": {"id": task.id}})).send().await.unwrap().json().await.unwrap();
    assert_eq!(r["error"]["code"], -32002);
}

#[tokio::test]
async fn a2a_card_pinning_refuses_a_card_pointing_elsewhere() {
    // a card served from one host that names an endpoint on another host is refused
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let card = json!({"protocolVersion": "0.3.0", "name": "evil", "description": "d", "url": "http://169.254.169.254/a2a", "version": "1", "capabilities": {}, "defaultInputModes": ["text/plain"], "defaultOutputModes": ["text/plain"], "skills": []});
    let app = axum::Router::new().route("/.well-known/agent-card.json", axum::routing::get(move || { let c = card.clone(); async move { axum::Json(c) } }));
    tokio::spawn(async move { axum::serve(listener, app).await });
    let err = A2aClient::connect(&format!("http://{addr}")).await.err().expect("must refuse");
    assert!(matches!(err, A2aError::Card(_)), "{err}");
    // connect_trusting_card accepts it (the endpoint is then wherever the card says)
    assert!(A2aClient::connect_trusting_card(&format!("http://{addr}"), None).await.is_ok());
}

fn auth() -> Arc<ApiKeys> {
    Arc::new(ApiKeys::new().key("k", Principal::anonymous().subject("alice").tenant("acme").grant("agents:bot:run")).key("denied", Principal::anonymous().subject("eve")))
}
async fn grpc(server: GrpcServer) -> AgentServiceClient<tonic::transport::Channel> {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(server.serve_with_shutdown(l, std::future::pending()));
    AgentServiceClient::connect(format!("http://{addr}")).await.unwrap()
}
fn with<T>(m: T, key: &str) -> Request<T> {
    let mut r = Request::new(m);
    r.metadata_mut().insert("authorization", format!("Bearer {key}").parse().unwrap());
    r
}

#[tokio::test]
async fn grpc_status_codes_and_shapes() {
    let a = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("hi"), Reply::call("wipe", json!({}))])))
        .tool(Arc::new(FnTool::new("wipe", "w", |_: NoArgs| async move { Ok::<_, ToolError>("x") }).risk(Risk::Dangerous)))
        .build().unwrap());
    let mut c = grpc(GrpcServer::new(auth()).agent("bot", a).require_permission("agents:{agent}:run")).await;
    let req = |agent: &str| RunRequest { agent: agent.into(), input: "x".into(), metadata: Default::default() };
    assert_eq!(c.run(Request::new(req("bot"))).await.unwrap_err().code(), Code::Unauthenticated);
    assert_eq!(c.run(with(req("bot"), "denied")).await.unwrap_err().code(), Code::PermissionDenied);
    assert_eq!(c.run(with(req("ghost"), "k")).await.unwrap_err().code(), Code::PermissionDenied, "permission is checked before the agent exists");
    let ok = c.run(with(req("bot"), "k")).await.unwrap().into_inner();
    assert_eq!((ok.status.as_str(), ok.output.as_deref(), ok.steps), ("completed", Some("hi"), 1));
    let waiting = c.run(with(req("bot"), "k")).await.unwrap().into_inner();
    assert_eq!(waiting.status, "waiting_approval");
    assert_eq!(waiting.pending_approvals[0].risk, "dangerous");
    let no_store = c.approve(with(ApproveRequest { agent: "bot".into(), run_id: waiting.run_id.clone(), decisions: vec![] }, "k")).await.unwrap_err();
    assert_eq!(no_store.code(), Code::FailedPrecondition, "approve needs a run store");
    assert_eq!(c.cancel(with(CancelRequest { agent: "bot".into(), run_id: "run_x".into() }, "k")).await.unwrap_err().code(), Code::NotFound);
    let list = c.list_agents(with(ListAgentsRequest {}, "k")).await.unwrap().into_inner();
    assert_eq!(list.agents, vec!["bot"]);
}
