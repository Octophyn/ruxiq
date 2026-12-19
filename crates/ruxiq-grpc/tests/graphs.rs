//! The threads API over gRPC.

use std::sync::Arc;

use ruxiq_graph::{
    InMemoryCheckpoints, JsonState, JsonUpdate, NodeCtx, Reducer, START, StateGraph,
};
use ruxiq_grpc::GrpcServer;
use ruxiq_grpc::pb::graph_service_client::GraphServiceClient;
use ruxiq_grpc::pb::run_thread_request::Action;
use ruxiq_grpc::pb::*;
use ruxiq_serve::ApiKeys;
use ruxiq_tools::Principal;
use serde_json::{Value, json};
use tonic::transport::Channel;
use tonic::{Code, Request};

fn server() -> GrpcServer {
    let p = |s: &str| Principal::anonymous().tenant("acme").subject(s);
    let keys = ApiKeys::new()
        .key("alice", p("alice").grant("graphs:ask:run"))
        .key("bob", p("bob").grant("graphs:ask:run"))
        .key("eve", p("eve"));
    let graph = StateGraph::starting_with("ask", JsonState::new().field("log", Reducer::Append))
        .node("ask", |_, ctx: NodeCtx| async move {
            ctx.emit_text("thinking");
            if ctx.metadata().get("slow").is_some() {
                tokio::time::sleep(std::time::Duration::from_secs(60)).await;
            }
            let ok: bool = ctx.interrupt("sure?")?;
            Ok(JsonUpdate::default().set("log", json!([ok])))
        })
        .edge(START, "ask")
        .client_fields(["topic"])
        .checkpoints(Arc::new(InMemoryCheckpoints::new()))
        .compile()
        .unwrap();
    GrpcServer::new(Arc::new(keys))
        .graph(graph)
        .require_graph_permission("graphs:{graph}:run")
}

async fn start(server: GrpcServer) -> GraphServiceClient<Channel> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(server.serve_with_shutdown(listener, std::future::pending()));
    GraphServiceClient::connect(format!("http://{addr}"))
        .await
        .unwrap()
}

fn with<T>(msg: T, key: &str) -> Request<T> {
    let mut r = Request::new(msg);
    r.metadata_mut()
        .insert("authorization", format!("Bearer {key}").parse().unwrap());
    r
}

fn run(thread: &str, action: Option<Action>) -> RunThreadRequest {
    RunThreadRequest {
        graph: "ask".into(),
        thread_id: thread.into(),
        action,
        ..Default::default()
    }
}

fn input() -> Option<Action> {
    Some(Action::InputJson(json!({"topic": "x"}).to_string()))
}

fn state_of(thread: &str) -> GetStateRequest {
    GetStateRequest {
        graph: "ask".into(),
        thread_id: thread.into(),
        checkpoint_id: String::new(),
    }
}

#[tokio::test]
async fn a_thread_is_run_answered_and_inspected() {
    let mut c = start(server()).await;
    let graphs = c
        .list_graphs(with(ListGraphsRequest {}, "alice"))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(graphs.graphs, ["ask"]);
    let new = CreateThreadRequest {
        graph: "ask".into(),
        ..Default::default()
    };
    let id = c
        .create_thread(with(new, "alice"))
        .await
        .unwrap()
        .into_inner()
        .thread_id;

    let r = c
        .run_thread(with(run(&id, input()), "alice"))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        (r.status.as_str(), r.interrupts[0].payload_json.as_str()),
        ("interrupted", "\"sure?\"")
    );
    let s = c
        .get_state(with(state_of(&id), "alice"))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        (s.next, s.source.as_str()),
        (vec!["ask".to_string()], "input")
    );

    let answers = json!({r.interrupts[0].id.clone(): true}).to_string();
    let r = c
        .run_thread(with(run(&id, Some(Action::AnswersJson(answers))), "alice"))
        .await
        .unwrap()
        .into_inner();
    let state: Value = serde_json::from_str(&r.state_json).unwrap();
    assert_eq!(
        (r.status.as_str(), &state["log"]),
        ("completed", &json!([true]))
    );

    let h = GetHistoryRequest {
        graph: "ask".into(),
        thread_id: id.clone(),
        before: None,
        limit: 0,
    };
    let h = c
        .get_history(with(h, "alice"))
        .await
        .unwrap()
        .into_inner()
        .history;
    assert_eq!(h.iter().map(|s| s.seq).collect::<Vec<_>>(), [2, 1, 0]);
    let fork = CreateThreadRequest {
        graph: "ask".into(),
        fork: id.clone(),
        checkpoint_id: h[2].checkpoint_id.clone(),
    };
    let copy = c
        .create_thread(with(fork, "alice"))
        .await
        .unwrap()
        .into_inner()
        .thread_id;
    assert_eq!(
        c.get_state(with(state_of(&copy), "alice"))
            .await
            .unwrap()
            .into_inner()
            .next,
        ["ask"]
    );

    let list = ListThreadsRequest {
        graph: "ask".into(),
        ..Default::default()
    };
    assert_eq!(
        c.list_threads(with(list, "alice"))
            .await
            .unwrap()
            .into_inner()
            .thread_ids
            .len(),
        2
    );
    let t = ThreadRef {
        graph: "ask".into(),
        thread_id: id.clone(),
    };
    assert!(
        c.delete_thread(with(t, "alice"))
            .await
            .unwrap()
            .into_inner()
            .deleted
    );
    let gone = c.get_state(with(state_of(&id), "alice")).await.unwrap_err();
    assert_eq!(gone.code(), Code::NotFound);
}

#[tokio::test]
async fn streams_carry_tokens_and_end_with_a_report() {
    let mut c = start(server()).await;
    let mut r = run("t", input());
    r.modes = vec!["messages".into()];
    let mut s = c
        .stream_thread(with(r.clone(), "alice"))
        .await
        .unwrap()
        .into_inner();
    let mut all = vec![];
    while let Some(e) = s.message().await.unwrap() {
        all.push(e);
    }
    let kinds: Vec<_> = all.iter().map(|e| e.kind.as_str()).collect();
    assert_eq!(kinds, ["message", "interrupted", "report"]);
    assert_eq!(all[0].text, "thinking");
    assert_eq!(all[2].report.as_ref().unwrap().status, "interrupted");
    r.modes = vec!["loud".into()];
    let e = c.stream_thread(with(r, "alice")).await.unwrap_err();
    assert_eq!(e.code(), Code::InvalidArgument);
}

#[tokio::test]
async fn access_rules_match_the_http_server() {
    let mut c = start(server()).await;
    c.run_thread(with(run("t", input()), "alice"))
        .await
        .unwrap();
    fn code<T>(r: Result<T, tonic::Status>) -> Code {
        r.map(drop).unwrap_err().code()
    }
    assert_eq!(
        code(c.get_state(with(state_of("t"), "bob")).await),
        Code::NotFound
    );
    assert_eq!(
        code(c.get_state(with(state_of("t"), "eve")).await),
        Code::PermissionDenied
    );
    assert_eq!(
        code(c.get_state(with(state_of("t"), "x")).await),
        Code::Unauthenticated
    );
    let sneaky = Some(Action::InputJson(json!({"log": [true]}).to_string()));
    assert_eq!(
        code(c.run_thread(with(run("t", sneaky), "alice")).await),
        Code::InvalidArgument
    );
    assert_eq!(
        code(c.run_thread(with(run("", input()), "alice")).await),
        Code::InvalidArgument
    );
    let edit = UpdateStateRequest {
        graph: "ask".into(),
        thread_id: "t".into(),
        update_json: json!({"log": [1]}).to_string(),
        ..Default::default()
    };
    assert_eq!(
        code(c.update_state(with(edit.clone(), "alice")).await),
        Code::PermissionDenied
    );
    let mut c = start(server().graph_state_edits(true)).await;
    let s = c
        .update_state(with(edit, "alice"))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(s.state_json, json!({"log": [1]}).to_string());
}

#[tokio::test]
async fn busy_threads_reject_and_can_be_cancelled() {
    let mut c = start(server()).await;
    let mut slow = run("t", input());
    slow.metadata_json = json!({"slow": true}).to_string();
    let first = {
        let mut c = c.clone();
        tokio::spawn(async move { c.run_thread(with(slow, "alice")).await })
    };
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let busy = c
        .run_thread(with(run("t", input()), "alice"))
        .await
        .unwrap_err();
    assert_eq!(busy.code(), Code::Aborted);
    let t = ThreadRef {
        graph: "ask".into(),
        thread_id: "t".into(),
    };
    assert!(
        !c.cancel_thread(with(t.clone(), "bob"))
            .await
            .unwrap()
            .into_inner()
            .cancelled
    );
    assert!(
        c.cancel_thread(with(t, "alice"))
            .await
            .unwrap()
            .into_inner()
            .cancelled
    );
    assert_eq!(
        first.await.unwrap().unwrap().into_inner().status,
        "cancelled"
    );
}
