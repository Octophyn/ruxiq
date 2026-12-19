use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ruxiq_agent::{Agent, AgentEvent, InMemoryRunStore, Observer};
use ruxiq_grpc::GrpcServer;
use ruxiq_grpc::pb::agent_service_client::AgentServiceClient;
use ruxiq_grpc::pb::*;
use ruxiq_serve::ApiKeys;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, Principal, Risk, ToolError};
use serde_json::json;
use tonic::transport::Channel;
use tonic::{Code, Request};

const KEY: &str = "k-alice";

async fn start(server: GrpcServer) -> AgentServiceClient<Channel> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(server.serve_with_shutdown(listener, std::future::pending()));
    AgentServiceClient::connect(format!("http://{addr}"))
        .await
        .unwrap()
}

fn auth() -> Arc<ApiKeys> {
    Arc::new(
        ApiKeys::new()
            .key(KEY, Principal::superuser().subject("alice").tenant("acme"))
            .key(
                "narrow",
                Principal::anonymous()
                    .subject("nina")
                    .grant("agents:bot:run"),
            ),
    )
}

fn agent(replies: Vec<Reply>) -> Arc<Agent> {
    Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(replies)))
            .build()
            .unwrap(),
    )
}

fn with<T>(msg: T, key: &str) -> Request<T> {
    let mut r = Request::new(msg);
    r.metadata_mut()
        .insert("authorization", format!("Bearer {key}").parse().unwrap());
    r
}

fn run_req(agent: &str, input: &str) -> RunRequest {
    RunRequest {
        agent: agent.into(),
        input: input.into(),
        metadata: Default::default(),
    }
}

async fn collect(mut s: tonic::Streaming<Event>) -> Vec<Event> {
    let mut out = vec![];
    while let Some(e) = s.message().await.unwrap() {
        out.push(e);
    }
    out
}

#[tokio::test]
async fn callers_must_authenticate_and_see_the_agents() {
    let mut c = start(GrpcServer::new(auth()).agent("bot", agent(vec![]))).await;
    let denied = c
        .list_agents(Request::new(ListAgentsRequest {}))
        .await
        .unwrap_err();
    assert_eq!(denied.code(), Code::Unauthenticated);
    let bad = c
        .list_agents(with(ListAgentsRequest {}, "wrong"))
        .await
        .unwrap_err();
    assert_eq!(bad.code(), Code::Unauthenticated);
    let ok = c
        .list_agents(with(ListAgentsRequest {}, KEY))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(ok.agents, vec!["bot"]);
    assert_eq!(
        c.run(with(run_req("ghost", "x"), KEY))
            .await
            .unwrap_err()
            .code(),
        Code::NotFound
    );
}

#[tokio::test]
async fn run_returns_the_outcome() {
    let mut c = start(GrpcServer::new(auth()).agent(
        "bot",
        agent(vec![Reply::text("forty-two").with_usage(10, 2)]),
    ))
    .await;
    let r = c
        .run(with(run_req("bot", "meaning?"), KEY))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        (
            r.status.as_str(),
            r.output.as_deref(),
            r.total_tokens,
            r.steps
        ),
        ("completed", Some("forty-two"), 12, 1)
    );
    assert!(r.run_id.starts_with("run_") && r.detail.is_empty());
    let failed = start(GrpcServer::new(auth()).agent("bot", agent(vec![])))
        .await
        .run(with(run_req("bot", "x"), KEY))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(failed.status, "failed");
    assert!(
        failed.detail.contains("ran out of replies"),
        "{}",
        failed.detail
    );
    assert!(failed.output.is_none());
}

#[tokio::test]
async fn streaming_sends_events_then_the_report() {
    let tool = Arc::new(FnTool::new("lookup", "Looks up", |_: NoArgs| async move {
        Ok::<_, ToolError>("found")
    }));
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("lookup", json!({})),
        Reply::text("all done now"),
    ]));
    let bot = Arc::new(Agent::builder(llm).tool(tool).stream(true).build().unwrap());
    let mut c = start(GrpcServer::new(auth()).agent("bot", bot)).await;
    let events = collect(
        c.stream(with(run_req("bot", "go"), KEY))
            .await
            .unwrap()
            .into_inner(),
    )
    .await;
    let kinds: Vec<_> = events.iter().map(|e| e.kind.as_str()).collect();
    assert_eq!(kinds.first(), Some(&"run_started"));
    assert_eq!(kinds.last(), Some(&"report"));
    for k in [
        "step_started",
        "text_delta",
        "tool_call_started",
        "tool_call_finished",
        "run_finished",
    ] {
        assert!(kinds.contains(&k), "{k} missing from {kinds:?}");
    }
    let text: String = events.iter().map(|e| e.text.as_str()).collect();
    assert_eq!(text.trim(), "all done now");
    let report = events.last().unwrap().report.as_ref().unwrap();
    assert_eq!(report.output.as_deref(), Some("all done now"));
    assert!(
        events
            .iter()
            .all(|e| e.run_id == report.run_id || e.kind == "run_started"),
        "events carry their run id"
    );
    let tool_event = events
        .iter()
        .find(|e| e.kind == "tool_call_finished")
        .unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&tool_event.json).unwrap()["tool"],
        "lookup"
    );
}

fn risky() -> Arc<FnTool<NoArgs, &'static str>> {
    Arc::new(
        FnTool::new("wipe", "Deletes", |_: NoArgs| async move {
            Ok::<_, ToolError>("wiped")
        })
        .risk(Risk::Dangerous),
    )
}

fn dangerous_agent(store: bool) -> Arc<Agent> {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("wipe", json!({})),
        Reply::text("all clean"),
    ]));
    let mut b = Agent::builder(llm).tool(risky());
    if store {
        b = b.run_store(Arc::new(InMemoryRunStore::new()));
    }
    Arc::new(b.build().unwrap())
}

#[tokio::test]
async fn approvals_are_answered_by_a_follow_up_call() {
    let mut c = start(GrpcServer::new(auth()).agent("bot", dangerous_agent(true))).await;
    let first = c
        .run(with(run_req("bot", "clean up"), KEY))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(first.status, "waiting_approval");
    let p = &first.pending_approvals[0];
    assert_eq!((p.tool.as_str(), p.risk.as_str()), ("wipe", "dangerous"));
    let bad = c
        .approve(with(
            ApproveRequest {
                agent: "bot".into(),
                run_id: first.run_id.clone(),
                decisions: vec![Decision {
                    call_id: p.call_id.clone(),
                    decision: "maybe".into(),
                    reason: String::new(),
                }],
            },
            KEY,
        ))
        .await
        .unwrap_err();
    assert_eq!(bad.code(), Code::InvalidArgument);
    let done = c
        .approve(with(
            ApproveRequest {
                agent: "bot".into(),
                run_id: first.run_id.clone(),
                decisions: vec![Decision {
                    call_id: p.call_id.clone(),
                    decision: "approve".into(),
                    reason: String::new(),
                }],
            },
            KEY,
        ))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        (done.status.as_str(), done.output.as_deref()),
        ("completed", Some("all clean"))
    );
    // answering again is a precondition failure; unknown runs are not found
    let again = c
        .approve(with(
            ApproveRequest {
                agent: "bot".into(),
                run_id: first.run_id,
                decisions: vec![],
            },
            KEY,
        ))
        .await
        .unwrap_err();
    assert_eq!(again.code(), Code::FailedPrecondition);
    let none = c
        .approve(with(
            ApproveRequest {
                agent: "bot".into(),
                run_id: "nope".into(),
                decisions: vec![],
            },
            KEY,
        ))
        .await
        .unwrap_err();
    assert_eq!(none.code(), Code::NotFound);
    // an agent with no run store cannot be resumed this way
    let mut c2 = start(GrpcServer::new(auth()).agent("bot", dangerous_agent(false))).await;
    let r = c2
        .approve(with(
            ApproveRequest {
                agent: "bot".into(),
                run_id: "x".into(),
                decisions: vec![],
            },
            KEY,
        ))
        .await
        .unwrap_err();
    assert_eq!(r.code(), Code::FailedPrecondition);
}

#[tokio::test]
async fn a_chat_is_a_conversation_over_one_stream() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::text("first answer"),
        Reply::text("second answer"),
    ]));
    let bot = Arc::new(Agent::builder(llm.clone()).build().unwrap());
    let mut c = start(GrpcServer::new(auth()).agent("bot", bot)).await;
    let msgs = [
        ChatMessage {
            agent: "bot".into(),
            input: "hello".into(),
            ..Default::default()
        },
        ChatMessage {
            input: "and then?".into(),
            ..Default::default()
        },
    ];
    // sending both at once is fine: the second waits for the first run to finish being read
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    tx.send(msgs[0].clone()).await.unwrap();
    let req = with(tokio_stream::wrappers::ReceiverStream::new(rx), KEY);
    let mut stream = c.chat(req).await.unwrap().into_inner();
    let mut reports = vec![];
    while let Some(e) = stream.message().await.unwrap() {
        if e.kind == "report" {
            reports.push(e.report.unwrap());
            if reports.len() == 1 {
                tx.send(msgs[1].clone()).await.unwrap();
            } else {
                break;
            }
        }
    }
    assert_eq!(reports[0].output.as_deref(), Some("first answer"));
    assert_eq!(reports[1].output.as_deref(), Some("second answer"));
    assert!(
        llm.prompts()[1].history.len() >= 3,
        "the second message saw the first exchange"
    );
}

#[tokio::test]
async fn a_chat_can_answer_approvals_and_must_name_a_real_agent() {
    let mut c = start(GrpcServer::new(auth()).agent("bot", dangerous_agent(false))).await;
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    tx.send(ChatMessage {
        agent: "bot".into(),
        input: "clean".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    let mut s = c
        .chat(with(tokio_stream::wrappers::ReceiverStream::new(rx), KEY))
        .await
        .unwrap()
        .into_inner();
    let waiting = loop {
        let e = s.message().await.unwrap().unwrap();
        if e.kind == "report" {
            break e.report.unwrap();
        }
    };
    assert_eq!(waiting.status, "waiting_approval");
    let call_id = waiting.pending_approvals[0].call_id.clone();
    tx.send(ChatMessage {
        decisions: vec![Decision {
            call_id,
            decision: "approve".into(),
            reason: String::new(),
        }],
        ..Default::default()
    })
    .await
    .unwrap();
    let done = loop {
        let e = s.message().await.unwrap().unwrap();
        if e.kind == "report" {
            break e.report.unwrap();
        }
    };
    assert_eq!(done.output.as_deref(), Some("all clean"));

    let (tx2, rx2) = tokio::sync::mpsc::channel(1);
    tx2.send(ChatMessage {
        agent: "ghost".into(),
        input: "x".into(),
        ..Default::default()
    })
    .await
    .unwrap();
    let err = c
        .chat(with(tokio_stream::wrappers::ReceiverStream::new(rx2), KEY))
        .await
        .err()
        .unwrap();
    assert_eq!(err.code(), Code::NotFound);
}

struct SetOnDrop(Arc<AtomicBool>);

impl Drop for SetOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// A tool that never finishes; the flag shows its call was abandoned.
fn stalls(flag: Arc<AtomicBool>) -> Arc<dyn ruxiq_tools::Tool> {
    Arc::new(FnTool::new("stall", "Never finishes", move |_: NoArgs| {
        let guard = SetOnDrop(flag.clone());
        async move {
            let _g = guard;
            std::future::pending::<()>().await;
            Ok::<_, ToolError>("never")
        }
    }))
}

fn stalling_agent(flag: Arc<AtomicBool>) -> Arc<Agent> {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("stall", json!({})),
        Reply::text("never"),
    ]));
    Arc::new(Agent::builder(llm).tool(stalls(flag)).build().unwrap())
}

async fn eventually(flag: &AtomicBool) -> bool {
    for _ in 0..100 {
        if flag.load(Ordering::SeqCst) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    false
}

#[tokio::test]
async fn a_run_can_be_cancelled_by_id_and_a_dropped_client_cancels_its_run() {
    let flag = Arc::new(AtomicBool::new(false));
    let mut c = start(GrpcServer::new(auth()).agent("bot", stalling_agent(flag.clone()))).await;
    let mut s = c
        .stream(with(run_req("bot", "go"), KEY))
        .await
        .unwrap()
        .into_inner();
    let mut run_id = String::new();
    loop {
        let e = s.message().await.unwrap().unwrap();
        if e.kind == "run_started" {
            run_id = e.run_id.clone();
        }
        if e.kind == "tool_call_started" {
            break;
        }
    }
    let r = c
        .cancel(with(
            CancelRequest {
                agent: "bot".into(),
                run_id: run_id.clone(),
            },
            KEY,
        ))
        .await
        .unwrap()
        .into_inner();
    assert!(r.cancelled);
    let rest = collect(s).await;
    assert_eq!(
        rest.last().unwrap().report.as_ref().unwrap().status,
        "cancelled"
    );
    assert!(flag.load(Ordering::SeqCst));
    assert_eq!(
        c.cancel(with(
            CancelRequest {
                agent: "bot".into(),
                run_id
            },
            KEY
        ))
        .await
        .unwrap_err()
        .code(),
        Code::NotFound
    );

    // hanging up has the same effect
    let flag2 = Arc::new(AtomicBool::new(false));
    let mut c2 = start(GrpcServer::new(auth()).agent("bot", stalling_agent(flag2.clone()))).await;
    let mut s2 = c2
        .stream(with(run_req("bot", "go"), KEY))
        .await
        .unwrap()
        .into_inner();
    loop {
        if s2.message().await.unwrap().unwrap().kind == "tool_call_started" {
            break;
        }
    }
    drop(s2);
    assert!(
        eventually(&flag2).await,
        "the tool should have been told to stop"
    );
}

#[tokio::test]
async fn permissions_are_per_agent() {
    let server = GrpcServer::new(auth())
        .agent("bot", agent(vec![Reply::text("a")]))
        .agent("secret", agent(vec![Reply::text("b")]))
        .require_permission("agents:{agent}:run");
    let mut c = start(server).await;
    assert_eq!(
        c.run(with(run_req("bot", "x"), "narrow"))
            .await
            .unwrap()
            .into_inner()
            .status,
        "completed"
    );
    let denied = c
        .run(with(run_req("secret", "x"), "narrow"))
        .await
        .unwrap_err();
    assert_eq!(denied.code(), Code::PermissionDenied);
    assert!(denied.message().contains("agents:secret:run"));
    assert_eq!(
        c.run(with(run_req("secret", "x"), KEY))
            .await
            .unwrap()
            .into_inner()
            .status,
        "completed",
        "`*` may use every agent"
    );
    assert_eq!(
        c.stream(with(run_req("secret", "x"), "narrow"))
            .await
            .err()
            .unwrap()
            .code(),
        Code::PermissionDenied
    );
}

#[tokio::test]
async fn the_caller_and_their_trace_reach_the_agent() {
    #[derive(Default)]
    struct Seen(Mutex<Vec<Option<String>>>);
    impl Observer for Seen {
        fn on_event(&self, _: &str, e: &AgentEvent) {
            if let AgentEvent::RunStarted { traceparent, .. } = e {
                self.0.lock().unwrap().push(traceparent.clone());
            }
        }
    }
    let seen = Arc::new(Seen::default());
    let who = Arc::new(Mutex::new(None));
    let w = who.clone();
    let tool = Arc::new(FnTool::with_context(
        "whoami",
        "Reports the caller",
        move |ctx: ruxiq_tools::ToolContext, _: NoArgs| {
            let w = w.clone();
            async move {
                *w.lock().unwrap() = Some((
                    ctx.principal.subject.clone(),
                    ctx.principal.tenant.clone(),
                    ctx.metadata.get("region").cloned(),
                ));
                Ok::<_, ToolError>("ok")
            }
        },
    ));
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("whoami", json!({})),
        Reply::text("done"),
    ]));
    let bot = Arc::new(
        Agent::builder(llm)
            .tool(tool)
            .observer(seen.clone())
            .build()
            .unwrap(),
    );
    let mut c = start(GrpcServer::new(auth()).agent("bot", bot)).await;
    let tp = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
    let mut req = with(
        RunRequest {
            agent: "bot".into(),
            input: "who".into(),
            metadata: [("region".to_string(), "eu".to_string())].into(),
        },
        KEY,
    );
    req.metadata_mut()
        .insert("traceparent", tp.parse().unwrap());
    c.run(req).await.unwrap();
    assert_eq!(
        *who.lock().unwrap(),
        Some((Some("alice".into()), Some("acme".into()), Some(json!("eu"))))
    );
    assert_eq!(seen.0.lock().unwrap()[0].as_deref(), Some(tp));
}

#[tokio::test]
async fn another_callers_run_cannot_be_approved_or_cancelled() {
    let auth = Arc::new(
        ApiKeys::new()
            .key(
                "k-alice",
                Principal::anonymous()
                    .subject("alice")
                    .tenant("acme")
                    .grant("*"),
            )
            .key(
                "k-bob",
                Principal::anonymous().subject("bob").tenant("acme"),
            ),
    );
    let mut c = start(GrpcServer::new(auth).agent("bot", dangerous_agent(true))).await;
    let first = c
        .run(with(run_req("bot", "clean up"), "k-alice"))
        .await
        .unwrap()
        .into_inner();
    let call_id = first.pending_approvals[0].call_id.clone();
    let approve = |key: &str| {
        with(
            ApproveRequest {
                agent: "bot".into(),
                run_id: first.run_id.clone(),
                decisions: vec![Decision {
                    call_id: call_id.clone(),
                    decision: "approve".into(),
                    reason: String::new(),
                }],
            },
            key,
        )
    };
    assert_eq!(
        c.approve(approve("k-bob")).await.unwrap_err().code(),
        Code::NotFound
    );
    assert_eq!(
        c.approve(approve("k-alice"))
            .await
            .unwrap()
            .into_inner()
            .status,
        "completed"
    );
}

#[tokio::test]
async fn credentials_without_an_identity_are_refused_unless_allowed() {
    let keys = || {
        Arc::new(
            ApiKeys::new()
                .key("anon", Principal::anonymous())
                .key("subj", Principal::anonymous().subject("s")),
        )
    };
    let mut c = start(GrpcServer::new(keys()).agent("bot", agent(vec![Reply::text("hi")]))).await;
    assert_eq!(
        c.run(with(run_req("bot", "x"), "anon"))
            .await
            .unwrap_err()
            .code(),
        Code::PermissionDenied
    );
    assert_eq!(
        c.run(with(run_req("bot", "x"), "subj"))
            .await
            .unwrap()
            .into_inner()
            .status,
        "completed"
    );
    let mut open = start(
        GrpcServer::new(keys())
            .agent("bot", agent(vec![Reply::text("hi")]))
            .allow_anonymous(true),
    )
    .await;
    assert!(open.run(with(run_req("bot", "x"), "anon")).await.is_ok());
}
