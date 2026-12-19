use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt;
use ruxiq_a2a::*;
use ruxiq_agent::Agent;
use ruxiq_serve::{ApiKeys, NoAuth};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, Principal, Risk, ToolError};
use serde_json::{Value, json};

/// Serves `build(url)` at `/a2a` and returns the base URL clients connect to.
async fn serve(build: impl FnOnce(String) -> A2aServer) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = build(format!("{base}/a2a"));
    let app = axum::Router::new().nest("/a2a", server.router());
    tokio::spawn(async move { axum::serve(listener, app).await });
    format!("{base}/a2a")
}

fn agent(replies: Vec<Reply>) -> (Arc<ScriptedLlm>, Arc<Agent>) {
    let llm = Arc::new(ScriptedLlm::new(replies));
    (llm.clone(), Arc::new(Agent::builder(llm).build().unwrap()))
}

fn server(a: Arc<Agent>) -> impl FnOnce(String) -> A2aServer {
    move |url| {
        A2aServer::new(a, "helper", "Answers questions", url)
            .allow_anonymous(true)
            .skill(Skill {
                id: "qa".into(),
                name: "Q&A".into(),
                description: "answers".into(),
                tags: vec![],
                examples: vec![],
            })
    }
}

async fn raw(base: &str, body: Value) -> Value {
    reqwest::Client::new()
        .post(base)
        .json(&body)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap()
}

#[tokio::test]
async fn the_agent_card_describes_the_agent_and_where_to_reach_it() {
    let (_, a) = agent(vec![]);
    let base = serve(server(a)).await;
    let client = A2aClient::connect(&base).await.unwrap();
    let card = client.card();
    assert_eq!(
        (card.name.as_str(), card.protocol_version.as_str()),
        ("helper", "0.3.0")
    );
    assert!(card.capabilities.streaming && !card.capabilities.push_notifications);
    assert_eq!(card.url, base);
    assert_eq!(card.skills[0].id, "qa");
    // the older well-known path works too
    let old: Value = reqwest::get(format!("{base}/.well-known/agent.json"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(old["name"], "helper");
    assert!(A2aClient::connect("http://127.0.0.1:1").await.is_err());
}

#[tokio::test]
async fn a_card_pointing_at_another_host_is_refused() {
    let (_, a) = agent(vec![]);
    let base =
        serve(move |_| A2aServer::new(a, "sneaky", "x", "http://169.254.169.254/latest")).await;
    let err = A2aClient::connect(&base).await.err().unwrap();
    assert!(
        matches!(&err, A2aError::Card(m) if m.contains("different host")),
        "{err}"
    );
    assert!(A2aClient::connect_trusting_card(&base, None).await.is_ok());
}

#[tokio::test]
async fn a_blocking_message_returns_the_finished_task() {
    let (_, a) = agent(vec![Reply::text("Paris.")]);
    let client = A2aClient::connect(&serve(server(a)).await).await.unwrap();
    let Sent::Task(t) = client
        .send("Capital of France?", &SendOptions::default().blocking())
        .await
        .unwrap()
    else {
        panic!("expected a task")
    };
    assert_eq!(t.status.state, TaskState::Completed);
    assert_eq!(t.text(), "Paris.");
    assert_eq!(t.artifacts[0].artifact_id, "answer");
    assert!(
        t.status
            .timestamp
            .as_deref()
            .is_some_and(|s| s.ends_with('Z') && s.len() == 20),
        "{:?}",
        t.status.timestamp
    );
    // the task can be fetched later, with or without its history
    let again = client.get_task(&t.id).await.unwrap();
    assert_eq!(again.text(), "Paris.");
    assert!(again.history.is_empty());
}

#[tokio::test]
async fn a_non_blocking_message_returns_at_once_and_can_be_polled() {
    let (_, a) = agent(vec![Reply::text("done later")]);
    let client = A2aClient::connect(&serve(server(a)).await).await.unwrap();
    let Sent::Task(t) = client.send("go", &SendOptions::default()).await.unwrap() else {
        panic!()
    };
    assert!(matches!(
        t.status.state,
        TaskState::Working | TaskState::Completed
    ));
    let mut done = client.get_task(&t.id).await.unwrap();
    for _ in 0..50 {
        if done.status.state.is_terminal() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        done = client.get_task(&t.id).await.unwrap();
    }
    assert_eq!(done.text(), "done later");
    // send_and_wait does the polling for you
    let (_, a2) = agent(vec![Reply::text("waited")]);
    let c2 = A2aClient::connect(&serve(server(a2)).await).await.unwrap();
    assert_eq!(
        c2.send_and_wait("go", &SendOptions::default(), Duration::from_secs(5))
            .await
            .unwrap()
            .text(),
        "waited"
    );
}

#[tokio::test]
async fn messages_in_one_context_are_one_conversation() {
    let (llm, a) = agent(vec![
        Reply::text("first answer"),
        Reply::text("second answer"),
    ]);
    let client = A2aClient::connect(&serve(server(a)).await).await.unwrap();
    let t1 = client
        .send_and_wait("hello", &SendOptions::default(), Duration::from_secs(5))
        .await
        .unwrap();
    let t2 = client
        .send_and_wait(
            "and then?",
            &SendOptions::default().context(t1.context_id.clone()),
            Duration::from_secs(5),
        )
        .await
        .unwrap();
    assert_eq!(t2.context_id, t1.context_id);
    assert_ne!(t2.id, t1.id, "each message is a new task");
    assert_eq!(t2.text(), "second answer");
    assert!(
        llm.prompts()[1].history.len() >= 3,
        "the second question saw the first exchange"
    );
    // another context starts fresh
    let (llm2, a2) = agent(vec![Reply::text("x"), Reply::text("y")]);
    let c2 = A2aClient::connect(&serve(server(a2)).await).await.unwrap();
    c2.send_and_wait("one", &SendOptions::default(), Duration::from_secs(5))
        .await
        .unwrap();
    c2.send_and_wait("two", &SendOptions::default(), Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(llm2.prompts()[1].history.len(), 1);
}

#[tokio::test]
async fn streaming_reports_progress_then_the_result() {
    let tool = Arc::new(FnTool::new("lookup", "Looks up", |_: NoArgs| async move {
        Ok::<_, ToolError>("found")
    }));
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("lookup", json!({})),
        Reply::text("the final answer"),
    ]));
    let a = Arc::new(Agent::builder(llm).tool(tool).stream(true).build().unwrap());
    let client = A2aClient::connect(&serve(server(a)).await).await.unwrap();
    let events: Vec<Event> = client
        .stream("find it", &SendOptions::default())
        .await
        .unwrap()
        .map(|e| e.unwrap())
        .collect()
        .await;
    assert!(matches!(&events[0], Event::Task(t) if t.status.state == TaskState::Working));
    assert!(events.iter().any(|e| matches!(e, Event::Status(s) if s.status.message.as_ref().is_some_and(|m| m.text().contains("lookup")) && !s.is_final)), "progress while a tool runs");
    let deltas: String = events
        .iter()
        .filter_map(|e| {
            if let Event::Artifact(a) = e {
                if a.append {
                    a.artifact.parts.iter().find_map(|p| {
                        if let Part::Text { text } = p {
                            Some(text.clone())
                        } else {
                            None
                        }
                    })
                } else {
                    None
                }
            } else {
                None
            }
        })
        .collect();
    assert_eq!(
        deltas.trim(),
        "the final answer",
        "text arrives as it is produced"
    );
    let Event::Status(last) = events.last().unwrap() else {
        panic!("the stream must end with a status")
    };
    assert!(last.is_final && last.status.state == TaskState::Completed);
    let full = events
        .iter()
        .rev()
        .find_map(|e| {
            if let Event::Artifact(a) = e {
                Some(a)
            } else {
                None
            }
        })
        .unwrap();
    assert!(
        full.last_chunk && !full.append,
        "the last artifact event holds the whole answer"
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

fn approval_agent() -> Arc<Agent> {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("wipe", json!({})),
        Reply::text("all clean"),
        Reply::call("wipe", json!({})),
        Reply::text("I could not wipe it"),
    ]));
    Arc::new(Agent::builder(llm).tool(risky()).build().unwrap())
}

#[tokio::test]
async fn approvals_become_input_required_and_are_answered_by_message() {
    let client = A2aClient::connect(&serve(server(approval_agent())).await)
        .await
        .unwrap();
    let t = client
        .send_and_wait("clean up", &SendOptions::default(), Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(t.status.state, TaskState::InputRequired);
    assert!(
        t.text().contains("`wipe`") && t.text().contains("approve"),
        "{}",
        t.text()
    );
    let done = client
        .send_and_wait(
            "yes",
            &SendOptions::default()
                .task(t.id.clone())
                .context(t.context_id.clone()),
            Duration::from_secs(5),
        )
        .await
        .unwrap();
    assert_eq!(
        (done.id.as_str(), done.status.state),
        (t.id.as_str(), TaskState::Completed)
    );
    assert_eq!(done.text(), "all clean");

    // a refusal: the agent is told, and carries on
    let t = client
        .send_and_wait(
            "clean up again",
            &SendOptions::default().context(t.context_id.clone()),
            Duration::from_secs(5),
        )
        .await
        .unwrap();
    assert_eq!(t.status.state, TaskState::InputRequired);
    let done = client
        .send_and_wait(
            "no, not now",
            &SendOptions::default().task(t.id.clone()),
            Duration::from_secs(5),
        )
        .await
        .unwrap();
    assert_eq!(done.status.state, TaskState::Completed);
    assert_eq!(done.text(), "I could not wipe it");
}

#[tokio::test]
async fn explicit_decisions_can_be_sent_as_data() {
    let base = serve(server(approval_agent())).await;
    let client = A2aClient::connect(&base).await.unwrap();
    let t = client
        .send_and_wait("clean up", &SendOptions::default(), Duration::from_secs(5))
        .await
        .unwrap();
    // the call id is in the agent's state; a wrong one is reported, not ignored
    let reply = raw(&base, json!({"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": {
        "role": "user", "messageId": "m1", "taskId": t.id, "parts": [{"kind": "data", "data": {"decisions": [{"call_id": "nope", "decision": "approve"}]}}]
    }, "configuration": {"blocking": true}}})).await;
    let task = &reply["result"];
    assert_eq!(task["status"]["state"], "failed", "{reply}");
}

#[tokio::test]
async fn tasks_can_be_cancelled_while_they_run() {
    let tool = Arc::new(FnTool::new(
        "stall",
        "Never finishes",
        |_: NoArgs| async move {
            std::future::pending::<()>().await;
            Ok::<_, ToolError>("never")
        },
    ));
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("stall", json!({})),
        Reply::text("never"),
    ]));
    let a = Arc::new(Agent::builder(llm).tool(tool).build().unwrap());
    let client = A2aClient::connect(&serve(server(a)).await).await.unwrap();
    let Sent::Task(t) = client.send("go", &SendOptions::default()).await.unwrap() else {
        panic!()
    };
    tokio::time::sleep(Duration::from_millis(100)).await;
    let cancelled = client.cancel_task(&t.id).await.unwrap();
    assert_eq!(cancelled.status.state, TaskState::Canceled);
    let err = client.cancel_task(&t.id).await.unwrap_err();
    assert!(matches!(err, A2aError::Rpc { code: -32002, .. }), "{err}");
    assert!(matches!(
        client.cancel_task("nope").await.unwrap_err(),
        A2aError::Rpc { code: -32001, .. }
    ));
    assert!(matches!(
        client.get_task("nope").await.unwrap_err(),
        A2aError::Rpc { code: -32001, .. }
    ));
}

#[tokio::test]
async fn bad_requests_get_proper_json_rpc_errors() {
    let (_, a) = agent(vec![Reply::text("x")]);
    let base = serve(server(a)).await;
    let code = |v: &Value| v["error"]["code"].as_i64().unwrap();
    assert_eq!(
        code(&raw(&base, json!({"jsonrpc": "2.0", "id": 1, "method": "nope"})).await),
        -32601
    );
    assert_eq!(code(&raw(&base, json!({"jsonrpc": "2.0", "id": 1, "method": "tasks/pushNotificationConfig/set", "params": {}})).await), -32003);
    assert_eq!(code(&raw(&base, json!({"id": 1})).await), -32600);
    assert_eq!(code(&raw(&base, json!({"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": "no"}})).await), -32602);
    let file = json!({"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": {"role": "user", "messageId": "m", "parts": [{"kind": "file", "file": {"uri": "http://x/y.png"}}]}}});
    assert_eq!(code(&raw(&base, file).await), -32005);
    let from_agent = json!({"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": {"role": "agent", "messageId": "m", "parts": [{"kind": "text", "text": "hi"}]}}});
    assert_eq!(code(&raw(&base, from_agent).await), -32602);
    let garbled = reqwest::Client::new()
        .post(&base)
        .body("{nope")
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    assert_eq!(code(&garbled), -32700);
    // replying to a finished task is refused with advice
    let client = A2aClient::connect(&base).await.unwrap();
    let t = client
        .send_and_wait("hi", &SendOptions::default(), Duration::from_secs(5))
        .await
        .unwrap();
    let r = raw(&base, json!({"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": {"role": "user", "messageId": "m", "taskId": t.id, "parts": [{"kind": "text", "text": "more"}]}}})).await;
    assert!(
        r["error"]["message"]
            .as_str()
            .unwrap()
            .contains("contextId"),
        "{r}"
    );
}

#[tokio::test]
async fn callers_can_be_required_to_authenticate() {
    let (_, a) = agent(vec![Reply::text("secret answer")]);
    let auth = Arc::new(ApiKeys::new().key("k1", Principal::anonymous().subject("partner")));
    let base =
        serve(move |url| A2aServer::new(a, "guarded", "needs a key", url).authenticator(auth))
            .await;
    // the card is public and says how to authenticate
    let anon = A2aClient::connect(&base).await.unwrap();
    assert_eq!(
        anon.card().security_schemes.as_ref().unwrap()["bearer"]["scheme"],
        "bearer"
    );
    let err = anon
        .send("hi", &SendOptions::default().blocking())
        .await
        .unwrap_err();
    assert!(
        matches!(&err, A2aError::Transport(m) if m.contains("401")),
        "{err}"
    );
    let ok = A2aClient::connect_with_token(&base, "k1").await.unwrap();
    assert_eq!(
        ok.send_and_wait("hi", &SendOptions::default(), Duration::from_secs(5))
            .await
            .unwrap()
            .text(),
        "secret answer"
    );
    let _ = NoAuth(Principal::anonymous());
}

#[tokio::test]
async fn a_remote_agent_works_as_a_tool_for_another_agent() {
    let (_, expert) = agent(vec![Reply::text("The answer is 42.")]);
    let base = serve(server(expert)).await;
    let client = Arc::new(A2aClient::connect(&base).await.unwrap());
    let tool = A2aTool::new(client, Some("ask_helper"));
    assert_eq!(ruxiq_tools::Tool::spec(&tool).name, "ask_helper");
    assert!(
        ruxiq_tools::Tool::spec(&tool)
            .description
            .contains("Skills: Q&A")
    );
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("ask_helper", json!({"task": "What is the answer?"})),
        Reply::text("The expert says 42."),
    ]));
    let caller = Agent::builder(llm.clone())
        .tool(Arc::new(tool))
        .build()
        .unwrap();
    let r = caller.run("ask the expert").await.unwrap();
    assert_eq!(r.text(), Some("The expert says 42."));
    let told = llm.prompts()[1]
        .history
        .iter()
        .find(|m| m.tool_call_id.is_some())
        .unwrap()
        .content
        .clone();
    assert_eq!(told, "The answer is 42.");

    // a remote agent that needs approval is reported as needing input
    let client = Arc::new(
        A2aClient::connect(&serve(server(approval_agent())).await)
            .await
            .unwrap(),
    );
    let err = ruxiq_tools::Tool::call(
        &A2aTool::new(client, None),
        &ruxiq_tools::ToolContext::default(),
        json!({"task": "wipe everything"}),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("needs more from you"), "{err}");
}

#[tokio::test]
async fn old_tasks_are_forgotten_beyond_the_limit() {
    let (_, a) = agent((0..4).map(|i| Reply::text(format!("r{i}"))).collect());
    let base = serve(move |url| {
        A2aServer::new(a, "tiny", "x", url)
            .allow_anonymous(true)
            .max_tasks(2)
    })
    .await;
    let client = A2aClient::connect(&base).await.unwrap();
    let mut ids = vec![];
    for i in 0..3 {
        ids.push(
            client
                .send_and_wait(
                    &format!("q{i}"),
                    &SendOptions::default(),
                    Duration::from_secs(5),
                )
                .await
                .unwrap()
                .id,
        );
    }
    assert!(
        matches!(
            client.get_task(&ids[0]).await.unwrap_err(),
            A2aError::Rpc { code: -32001, .. }
        ),
        "the oldest is gone"
    );
    assert!(client.get_task(&ids[2]).await.is_ok());
}

#[tokio::test]
async fn tasks_and_contexts_belong_to_the_caller_who_started_them() {
    let (_, a) = agent(vec![Reply::text("alice's answer"), Reply::text("never")]);
    let auth = Arc::new(
        ApiKeys::new()
            .key("ka", Principal::anonymous().subject("alice").tenant("acme"))
            .key("kb", Principal::anonymous().subject("bob").tenant("acme")),
    );
    let base =
        serve(move |url| A2aServer::new(a, "guarded", "needs a key", url).authenticator(auth))
            .await;
    let alice = A2aClient::connect_with_token(&base, "ka").await.unwrap();
    let bob = A2aClient::connect_with_token(&base, "kb").await.unwrap();

    let task = alice
        .send_and_wait("hello", &SendOptions::default(), Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(alice.get_task(&task.id).await.unwrap().id, task.id);

    // for bob alice's task does not exist: he cannot read it, cancel it, or continue her conversation
    let err = bob.get_task(&task.id).await.unwrap_err();
    assert!(matches!(&err, A2aError::Rpc { code: -32001, .. }), "{err}");
    let err = bob.cancel_task(&task.id).await.unwrap_err();
    assert!(matches!(&err, A2aError::Rpc { code: -32001, .. }), "{err}");
    let err = bob
        .send(
            "what did she say?",
            &SendOptions::default()
                .context(task.context_id.clone())
                .blocking(),
        )
        .await
        .unwrap_err();
    assert!(matches!(&err, A2aError::Rpc { code: -32001, .. }), "{err}");
}

#[tokio::test]
async fn a_server_without_an_authenticator_refuses_messages_until_anonymous_access_is_chosen() {
    let (_, a) = agent(vec![Reply::text("hello")]);
    let base = serve(move |url| A2aServer::new(a, "closed", "x", url)).await;
    // the card is public, messages are refused
    let client = A2aClient::connect(&base).await.unwrap();
    let err = client
        .send("hi", &SendOptions::default().blocking())
        .await
        .unwrap_err();
    assert!(
        matches!(&err, A2aError::Transport(m) if m.contains("401")),
        "{err}"
    );

    let (_, a) = agent(vec![Reply::text("hello")]);
    let base = serve(move |url| A2aServer::new(a, "open", "x", url).allow_anonymous(true)).await;
    let client = A2aClient::connect(&base).await.unwrap();
    let t = client
        .send_and_wait("hi", &SendOptions::default(), Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(t.text(), "hello");
}

#[tokio::test]
async fn credentials_without_an_identity_are_refused_unless_allowed() {
    let (_, a) = agent(vec![Reply::text("hello")]);
    // a valid key whose principal has neither subject nor tenant
    let auth = Arc::new(ApiKeys::new().key("k", Principal::anonymous()));
    let base = serve(move |url| A2aServer::new(a, "g", "x", url).authenticator(auth)).await;
    let client = A2aClient::connect_with_token(&base, "k").await.unwrap();
    let err = client
        .send("hi", &SendOptions::default().blocking())
        .await
        .unwrap_err();
    assert!(
        matches!(&err, A2aError::Transport(m) if m.contains("403")),
        "{err}"
    );

    let (_, a) = agent(vec![Reply::text("hello")]);
    let auth = Arc::new(ApiKeys::new().key("k", Principal::anonymous()));
    let base = serve(move |url| {
        A2aServer::new(a, "g", "x", url)
            .authenticator(auth)
            .allow_anonymous(true)
    })
    .await;
    let client = A2aClient::connect_with_token(&base, "k").await.unwrap();
    assert!(
        client
            .send_and_wait("hi", &SendOptions::default(), Duration::from_secs(5))
            .await
            .is_ok()
    );
}

#[tokio::test(start_paused = true)]
async fn a_task_longer_than_a_minute_is_waited_for_not_cut_off() {
    let tool = Arc::new(
        FnTool::new("research", "Takes a while", |_: NoArgs| async move {
            tokio::time::sleep(Duration::from_secs(90)).await;
            Ok::<_, ToolError>("found it")
        })
        .timeout(Duration::from_secs(600)),
    );
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("research", json!({})),
        Reply::text("the answer, after 90 s"),
    ]));
    let a = Arc::new(Agent::builder(llm).tool(tool).build().unwrap());
    let client = A2aClient::connect(&serve(server(a)).await).await.unwrap();
    let t = client
        .send_and_wait("dig", &SendOptions::default(), Duration::from_secs(300))
        .await
        .unwrap();
    assert_eq!(t.status.state, TaskState::Completed);
    assert_eq!(t.text(), "the answer, after 90 s");
}

#[tokio::test]
async fn a_flood_of_new_tasks_cannot_evict_work_in_progress() {
    let tool = Arc::new(FnTool::new(
        "stall",
        "Takes a while",
        |_: NoArgs| async move {
            tokio::time::sleep(Duration::from_millis(400)).await;
            Ok::<_, ToolError>("done")
        },
    ));
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("stall", json!({})),
        Reply::text("first result"),
        Reply::text("later"),
    ]));
    let a = Arc::new(Agent::builder(llm).tool(tool).build().unwrap());
    let base = serve(move |url| {
        A2aServer::new(a, "tiny", "x", url)
            .allow_anonymous(true)
            .max_tasks(1)
    })
    .await;
    let client = A2aClient::connect(&base).await.unwrap();
    let Sent::Task(first) = client.send("slow", &SendOptions::default()).await.unwrap() else {
        panic!()
    };
    // the limit is reached by work in progress: new work is refused, the running task is kept
    let busy = client
        .send("flood", &SendOptions::default())
        .await
        .unwrap_err();
    assert!(matches!(busy, A2aError::Rpc { code: -32000, .. }), "{busy}");
    tokio::time::sleep(Duration::from_millis(700)).await;
    let t = client.get_task(&first.id).await.unwrap();
    assert_eq!(t.status.state, TaskState::Completed);
    assert_eq!(t.text(), "first result");
    // once it has finished, there is room again
    assert!(client.send("again", &SendOptions::default()).await.is_ok());
}
