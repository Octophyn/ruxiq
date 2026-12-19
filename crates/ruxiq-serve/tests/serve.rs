use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use ruxiq_agent::{Agent, AgentEvent, InMemoryRunStore, Observer};
use ruxiq_obs::Metrics;
use ruxiq_serve::{ApiKeys, NoAuth, Server};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, Principal, Risk, ToolError};
use serde_json::{Value, json};

const KEY: &str = "k-alice";

async fn start(server: Server) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(server.serve(listener));
    base
}

fn auth() -> Arc<ApiKeys> {
    Arc::new(ApiKeys::new().key(KEY, Principal::superuser().subject("alice").tenant("acme")))
}

fn agent(replies: Vec<Reply>) -> Arc<Agent> {
    Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(replies)))
            .build()
            .unwrap(),
    )
}

fn http() -> reqwest::Client {
    reqwest::Client::new()
}

fn post(c: &reqwest::Client, url: String, body: Value) -> reqwest::RequestBuilder {
    c.post(url).bearer_auth(KEY).json(&body)
}

/// Splits an SSE body into (event name, data) pairs.
fn sse(body: &str) -> Vec<(String, Value)> {
    body.replace("\r\n", "\n")
        .split("\n\n")
        .filter_map(|block| {
            let name = block
                .lines()
                .find_map(|l| l.strip_prefix("event:"))?
                .trim()
                .to_string();
            let data: String = block
                .lines()
                .filter_map(|l| l.strip_prefix("data:"))
                .map(str::trim_start)
                .collect::<Vec<_>>()
                .join("\n");
            Some((name, serde_json::from_str(&data).ok()?))
        })
        .collect()
}

#[tokio::test]
async fn requests_need_credentials_and_unknown_things_are_404() {
    let base = start(Server::new(auth()).agent("bot", agent(vec![Reply::text("hi")]))).await;
    let c = http();
    assert_eq!(
        c.get(format!("{base}/healthz"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap(),
        "ok"
    );
    assert_eq!(
        c.get(format!("{base}/v1/agents"))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    assert_eq!(
        c.get(format!("{base}/v1/agents"))
            .bearer_auth("wrong")
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    let ok = c
        .get(format!("{base}/v1/agents"))
        .bearer_auth(KEY)
        .send()
        .await
        .unwrap();
    assert_eq!(
        ok.json::<Value>().await.unwrap(),
        json!({"agents": ["bot"]})
    );
    assert_eq!(
        c.get(format!("{base}/v1/agents"))
            .header("x-api-key", KEY)
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        post(
            &c,
            format!("{base}/v1/agents/ghost/run"),
            json!({"input": "x"})
        )
        .send()
        .await
        .unwrap()
        .status(),
        404
    );
    assert_eq!(
        c.post(format!("{base}/v1/agents/bot/run"))
            .json(&json!({"input": "x"}))
            .send()
            .await
            .unwrap()
            .status(),
        401,
        "no key, no run"
    );
    assert!(
        post(&c, format!("{base}/v1/agents/bot/run"), json!({"wrong": 1}))
            .send()
            .await
            .unwrap()
            .status()
            .is_client_error()
    );
}

#[tokio::test]
async fn the_run_endpoint_returns_the_report() {
    let base =
        start(Server::new(auth()).agent("bot", agent(vec![Reply::text("42").with_usage(10, 2)])))
            .await;
    let r: Value = post(
        &http(),
        format!("{base}/v1/agents/bot/run"),
        json!({"input": "meaning of life?"}),
    )
    .send()
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    assert_eq!(r["output"], "42");
    assert_eq!(r["status"]["status"], "completed");
    assert_eq!(r["usage"]["total_tokens"], 12);
    assert!(r["run_id"].as_str().unwrap().starts_with("run_"));
}

#[tokio::test]
async fn events_stream_as_sse_ending_in_the_report() {
    let tool = Arc::new(FnTool::new("lookup", "Looks up", |_: NoArgs| async move {
        Ok::<_, ToolError>("found")
    }));
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("lookup", json!({})),
        Reply::text("done"),
    ]));
    let bot = Arc::new(Agent::builder(llm).tool(tool).build().unwrap());
    let base = start(Server::new(auth()).agent("bot", bot)).await;
    let resp = post(
        &http(),
        format!("{base}/v1/agents/bot/stream"),
        json!({"input": "go"}),
    )
    .send()
    .await
    .unwrap();
    assert!(
        resp.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );
    let events = sse(&resp.text().await.unwrap());
    let names: Vec<_> = events.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names.first(), Some(&"run_started"));
    assert_eq!(names.last(), Some(&"report"));
    for n in [
        "step_started",
        "model_replied",
        "tool_call_started",
        "tool_call_finished",
        "run_finished",
    ] {
        assert!(names.contains(&n), "{n} missing from {names:?}");
    }
    assert_eq!(events.last().unwrap().1["output"], "done");
    let tool_event = events
        .iter()
        .find(|(n, _)| n == "tool_call_finished")
        .unwrap();
    assert_eq!(tool_event.1["tool"], "lookup");
}

#[tokio::test]
async fn ndjson_is_available_for_clients_without_sse() {
    let base = start(Server::new(auth()).agent("bot", agent(vec![Reply::text("hello")]))).await;
    let resp = post(
        &http(),
        format!("{base}/v1/agents/bot/stream"),
        json!({"input": "hi"}),
    )
    .header("accept", "application/x-ndjson")
    .send()
    .await
    .unwrap();
    assert_eq!(resp.headers()["content-type"], "application/x-ndjson");
    let lines: Vec<Value> = resp
        .text()
        .await
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.first().unwrap()["event"], "run_started");
    let last = lines.last().unwrap();
    assert_eq!(
        (last["event"].as_str(), last["output"].as_str()),
        (Some("report"), Some("hello"))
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

#[tokio::test]
async fn approvals_can_be_answered_over_http_after_the_stream_ends() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("wipe", json!({})),
        Reply::text("all clean"),
    ]));
    let bot = Arc::new(
        Agent::builder(llm)
            .tool(risky())
            .run_store(Arc::new(InMemoryRunStore::new()))
            .build()
            .unwrap(),
    );
    let base = start(Server::new(auth()).agent("bot", bot)).await;
    let c = http();
    let events = sse(&post(
        &c,
        format!("{base}/v1/agents/bot/stream"),
        json!({"input": "clean up"}),
    )
    .send()
    .await
    .unwrap()
    .text()
    .await
    .unwrap());
    let report = &events.last().unwrap().1;
    assert_eq!(report["status"]["status"], "waiting_approval");
    let (run_id, call_id) = (
        report["run_id"].as_str().unwrap().to_string(),
        report["pending_approvals"][0]["call_id"]
            .as_str()
            .unwrap()
            .to_string(),
    );

    let state: Value = c
        .get(format!("{base}/v1/agents/bot/runs/{run_id}"))
        .bearer_auth(KEY)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(state["pending_approvals"][0]["tool"], "wipe");

    let done: Value = post(
        &c,
        format!("{base}/v1/agents/bot/runs/{run_id}/approvals"),
        json!({"decisions": [{"call_id": call_id, "decision": "approve"}]}),
    )
    .send()
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    assert_eq!(done["status"]["status"], "completed");
    assert_eq!(done["output"], "all clean");
    // answering again is a conflict, not a crash
    let again = post(
        &c,
        format!("{base}/v1/agents/bot/runs/{run_id}/approvals"),
        json!({"decisions": [{"call_id": call_id, "decision": "approve"}]}),
    )
    .send()
    .await
    .unwrap();
    assert_eq!(again.status(), 409);
    assert_eq!(
        c.get(format!("{base}/v1/agents/bot/runs/nope"))
            .bearer_auth(KEY)
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
}

#[tokio::test]
async fn an_agent_without_a_run_store_cannot_look_up_runs() {
    let base = start(Server::new(auth()).agent("bot", agent(vec![]))).await;
    assert_eq!(
        http()
            .get(format!("{base}/v1/agents/bot/runs/x"))
            .bearer_auth(KEY)
            .send()
            .await
            .unwrap()
            .status(),
        501
    );
}

/// Sets the flag when dropped: the registry drops a tool's future when its call is cancelled.
struct SetOnDrop(Arc<AtomicBool>);

impl Drop for SetOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// A tool that never finishes by itself; the flag shows when its call was abandoned.
fn waits_for_cancel(flag: Arc<AtomicBool>) -> Arc<dyn ruxiq_tools::Tool> {
    Arc::new(FnTool::new("wait", "Waits", move |_: NoArgs| {
        let guard = SetOnDrop(flag.clone());
        async move {
            let _guard = guard;
            std::future::pending::<()>().await;
            Ok::<_, ToolError>("never")
        }
    }))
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
async fn a_client_that_disconnects_cancels_its_run() {
    let flag = Arc::new(AtomicBool::new(false));
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("wait", json!({})),
        Reply::text("never"),
    ]));
    let bot = Arc::new(
        Agent::builder(llm)
            .tool(waits_for_cancel(flag.clone()))
            .build()
            .unwrap(),
    );
    let base = start(Server::new(auth()).agent("bot", bot)).await;
    let resp = post(
        &http(),
        format!("{base}/v1/agents/bot/stream"),
        json!({"input": "go"}),
    )
    .send()
    .await
    .unwrap();
    let mut body = resp.bytes_stream();
    let first = body.next().await.unwrap().unwrap();
    assert!(String::from_utf8_lossy(&first).contains("run_started"));
    drop(body); // the client hangs up
    assert!(eventually(&flag).await, "the tool was never told to stop");

    // with cancel_on_disconnect off the run carries on
    let flag2 = Arc::new(AtomicBool::new(false));
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("wait", json!({})),
        Reply::text("never"),
    ]));
    let bot = Arc::new(
        Agent::builder(llm)
            .tool(waits_for_cancel(flag2.clone()))
            .build()
            .unwrap(),
    );
    let base = start(
        Server::new(auth())
            .agent("bot", bot)
            .cancel_on_disconnect(false),
    )
    .await;
    let resp = post(
        &http(),
        format!("{base}/v1/agents/bot/stream"),
        json!({"input": "go"}),
    )
    .send()
    .await
    .unwrap();
    let mut body = resp.bytes_stream();
    body.next().await.unwrap().unwrap();
    drop(body);
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        !flag2.load(Ordering::SeqCst),
        "the run should not have been cancelled"
    );
}

#[tokio::test]
async fn a_run_can_be_cancelled_by_id() {
    let flag = Arc::new(AtomicBool::new(false));
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("wait", json!({})),
        Reply::text("never"),
    ]));
    let bot = Arc::new(
        Agent::builder(llm)
            .tool(waits_for_cancel(flag.clone()))
            .build()
            .unwrap(),
    );
    let base = start(Server::new(auth()).agent("bot", bot)).await;
    let c = http();
    let resp = post(
        &c,
        format!("{base}/v1/agents/bot/stream"),
        json!({"input": "go"}),
    )
    .send()
    .await
    .unwrap();
    let mut body = resp.bytes_stream();
    let mut seen = String::new();
    while !seen.contains("tool_call_started") {
        seen.push_str(&String::from_utf8_lossy(
            &body.next().await.unwrap().unwrap(),
        ));
    }
    let run_id = sse(&seen)
        .into_iter()
        .find(|(n, _)| n == "run_started")
        .unwrap()
        .1["run_id"]
        .as_str()
        .unwrap()
        .to_string();
    let r = post(
        &c,
        format!("{base}/v1/agents/bot/runs/{run_id}/cancel"),
        json!({}),
    )
    .send()
    .await
    .unwrap();
    assert_eq!(r.json::<Value>().await.unwrap(), json!({"cancelled": true}));
    let mut rest = String::new();
    while let Some(Ok(chunk)) = body.next().await {
        rest.push_str(&String::from_utf8_lossy(&chunk));
    }
    seen.push_str(&rest);
    assert_eq!(
        sse(&seen).last().unwrap().1["status"]["status"],
        "cancelled"
    );
    assert!(flag.load(Ordering::SeqCst));
    assert_eq!(
        post(
            &c,
            format!("{base}/v1/agents/bot/runs/{run_id}/cancel"),
            json!({})
        )
        .send()
        .await
        .unwrap()
        .status(),
        404,
        "it is no longer running"
    );
}

#[tokio::test]
async fn the_caller_is_the_principal_and_their_trace_continues() {
    #[derive(Default)]
    struct Seen(Mutex<Vec<Option<String>>>);
    impl Observer for Seen {
        fn on_event(&self, _: &str, e: &AgentEvent) {
            if let AgentEvent::RunStarted { traceparent, .. } = e {
                self.0.lock().unwrap().push(traceparent.clone());
            }
        }
    }
    let who = Arc::new(Mutex::new(None));
    let w = who.clone();
    let tool = Arc::new(FnTool::with_context(
        "whoami",
        "Reports the caller",
        move |ctx: ruxiq_tools::ToolContext, _: NoArgs| {
            let w = w.clone();
            async move {
                *w.lock().unwrap() =
                    Some((ctx.principal.subject.clone(), ctx.principal.tenant.clone()));
                Ok::<_, ToolError>("ok")
            }
        },
    ));
    let seen = Arc::new(Seen::default());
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
    let base = start(Server::new(auth()).agent("bot", bot)).await;
    let tp = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
    post(
        &http(),
        format!("{base}/v1/agents/bot/run"),
        json!({"input": "who am i"}),
    )
    .header("traceparent", tp)
    .send()
    .await
    .unwrap();
    assert_eq!(
        *who.lock().unwrap(),
        Some((Some("alice".to_string()), Some("acme".to_string())))
    );
    assert_eq!(seen.0.lock().unwrap()[0].as_deref(), Some(tp));
}

#[tokio::test]
async fn metrics_are_served_in_prometheus_format() {
    let metrics = Arc::new(Metrics::new());
    let bot = Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("x")])))
            .name("bot")
            .observer(metrics.clone())
            .build()
            .unwrap(),
    );
    let base = start(Server::new(auth()).agent("bot", bot).metrics(metrics)).await;
    let c = http();
    post(
        &c,
        format!("{base}/v1/agents/bot/run"),
        json!({"input": "x"}),
    )
    .send()
    .await
    .unwrap();
    assert_eq!(
        c.get(format!("{base}/metrics"))
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    let text = c
        .get(format!("{base}/metrics"))
        .bearer_auth(KEY)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        text.contains("ruxiq_runs_started_total{agent=\"bot\"} 1"),
        "{text}"
    );
    // not enabled -> 404
    let base = start(Server::new(auth())).await;
    assert_eq!(
        c.get(format!("{base}/metrics"))
            .bearer_auth(KEY)
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
}

#[tokio::test]
async fn oversized_bodies_are_refused() {
    let base = start(
        Server::new(auth())
            .agent("bot", agent(vec![Reply::text("x")]))
            .body_limit(100),
    )
    .await;
    let r = post(
        &http(),
        format!("{base}/v1/agents/bot/run"),
        json!({"input": "x".repeat(1000)}),
    )
    .send()
    .await
    .unwrap();
    assert_eq!(r.status(), 413);
}

async fn ws_connect(
    base: &str,
    path: &str,
    key: Option<&str>,
) -> Result<
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>,
    tokio_tungstenite::tungstenite::Error,
> {
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    let mut req = format!("{}{path}", base.replace("http://", "ws://"))
        .into_client_request()
        .unwrap();
    if let Some(k) = key {
        req.headers_mut()
            .insert("authorization", format!("Bearer {k}").parse().unwrap());
    }
    tokio_tungstenite::connect_async(req).await.map(|(s, _)| s)
}

async fn until_report(
    ws: &mut tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
) -> Vec<Value> {
    let mut out = vec![];
    while let Some(Ok(m)) = ws.next().await {
        if let tokio_tungstenite::tungstenite::Message::Text(t) = m {
            let v: Value = serde_json::from_str(&t).unwrap();
            let done = v["event"] == "report" || v["event"] == "error";
            out.push(v);
            if done {
                break;
            }
        }
    }
    out
}

#[tokio::test]
async fn a_websocket_carries_a_whole_conversation() {
    use tokio_tungstenite::tungstenite::Message;
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::text("first answer"),
        Reply::text("second answer"),
    ]));
    let bot = Arc::new(Agent::builder(llm.clone()).build().unwrap());
    let base = start(Server::new(auth()).agent("bot", bot)).await;
    assert!(
        ws_connect(&base, "/v1/agents/bot/ws", None).await.is_err(),
        "no key, no socket"
    );
    let mut ws = ws_connect(&base, "/v1/agents/bot/ws", Some(KEY))
        .await
        .unwrap();

    ws.send(Message::Text(json!({"input": "hello"}).to_string().into()))
        .await
        .unwrap();
    let first = until_report(&mut ws).await;
    assert_eq!(first.first().unwrap()["event"], "run_started");
    assert_eq!(first.last().unwrap()["output"], "first answer");

    // the next message continues the same conversation
    ws.send(Message::Text(
        json!({"input": "and then?"}).to_string().into(),
    ))
    .await
    .unwrap();
    let second = until_report(&mut ws).await;
    assert_eq!(second.last().unwrap()["output"], "second answer");
    assert!(
        llm.prompts()[1].history.len() >= 3,
        "the model saw the earlier turn"
    );

    ws.send(Message::Text("not json".into())).await.unwrap();
    assert_eq!(
        until_report(&mut ws).await.last().unwrap()["event"],
        "error"
    );
    ws.send(Message::Text(json!({"decisions": []}).to_string().into()))
        .await
        .unwrap();
    assert!(
        until_report(&mut ws).await.last().unwrap()["error"]
            .as_str()
            .unwrap()
            .contains("no run is waiting")
    );
}

#[tokio::test]
async fn approvals_and_cancellation_work_over_a_websocket() {
    use tokio_tungstenite::tungstenite::Message;
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("wipe", json!({})),
        Reply::text("all clean"),
    ]));
    let bot = Arc::new(Agent::builder(llm).tool(risky()).build().unwrap());
    let base = start(Server::new(auth()).agent("bot", bot)).await;
    let mut ws = ws_connect(&base, "/v1/agents/bot/ws", Some(KEY))
        .await
        .unwrap();
    ws.send(Message::Text(json!({"input": "clean"}).to_string().into()))
        .await
        .unwrap();
    let waiting = until_report(&mut ws).await;
    let report = waiting.last().unwrap();
    assert_eq!(report["status"]["status"], "waiting_approval");
    let call_id = report["pending_approvals"][0]["call_id"].as_str().unwrap();
    ws.send(Message::Text(
        json!({"decisions": [{"call_id": call_id, "decision": "approve"}]})
            .to_string()
            .into(),
    ))
    .await
    .unwrap();
    assert_eq!(
        until_report(&mut ws).await.last().unwrap()["output"],
        "all clean"
    );

    // cancel a run in progress
    let flag = Arc::new(AtomicBool::new(false));
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("wait", json!({})),
        Reply::text("never"),
    ]));
    let bot = Arc::new(
        Agent::builder(llm)
            .tool(waits_for_cancel(flag.clone()))
            .build()
            .unwrap(),
    );
    let base = start(Server::new(auth()).agent("bot", bot)).await;
    let mut ws = ws_connect(&base, "/v1/agents/bot/ws", Some(KEY))
        .await
        .unwrap();
    ws.send(Message::Text(json!({"input": "go"}).to_string().into()))
        .await
        .unwrap();
    loop {
        let Some(Ok(Message::Text(t))) = ws.next().await else {
            panic!("socket ended early")
        };
        if t.contains("tool_call_started") {
            break;
        }
    }
    ws.send(Message::Text(json!({"cancel": true}).to_string().into()))
        .await
        .unwrap();
    assert_eq!(
        until_report(&mut ws).await.last().unwrap()["status"]["status"],
        "cancelled"
    );
    assert!(flag.load(Ordering::SeqCst));
}

#[tokio::test]
async fn a_dropped_websocket_cancels_the_run() {
    let flag = Arc::new(AtomicBool::new(false));
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("wait", json!({})),
        Reply::text("never"),
    ]));
    let bot = Arc::new(
        Agent::builder(llm)
            .tool(waits_for_cancel(flag.clone()))
            .build()
            .unwrap(),
    );
    let base = start(Server::new(auth()).agent("bot", bot)).await;
    let mut ws = ws_connect(&base, "/v1/agents/bot/ws", Some(KEY))
        .await
        .unwrap();
    ws.send(tokio_tungstenite::tungstenite::Message::Text(
        json!({"input": "go"}).to_string().into(),
    ))
    .await
    .unwrap();
    loop {
        let Some(Ok(tokio_tungstenite::tungstenite::Message::Text(t))) = ws.next().await else {
            panic!()
        };
        if t.contains("tool_call_started") {
            break;
        }
    }
    drop(ws);
    assert!(
        eventually(&flag).await,
        "the run should stop when the socket closes"
    );
}

#[tokio::test]
async fn open_servers_run_everything_as_one_principal() {
    let base = start(
        Server::new(Arc::new(NoAuth(Principal::anonymous().subject("dev"))))
            .agent("bot", agent(vec![Reply::text("ok")])),
    )
    .await;
    let r = http()
        .post(format!("{base}/v1/agents/bot/run"))
        .json(&json!({"input": "x"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
}

#[tokio::test]
async fn per_agent_permissions_give_403_to_callers_who_lack_them() {
    let auth = Arc::new(
        ApiKeys::new()
            .key(
                "reader",
                Principal::anonymous()
                    .subject("rita")
                    .grant("agents:bot:run"),
            )
            .key(
                "other",
                Principal::anonymous()
                    .subject("omar")
                    .grant("agents:elsewhere:run"),
            )
            .key("root", Principal::superuser().subject("root")),
    );
    let server = Server::new(auth)
        .agent("bot", agent(vec![Reply::text("a"), Reply::text("b")]))
        .require_permission("agents:{agent}:run");
    let base = start(server).await;
    let c = http();
    let run = |key: &'static str| {
        let (c, base) = (c.clone(), base.clone());
        async move {
            c.post(format!("{base}/v1/agents/bot/run"))
                .bearer_auth(key)
                .json(&json!({"input": "x"}))
                .send()
                .await
                .unwrap()
        }
    };
    assert_eq!(run("reader").await.status(), 200);
    let denied = run("other").await;
    assert_eq!(denied.status(), 403);
    assert!(denied.text().await.unwrap().contains("agents:bot:run"));
    assert_eq!(run("root").await.status(), 200, "`*` may use every agent");
    assert_eq!(
        c.post(format!("{base}/v1/agents/bot/run"))
            .json(&json!({"input": "x"}))
            .send()
            .await
            .unwrap()
            .status(),
        401,
        "unknown callers are still 401"
    );
    // the same rule guards streaming and cancelling
    assert_eq!(
        c.post(format!("{base}/v1/agents/bot/stream"))
            .bearer_auth("other")
            .json(&json!({"input": "x"}))
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    assert_eq!(
        c.post(format!("{base}/v1/agents/bot/runs/x/cancel"))
            .bearer_auth("other")
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
}

#[tokio::test]
async fn operators_may_see_runs_only_inside_their_own_tenant() {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("wipe", json!({}))]));
    let bot = Arc::new(
        Agent::builder(llm)
            .tool(risky())
            .run_store(Arc::new(InMemoryRunStore::new()))
            .build()
            .unwrap(),
    );
    let keys = ApiKeys::new()
        .key(
            "k-alice",
            Principal::anonymous().subject("alice").tenant("acme"),
        )
        .key(
            "k-mallory",
            Principal::anonymous().subject("mallory").tenant("evil"),
        )
        .key(
            "k-ops",
            Principal::anonymous()
                .subject("ops")
                .tenant("acme")
                .grant("runs:manage"),
        )
        .key(
            "k-evil-ops",
            Principal::anonymous()
                .subject("eops")
                .tenant("evil")
                .grant("runs:manage"),
        )
        .key("k-root", Principal::superuser().subject("root"));
    let base = start(Server::new(Arc::new(keys)).agent("bot", bot)).await;
    let c = http();
    let report: Value = c
        .post(format!("{base}/v1/agents/bot/run"))
        .bearer_auth("k-alice")
        .json(&json!({"input": "clean up"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let run_id = report["run_id"].as_str().unwrap().to_string();
    for (key, expected) in [
        ("k-alice", 200),
        ("k-ops", 200),
        ("k-root", 200),
        ("k-mallory", 404),
        ("k-evil-ops", 404),
    ] {
        let get = c
            .get(format!("{base}/v1/agents/bot/runs/{run_id}"))
            .bearer_auth(key)
            .send()
            .await
            .unwrap();
        assert_eq!(get.status(), expected, "{key}");
    }
}

#[tokio::test]
async fn a_plain_user_cannot_touch_another_users_run() {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("wipe", json!({}))]));
    let bot = Arc::new(
        Agent::builder(llm)
            .tool(risky())
            .run_store(Arc::new(InMemoryRunStore::new()))
            .build()
            .unwrap(),
    );
    let keys = ApiKeys::new()
        .key(
            "k-alice",
            Principal::superuser().subject("alice").tenant("acme"),
        )
        .key(
            "k-bob",
            Principal::anonymous().subject("bob").tenant("acme"),
        );
    let base = start(Server::new(Arc::new(keys)).agent("bot", bot)).await;
    let c = http();
    let report: Value = c
        .post(format!("{base}/v1/agents/bot/run"))
        .bearer_auth("k-alice")
        .json(&json!({"input": "clean up"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let run_id = report["run_id"].as_str().unwrap();
    let call_id = report["pending_approvals"][0]["call_id"].as_str().unwrap();
    let get = c
        .get(format!("{base}/v1/agents/bot/runs/{run_id}"))
        .bearer_auth("k-bob")
        .send()
        .await
        .unwrap();
    assert_eq!(get.status(), 404);
    let approve = c
        .post(format!("{base}/v1/agents/bot/runs/{run_id}/approvals"))
        .bearer_auth("k-bob")
        .json(&json!({"decisions": [{"call_id": call_id, "decision": "approve"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(approve.status(), 404);
    let cancel = c
        .post(format!("{base}/v1/agents/bot/runs/{run_id}/cancel"))
        .bearer_auth("k-bob")
        .send()
        .await
        .unwrap();
    assert_eq!(cancel.status(), 404);
}

#[tokio::test]
async fn credentials_without_an_identity_are_refused_unless_allowed() {
    let keys = || {
        Arc::new(
            ApiKeys::new()
                .key("anon", Principal::anonymous())
                .key("subj", Principal::anonymous().subject("s"))
                .key("ten", Principal::anonymous().tenant("t")),
        )
    };
    let bot = || {
        agent(vec![
            Reply::text("hi"),
            Reply::text("hi"),
            Reply::text("hi"),
        ])
    };
    let base = start(Server::new(keys()).agent("bot", bot())).await;
    let c = http();
    let status = |key: &'static str, base: String| {
        let c = c.clone();
        async move {
            c.post(format!("{base}/v1/agents/bot/run"))
                .bearer_auth(key)
                .json(&json!({"input": "x"}))
                .send()
                .await
                .unwrap()
                .status()
                .as_u16()
        }
    };
    assert_eq!(
        status("anon", base.clone()).await,
        403,
        "no subject and no tenant"
    );
    assert_eq!(status("subj", base.clone()).await, 200);
    assert_eq!(status("ten", base.clone()).await, 200);
    let open = start(
        Server::new(keys())
            .agent("bot", bot())
            .allow_anonymous(true),
    )
    .await;
    assert_eq!(status("anon", open).await, 200, "allowed explicitly");
}

#[tokio::test]
async fn a_cancel_sent_to_another_instance_reaches_the_run_through_the_shared_store() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let store: Arc<dyn ruxiq_agent::RunStore> = Arc::new(InMemoryRunStore::new());
    let finished_by_itself = Arc::new(AtomicBool::new(false));
    let f = finished_by_itself.clone();
    let slow = Arc::new(FnTool::new("slow", "sleeps", move |_: NoArgs| {
        let f = f.clone();
        async move {
            tokio::time::sleep(Duration::from_secs(30)).await;
            f.store(true, Ordering::SeqCst);
            Ok::<_, ToolError>("done")
        }
    }));
    let mk = || {
        Arc::new(
            Agent::builder(Arc::new(ScriptedLlm::new(vec![
                Reply::call("slow", json!({})),
                Reply::text("never"),
            ])))
            .tool(slow.clone())
            .run_store(store.clone())
            .build()
            .unwrap(),
        )
    };
    // two "instances" sharing one run store
    let a = start(Server::new(auth()).agent("bot", mk())).await;
    let b = start(Server::new(auth()).agent("bot", mk())).await;
    let c = http();
    let stream = tokio::spawn({
        let c = c.clone();
        async move {
            post(
                &c,
                format!("{a}/v1/agents/bot/stream"),
                json!({"input": "go"}),
            )
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap()
        }
    });
    // find the run id through the shared store
    let run_id = loop {
        if let Some(id) = store.list().await.unwrap().into_iter().next() {
            break id;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    tokio::time::sleep(Duration::from_millis(100)).await;
    let r: Value = post(
        &c,
        format!("{b}/v1/agents/bot/runs/{run_id}/cancel"),
        json!({}),
    )
    .send()
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    assert_eq!(
        r,
        json!({"cancelled": true, "requested": true}),
        "instance B asked through the store"
    );
    let body = tokio::time::timeout(Duration::from_secs(5), stream)
        .await
        .expect("the run stopped within a few seconds")
        .unwrap();
    assert!(body.contains("cancelled"), "{body}");
    assert!(!finished_by_itself.load(Ordering::SeqCst));
    // a run that is not running anywhere is still 404
    let again = post(
        &c,
        format!("{b}/v1/agents/bot/runs/{run_id}/cancel"),
        json!({}),
    )
    .send()
    .await
    .unwrap();
    assert_eq!(again.status(), 404);
}
