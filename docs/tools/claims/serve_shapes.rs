//! Claims made by modules/serve.md about endpoints, shapes and status codes.
use std::sync::Arc;

use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::{Agent, InMemoryRunStore};
use ruxiq_obs::Metrics;
use ruxiq_serve::{ApiKeys, Server};
use ruxiq_tools::{FnTool, NoArgs, Principal, Risk, ToolError};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};

async fn start(server: Server) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(server.serve(listener));
    base
}

fn keys() -> Arc<ApiKeys> {
    Arc::new(ApiKeys::new().key("sk", Principal::anonymous().subject("alice").tenant("acme").grant("agents:bot:run")).key("nope", Principal::anonymous().subject("eve")))
}

fn bot(replies: Vec<Reply>) -> (Arc<Agent>, Arc<Metrics>) {
    let m = Arc::new(Metrics::new());
    let a = Agent::builder(Arc::new(ScriptedLlm::new(replies)))
        .tool(Arc::new(FnTool::new("wipe", "w", |_: NoArgs| async move { Ok::<_, ToolError>("wiped") }).risk(Risk::Dangerous)))
        .run_store(Arc::new(InMemoryRunStore::new()))
        .observer(m.clone())
        .stream(true)
        .build()
        .unwrap();
    (Arc::new(a), m)
}

#[tokio::test]
async fn run_report_shape_and_status_codes() {
    let (a, m) = bot(vec![Reply::text("Hello!").with_usage(10, 5)]);
    let base = start(Server::new(keys()).agent("bot", a).metrics(m).require_permission("agents:{agent}:run")).await;
    let c = reqwest::Client::new();
    let r = c.post(format!("{base}/v1/agents/bot/run")).bearer_auth("sk").json(&json!({"input": "hi", "metadata": {"request_id": "r1"}})).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let report: Value = r.json().await.unwrap();
    println!("REPORT {report}");
    assert!(report["run_id"].as_str().unwrap().starts_with("run_"));
    assert_eq!(report["output"], "Hello!");
    assert_eq!(report["steps"], 1);
    assert_eq!(report["usage"]["prompt_tokens"], 10);
    assert_eq!(report["usage"]["completion_tokens"], 5);
    assert_eq!(report["usage"]["total_tokens"], 15);
    assert!(report["pending_approvals"].as_array().unwrap().is_empty());
    // the documented shape of `status`
    assert_eq!(report["status"], json!({"status": "completed"}));

    assert_eq!(c.get(format!("{base}/healthz")).send().await.unwrap().status(), 200);
    assert_eq!(c.get(format!("{base}/v1/agents")).send().await.unwrap().status(), 401);
    let list: Value = c.get(format!("{base}/v1/agents")).bearer_auth("sk").send().await.unwrap().json().await.unwrap();
    assert_eq!(list, json!({"agents": ["bot"]}));
    assert_eq!(c.post(format!("{base}/v1/agents/bot/run")).bearer_auth("nope").json(&json!({"input": "x"})).send().await.unwrap().status(), 403);
    assert_eq!(c.post(format!("{base}/v1/agents/ghost/run")).bearer_auth("sk").json(&json!({"input": "x"})).send().await.unwrap().status(), 403, "permission is checked before the agent is looked up");
    assert_eq!(c.post(format!("{base}/v1/agents/bot/run")).bearer_auth("sk").body("not json").header("content-type", "application/json").send().await.unwrap().status(), 400);
    assert_eq!(c.post(format!("{base}/v1/agents/bot/run")).bearer_auth("sk").body("x".repeat(2 << 20)).header("content-type", "application/json").send().await.unwrap().status(), 413, "default body limit is 1 MiB");
    let metrics = c.get(format!("{base}/metrics")).bearer_auth("sk").send().await.unwrap();
    assert_eq!(metrics.status(), 200);
    assert!(metrics.text().await.unwrap().contains("ruxiq_runs_started_total"));
}

#[tokio::test]
async fn metrics_are_404_when_not_enabled_and_runs_501_without_a_store() {
    let a = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("x")]))).build().unwrap());
    let base = start(Server::new(keys()).agent("bot", a)).await;
    let c = reqwest::Client::new();
    assert_eq!(c.get(format!("{base}/metrics")).bearer_auth("sk").send().await.unwrap().status(), 404);
    assert_eq!(c.get(format!("{base}/v1/agents/bot/runs/run_x")).bearer_auth("sk").send().await.unwrap().status(), 501);
}

#[tokio::test]
async fn sse_and_ndjson_frames_match_the_docs() {
    let (a, _) = bot(vec![Reply::text("one two three"), Reply::text("again")]);
    let base = start(Server::new(keys()).agent("bot", a)).await;
    let c = reqwest::Client::new();
    let body = c.post(format!("{base}/v1/agents/bot/stream")).bearer_auth("sk").json(&json!({"input": "hi"})).send().await.unwrap().text().await.unwrap().replace("\r\n", "\n");
    println!("SSE\n{body}");
    let names: Vec<&str> = body.lines().filter_map(|l| l.strip_prefix("event:")).map(str::trim).collect();
    assert_eq!(names.first(), Some(&"run_started"));
    assert!(names.contains(&"text_delta") && names.contains(&"run_finished"));
    assert_eq!(names.last(), Some(&"report"), "the last frame is the report");
    let delta = body.lines().find(|l| l.contains("\"event\":\"text_delta\"")).unwrap();
    let v: Value = serde_json::from_str(delta.trim_start_matches("data:").trim()).unwrap();
    assert!(v["delta"].is_string() && v["step"].is_number());

    let nd = c.post(format!("{base}/v1/agents/bot/stream")).bearer_auth("sk").header("accept", "application/x-ndjson").json(&json!({"input": "hi"})).send().await.unwrap();
    assert_eq!(nd.headers()["content-type"], "application/x-ndjson");
    let text = nd.text().await.unwrap();
    let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    assert_eq!(last["event"], "report", "the report is tagged `event: report`");
    assert!(text.lines().all(|l| serde_json::from_str::<Value>(l).is_ok()));
}

#[tokio::test]
async fn approvals_and_websocket_match_the_docs() {
    let (a, _) = bot(vec![Reply::call("wipe", json!({})), Reply::text("done"), Reply::text("second turn")]);
    let base = start(Server::new(keys()).agent("bot", a)).await;
    let c = reqwest::Client::new();
    let report: Value = c.post(format!("{base}/v1/agents/bot/run")).bearer_auth("sk").json(&json!({"input": "x"})).send().await.unwrap().json().await.unwrap();
    assert_eq!(report["status"], json!({"status": "waiting_approval"}));
    let p = &report["pending_approvals"][0];
    for k in ["call_id", "tool", "arguments", "reason", "risk"] {
        assert!(p.get(k).is_some(), "pending approval lacks `{k}`: {p}");
    }
    let run_id = report["run_id"].as_str().unwrap();
    let st: Value = c.get(format!("{base}/v1/agents/bot/runs/{run_id}")).bearer_auth("sk").send().await.unwrap().json().await.unwrap();
    for k in ["run_id", "status", "output", "usage", "timeline", "pending_approvals"] {
        assert!(st.get(k).is_some(), "run lookup lacks `{k}`");
    }
    // a decision that was never asked is 409
    let bad = c.post(format!("{base}/v1/agents/bot/runs/{run_id}/approvals")).bearer_auth("sk").json(&json!({"decisions": [{"call_id": "call_99", "decision": "approve"}]})).send().await.unwrap();
    assert_eq!(bad.status(), 409);
    let done: Value = c.post(format!("{base}/v1/agents/bot/runs/{run_id}/approvals")).bearer_auth("sk").json(&json!({"decisions": [{"call_id": p["call_id"], "decision": "approve"}]})).send().await.unwrap().json().await.unwrap();
    assert_eq!(done["status"], json!({"status": "completed"}));
    // approving a run that is no longer waiting is 409 too
    let again = c.post(format!("{base}/v1/agents/bot/runs/{run_id}/approvals")).bearer_auth("sk").json(&json!({"decisions": [{"call_id": p["call_id"], "decision": "approve"}]})).send().await.unwrap();
    assert_eq!(again.status(), 409);
    // cancel of something not running here is 404
    assert_eq!(c.post(format!("{base}/v1/agents/bot/runs/{run_id}/cancel")).bearer_auth("sk").send().await.unwrap().status(), 404);

    // websocket: input starts a run; every run ends with a frame tagged `event: report`
    use tokio_tungstenite::tungstenite::{Message, client::IntoClientRequest};
    let mut req = format!("{}/v1/agents/bot/ws", base.replace("http://", "ws://")).into_client_request().unwrap();
    req.headers_mut().insert("authorization", "Bearer sk".parse().unwrap());
    let (mut ws, _) = tokio_tungstenite::connect_async(req).await.unwrap();
    ws.send(Message::Text(json!({"input": "again"}).to_string().into())).await.unwrap();
    let mut frames = vec![];
    while let Some(Ok(Message::Text(t))) = ws.next().await {
        let v: Value = serde_json::from_str(&t).unwrap();
        let done = v["event"] == "report";
        frames.push(v);
        if done { break; }
    }
    assert_eq!(frames.first().unwrap()["event"], "run_started");
    let report = frames.last().unwrap();
    assert_eq!(report["event"], "report");
    assert!(report.get("run_id").is_some() && report.get("steps").is_some());
    ws.send(Message::Text(json!({"input": "x", "decisions": []}).to_string().into())).await.unwrap();
    let err = loop {
        if let Some(Ok(Message::Text(t))) = ws.next().await { break serde_json::from_str::<Value>(&t).unwrap(); }
    };
    assert_eq!(err["event"], "error", "input and decisions together is an error frame");
}
