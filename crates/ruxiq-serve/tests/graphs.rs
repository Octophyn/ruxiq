//! The threads API over HTTP.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures_util::StreamExt;
use ruxiq_graph::{
    END, Graph, InMemoryCheckpoints, JsonState, JsonUpdate, NodeCtx, Reducer, START, StateGraph,
};
use ruxiq_serve::{ApiKeys, Server};
use ruxiq_tools::Principal;
use serde_json::{Value, json};

const ALICE: &str = "k-alice";
const BOB: &str = "k-bob";

fn auth() -> Arc<ApiKeys> {
    let p = |s: &str| Principal::anonymous().tenant("acme").subject(s);
    Arc::new(
        ApiKeys::new()
            .key(ALICE, p("alice").grant("graphs:desk:run"))
            .key(BOB, p("bob").grant("graphs:desk:run"))
            .key("k-eve", p("eve")),
    )
}

/// Greets, asks for approval, and reports who it ran for. `slow` as the topic makes it take its time.
fn desk(finished: Arc<AtomicUsize>) -> Graph<JsonState> {
    let start = JsonState::new()
        .field("log", Reducer::Append)
        .value("approved", false);
    let log = |t: String| JsonUpdate::default().set("log", json!([t]));
    StateGraph::starting_with("desk", start)
        .node("greet", move |s: JsonState, ctx: NodeCtx| {
            let finished = finished.clone();
            async move {
                if s.get("topic") == "slow" {
                    tokio::time::sleep(Duration::from_millis(400)).await;
                }
                finished.fetch_add(1, Ordering::SeqCst);
                let who = ctx.principal().and_then(|p| p.subject.clone());
                Ok(log(format!("hi {}", who.unwrap_or_default())))
            }
        })
        .node("ask", move |_, ctx: NodeCtx| async move {
            let ok: bool = ctx.interrupt("go on?")?;
            Ok(log(format!("ok: {ok}")).set("approved", ok))
        })
        .edge(START, "greet")
        .route_to("greet", ["ask", END], |s: &JsonState| {
            if s.get("topic") == "ask" { "ask" } else { END }
        })
        .client_fields(["topic", "log"])
        .checkpoints(Arc::new(InMemoryCheckpoints::new()))
        .compile()
        .unwrap()
}

async fn start(server: Server) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1/graphs", listener.local_addr().unwrap());
    tokio::spawn(server.serve(listener));
    base
}

fn server() -> (Server, Arc<AtomicUsize>) {
    let finished = Arc::new(AtomicUsize::new(0));
    let s = Server::new(auth())
        .graph(desk(finished.clone()))
        .require_graph_permission("graphs:{graph}:run");
    (s, finished)
}

async fn call(method: &str, url: String, key: &str, body: Option<Value>) -> (u16, Value) {
    let mut r = reqwest::Client::new()
        .request(method.parse().unwrap(), url)
        .bearer_auth(key);
    if let Some(b) = body {
        r = r.json(&b);
    }
    let r = r.send().await.unwrap();
    let status = r.status().as_u16();
    let text = r.text().await.unwrap();
    (status, serde_json::from_str(&text).unwrap_or(json!(text)))
}

async fn post(url: String, body: Value) -> (u16, Value) {
    call("POST", url, ALICE, Some(body)).await
}

async fn get(url: String) -> (u16, Value) {
    call("GET", url, ALICE, None).await
}

#[tokio::test]
async fn a_thread_runs_stops_for_an_answer_and_keeps_its_history() {
    let base = start(server().0).await;
    assert_eq!(get(base.clone()).await.1, json!({"graphs": ["desk"]}));
    let (_, about) = get(format!("{base}/desk")).await;
    assert_eq!(about["nodes"], json!(["ask", "greet"]));
    assert!(about["mermaid"].as_str().unwrap().contains("flowchart"));

    let (status, t) = call("POST", format!("{base}/desk/threads"), ALICE, None).await;
    assert_eq!(status, 201);
    let id = t["thread_id"].as_str().unwrap().to_string();
    let t = format!("{base}/desk/threads/{id}");
    let (status, run) = post(format!("{t}/runs"), json!({"input": {"topic": "ask"}})).await;
    assert_eq!((status, &run["status"]), (200, &json!("interrupted")));
    assert_eq!(run["interrupts"][0]["payload"], "go on?");
    let asked_at = run["checkpoint_id"].as_str().unwrap().to_string();

    let (_, s) = get(format!("{t}/state")).await;
    assert_eq!(
        (&s["next"], &s["interrupts"]),
        (&json!(["ask"]), &run["interrupts"])
    );
    let answers = json!({run["interrupts"][0]["id"].as_str().unwrap(): true});
    let (_, run) = post(format!("{t}/runs"), json!({"answers": answers})).await;
    assert_eq!(run["state"]["log"], json!(["hi alice", "ok: true"]));
    let (status, e) = post(format!("{t}/runs"), json!({"resume": null})).await;
    assert_eq!(status, 400, "{e}");

    // the past can be seen, branched from and copied
    let (_, h) = get(format!("{t}/history?limit=2")).await;
    assert_eq!(h["history"].as_array().unwrap().len(), 2);
    let before = &h["history"][1]["seq"];
    let (_, older) = get(format!("{t}/history?before={before}")).await;
    assert_eq!(older["history"].as_array().unwrap().len(), 2);
    let (_, run) = post(
        format!("{t}/runs"),
        json!({"resume": false, "checkpoint_id": asked_at}),
    )
    .await;
    assert_eq!(run["state"]["log"], json!(["hi alice", "ok: false"]));
    let (_, f) = post(
        format!("{base}/desk/threads"),
        json!({"fork": id, "checkpoint_id": asked_at}),
    )
    .await;
    let fork = f["thread_id"].as_str().unwrap();
    let (_, s) = get(format!("{base}/desk/threads/{fork}/state")).await;
    assert_eq!(s["next"], json!(["ask"]));

    let (_, l) = get(format!("{base}/desk/threads")).await;
    assert_eq!(l["threads"].as_array().unwrap().len(), 2);
    assert_eq!(
        call("DELETE", t.clone(), ALICE, None).await.1,
        json!({"deleted": true})
    );
    assert_eq!(get(format!("{t}/state")).await.0, 404);
}

#[tokio::test]
async fn callers_reach_only_their_own_threads_and_permitted_graphs() {
    let base = start(server().0).await;
    let t = format!("{base}/desk/threads/t");
    post(format!("{t}/runs"), json!({"input": {"topic": "ask"}})).await;
    assert_eq!(call("GET", format!("{t}/state"), BOB, None).await.0, 404);
    assert_eq!(
        call("GET", format!("{t}/history"), BOB, None).await.1,
        json!({"history": []})
    );
    assert_eq!(
        call("DELETE", t.clone(), BOB, None).await.1,
        json!({"deleted": false})
    );
    assert_eq!(
        call("GET", format!("{base}/desk/threads"), BOB, None)
            .await
            .1,
        json!({"threads": []})
    );
    let (status, _) = call(
        "POST",
        format!("{t}/runs"),
        BOB,
        Some(json!({"resume": true})),
    )
    .await;
    assert_eq!(status, 400, "bob has no open interrupt");
    let (status, e) = call(
        "POST",
        format!("{base}/desk/threads"),
        BOB,
        Some(json!({"fork": "t"})),
    )
    .await;
    assert_eq!(status, 404, "{e}");
    for path in ["desk", "desk/threads", "desk/threads/t/state"] {
        assert_eq!(
            call("GET", format!("{base}/{path}"), "k-eve", None).await.0,
            403,
            "{path}"
        );
    }
    assert_eq!(
        call("GET", format!("{base}/desk"), "wrong", None).await.0,
        401
    );
    assert_eq!(
        get(format!("{base}/desk/threads/t/state")).await.0,
        200,
        "alice's thread is untouched"
    );
}

#[tokio::test]
async fn agent_permissions_cover_graphs_unless_they_have_their_own() {
    let s = Server::new(auth())
        .graph(desk(Arc::default()))
        .require_permission("agents:{agent}:run");
    let base = start(s).await;
    assert_eq!(
        get(format!("{base}/desk")).await.0,
        403,
        "not open by omission"
    );
}

#[tokio::test]
async fn clients_cannot_set_what_they_must_not() {
    let base = start(server().0).await;
    let runs = format!("{base}/desk/threads/t/runs");
    for bad in [
        json!({"approved": true}),
        json!({"log": {"$overwrite": []}}),
    ] {
        let (status, e) = post(runs.clone(), json!({"input": bad})).await;
        assert_eq!(status, 400);
        assert!(e["error"].as_str().unwrap().contains("from outside"), "{e}");
    }
    let (status, _) = post(runs.clone(), json!({"input": {}, "resume": 1})).await;
    assert_eq!(status, 400);
    let (status, _) = post(runs, json!({"inptu": {}})).await;
    assert_eq!(status, 422, "a typo is not taken for `continue`");
    let edit = json!({"update": {"approved": true}});
    let state = format!("{base}/desk/threads/t/state");
    assert_eq!(post(state.clone(), edit.clone()).await.0, 403);

    let base = start(server().0.graph_state_edits(true)).await;
    let state = format!("{base}/desk/threads/t/state");
    let (status, s) = post(state, edit).await;
    assert_eq!((status, &s["state"]["approved"]), (200, &json!(true)));
}

#[tokio::test]
async fn runs_are_streamed_as_sse_and_ndjson() {
    let base = start(server().0).await;
    let url = format!("{base}/desk/threads/t/stream");
    let body = json!({"input": {"topic": "ask"}, "modes": ["updates", "values"]});
    let r = reqwest::Client::new()
        .post(&url)
        .bearer_auth(ALICE)
        .json(&body)
        .send()
        .await
        .unwrap();
    assert!(
        r.headers()["content-type"]
            .to_str()
            .unwrap()
            .contains("event-stream")
    );
    let text = r.text().await.unwrap();
    let names: Vec<_> = text
        .lines()
        .filter_map(|l| l.strip_prefix("event: "))
        .collect();
    assert_eq!(
        names,
        ["values", "update", "values", "interrupted", "report"]
    );

    let r = reqwest::Client::new()
        .post(&url)
        .bearer_auth(ALICE)
        .header("accept", "application/x-ndjson")
        .json(&json!({"resume": true}))
        .send()
        .await
        .unwrap();
    let lines: Vec<Value> = r
        .text()
        .await
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines[0]["event"], "update");
    let last = lines.last().unwrap();
    assert_eq!(
        (&last["event"], &last["status"]),
        (&json!("report"), &json!("completed"))
    );
}

#[tokio::test]
async fn a_client_that_leaves_stops_its_run_unless_told_otherwise() {
    for (cancel, expected) in [(true, 0), (false, 1)] {
        let (s, finished) = server();
        let base = start(s.cancel_on_disconnect(cancel)).await;
        let r = reqwest::Client::new()
            .post(format!("{base}/desk/threads/t/stream"))
            .bearer_auth(ALICE)
            .json(&json!({"input": {"topic": "slow"}, "modes": ["values"]}))
            .send()
            .await
            .unwrap();
        let mut body = r.bytes_stream();
        body.next().await.unwrap().unwrap(); // it has started
        drop(body);
        tokio::time::sleep(Duration::from_millis(900)).await;
        assert_eq!(
            finished.load(Ordering::SeqCst),
            expected,
            "cancel: {cancel}"
        );
    }
}

#[tokio::test]
async fn a_busy_thread_follows_the_double_text_policy() {
    let (s, finished) = server();
    let base = start(s).await;
    let runs = format!("{base}/desk/threads/t/runs");
    let slow = |url: String| tokio::spawn(post(url, json!({"input": {"topic": "slow"}})));
    let first = slow(runs.clone());
    tokio::time::sleep(Duration::from_millis(100)).await;
    let (status, _) = post(runs.clone(), json!({"input": {"topic": "x"}})).await;
    assert_eq!(status, 409);
    let (status, run) = post(
        runs.clone(),
        json!({"input": {"topic": "x"}, "double_text": "interrupt"}),
    )
    .await;
    assert_eq!((status, &run["status"]), (200, &json!("completed")));
    assert_eq!(first.await.unwrap().1["status"], "cancelled");
    assert_eq!(finished.load(Ordering::SeqCst), 1);

    let cancel = format!("{base}/desk/threads/t/cancel");
    assert_eq!(post(cancel.clone(), json!({})).await.0, 404);
    let third = slow(runs);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(call("POST", cancel.clone(), BOB, None).await.0, 404);
    assert_eq!(post(cancel, json!({})).await.1, json!({"cancelled": true}));
    assert_eq!(third.await.unwrap().1["status"], "cancelled");
}
