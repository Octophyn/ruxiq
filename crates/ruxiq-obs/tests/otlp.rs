#![cfg(feature = "otlp")]

use std::sync::{Arc, Mutex};

use ruxiq_agent::{Agent, RunOptions};
use ruxiq_obs::{OtlpExporter, TraceContext};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, ToolError};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// A fake collector that records the JSON bodies posted to it.
async fn collector() -> (String, Arc<Mutex<Vec<(String, Value)>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let got = Arc::new(Mutex::new(vec![]));
    let log = got.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = listener.accept().await else {
                return;
            };
            let log = log.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 1 << 20];
                let mut n = 0;
                loop {
                    let k = s.read(&mut buf[n..]).await.unwrap_or(0);
                    if k == 0 {
                        return;
                    }
                    n += k;
                    let t = String::from_utf8_lossy(&buf[..n]).to_string();
                    if let Some(i) = t.find("\r\n\r\n") {
                        let len: usize = t[..i]
                            .lines()
                            .find_map(|l| {
                                l.to_lowercase()
                                    .strip_prefix("content-length:")
                                    .map(|v| v.trim().parse().unwrap())
                            })
                            .unwrap_or(0);
                        if t.len() >= i + 4 + len {
                            let path = t.split_whitespace().nth(1).unwrap().to_string();
                            log.lock().unwrap().push((
                                path,
                                serde_json::from_str(&t[i + 4..i + 4 + len]).unwrap(),
                            ));
                            break;
                        }
                    }
                }
                let _ = s
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                    )
                    .await;
            });
        }
    });
    (url, got)
}

fn spans(got: &Arc<Mutex<Vec<(String, Value)>>>) -> Vec<Value> {
    got.lock()
        .unwrap()
        .iter()
        .flat_map(|(_, b)| {
            b["resourceSpans"][0]["scopeSpans"][0]["spans"]
                .as_array()
                .unwrap()
                .clone()
        })
        .collect()
}

fn name(s: &Value) -> &str {
    s["name"].as_str().unwrap()
}

type Echo = Arc<FnTool<NoArgs, &'static str>>;

fn tools() -> (Echo, Echo) {
    (
        Arc::new(FnTool::new("lookup", "Looks up", |_: NoArgs| async move {
            Ok::<_, ToolError>("found")
        })),
        Arc::new(FnTool::new("explode", "Fails", |_: NoArgs| async move {
            Err::<&str, _>(ToolError::failed("kaboom"))
        })),
    )
}

#[tokio::test]
async fn a_run_becomes_a_trace_of_steps_model_calls_and_tool_calls() {
    let (url, got) = collector().await;
    let exporter = Arc::new(OtlpExporter::new(&url, "ruxiq-tests"));
    let (lookup, explode) = tools();
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::calls(vec![("lookup", json!({})), ("explode", json!({}))]).with_usage(100, 20),
        Reply::text("done").with_usage(50, 5),
    ]));
    let agent = Agent::builder(llm)
        .name("traced")
        .tool(lookup)
        .tool(explode)
        .observer(exporter.clone())
        .build()
        .unwrap();
    agent.run("go").await.unwrap();
    exporter.flush().await;

    assert_eq!(got.lock().unwrap()[0].0, "/v1/traces");
    let body = got.lock().unwrap()[0].1.clone();
    assert_eq!(
        body["resourceSpans"][0]["resource"]["attributes"][0]["value"]["stringValue"],
        "ruxiq-tests"
    );
    let all = spans(&got);
    let names: Vec<_> = all.iter().map(name).collect();
    assert_eq!(names.iter().filter(|n| **n == "agent.step").count(), 2);
    assert_eq!(names.iter().filter(|n| **n == "model.call").count(), 2);
    for n in ["agent.run", "tool.lookup", "tool.explode"] {
        assert!(names.contains(&n), "{n} missing from {names:?}");
    }
    let by = |n: &str| all.iter().find(|s| name(s) == n).unwrap().clone();
    let (root, step, tool_ok, tool_err) = (
        by("agent.run"),
        by("agent.step"),
        by("tool.lookup"),
        by("tool.explode"),
    );
    assert!(root.get("parentSpanId").is_none());
    assert_eq!(step["parentSpanId"], root["spanId"]);
    assert_eq!(tool_ok["parentSpanId"], step["spanId"]);
    assert!(
        all.iter().all(|s| s["traceId"] == root["traceId"]),
        "one trace"
    );
    assert_eq!(root["traceId"].as_str().unwrap().len(), 32);
    assert_eq!(tool_ok["status"]["code"], 1);
    assert_eq!(
        tool_err["status"]["code"], 2,
        "a failed tool call is an error span"
    );
    assert!(
        tool_err["status"]["message"]
            .as_str()
            .unwrap()
            .contains("kaboom")
    );
    // times are nanosecond strings and ordered
    let (start, end): (u128, u128) = (
        root["startTimeUnixNano"].as_str().unwrap().parse().unwrap(),
        root["endTimeUnixNano"].as_str().unwrap().parse().unwrap(),
    );
    assert!(start > 1_600_000_000_000_000_000 && end >= start);
    let attrs = |s: &Value, k: &str| {
        s["attributes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|a| a["key"] == k)
            .map(|a| a["value"].clone())
    };
    assert_eq!(
        attrs(&root, "gen_ai.usage.total_tokens"),
        Some(json!({"intValue": "175"}))
    );
    assert_eq!(
        attrs(&root, "agent.name"),
        Some(json!({"stringValue": "traced"}))
    );
}

#[tokio::test]
async fn a_run_started_under_a_traceparent_joins_that_trace() {
    let (url, got) = collector().await;
    let exporter = Arc::new(OtlpExporter::new(&url, "svc"));
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("hi")]));
    let agent = Agent::builder(llm)
        .observer(exporter.clone())
        .build()
        .unwrap();
    let parent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
    agent
        .run_with("hello", RunOptions::new().metadata("traceparent", parent))
        .await
        .unwrap();
    exporter.flush().await;
    let root = spans(&got)
        .into_iter()
        .find(|s| name(s) == "agent.run")
        .unwrap();
    assert_eq!(root["traceId"], "0af7651916cd43dd8448eb211c80319c");
    assert_eq!(root["parentSpanId"], "b7ad6b7169203331");
}

#[tokio::test]
async fn concurrent_runs_of_one_agent_get_separate_traces() {
    let (url, got) = collector().await;
    let exporter = Arc::new(OtlpExporter::new(&url, "svc"));
    let (lookup, _) = tools();
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::text("a"),
        Reply::text("b"),
        Reply::text("c"),
    ]));
    let agent = Arc::new(
        Agent::builder(llm)
            .name("same")
            .tool(lookup)
            .observer(exporter.clone())
            .build()
            .unwrap(),
    );
    let runs: Vec<_> = (0..3)
        .map(|i| {
            let a = agent.clone();
            tokio::spawn(async move { a.run(format!("task {i}")).await.unwrap() })
        })
        .collect();
    for r in runs {
        r.await.unwrap();
    }
    exporter.flush().await;
    let all = spans(&got);
    let roots: Vec<_> = all.iter().filter(|s| name(s) == "agent.run").collect();
    assert_eq!(roots.len(), 3);
    let traces: std::collections::HashSet<_> = roots
        .iter()
        .map(|r| r["traceId"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(traces.len(), 3);
    for t in &traces {
        let in_trace: Vec<_> = all
            .iter()
            .filter(|s| s["traceId"] == t.as_str())
            .map(name)
            .collect();
        assert_eq!(
            in_trace.iter().filter(|n| **n == "agent.step").count(),
            1,
            "{in_trace:?}"
        );
    }
}

#[tokio::test]
async fn an_unreachable_collector_never_breaks_the_run() {
    let exporter = Arc::new(OtlpExporter::new("http://127.0.0.1:1", "svc"));
    let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("fine")])))
        .observer(exporter.clone())
        .build()
        .unwrap();
    assert!(agent.run("x").await.unwrap().is_completed());
    exporter.flush().await;
}

#[test]
fn traceparent_headers_parse_and_format() {
    let c = TraceContext::parse("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01").unwrap();
    assert_eq!(
        (c.trace_id.as_str(), c.parent_span_id.as_str(), c.sampled),
        ("0af7651916cd43dd8448eb211c80319c", "b7ad6b7169203331", true)
    );
    assert!(
        !TraceContext::parse("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-00")
            .unwrap()
            .sampled
    );
    for bad in [
        "",
        "garbage",
        "01-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
        "00-00000000000000000000000000000000-b7ad6b7169203331-01",
        "00-short-b7ad6b7169203331-01",
    ] {
        assert!(TraceContext::parse(bad).is_none(), "{bad}");
    }
    assert_eq!(
        TraceContext::header("a".repeat(32).as_str(), "b".repeat(16).as_str()),
        format!("00-{}-{}-01", "a".repeat(32), "b".repeat(16))
    );
}
