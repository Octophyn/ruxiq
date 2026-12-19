//! Claims made by modules/obs.md: metrics, Prometheus series, JSONL log, OTLP spans.
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::{Json, Router, routing::post};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::{Agent, RunOptions};
use ruxiq_obs::{JsonlLog, Metrics, OtlpExporter, Pricing};
use ruxiq_tools::{FnTool, NoArgs, ToolError};
use serde_json::{Value, json};

fn agent_with(observer: Arc<dyn ruxiq_agent::Observer>) -> Agent {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("lookup", json!({})).with_usage(1_000_000, 0), Reply::text("done").with_usage(0, 1_000_000)]));
    Agent::builder(llm)
        .name("support")
        .tool(Arc::new(FnTool::new("lookup", "d", |_: NoArgs| async move { Ok::<_, ToolError>("v") }).cost(0.5)))
        .observer(observer)
        .build()
        .unwrap()
}

#[tokio::test]
async fn pricing_is_per_million_tokens_and_tool_costs_add() {
    let m = Arc::new(Metrics::new().pricing(Pricing::new(2.0, 10.0)));
    agent_with(m.clone()).run("go").await.unwrap();
    let s = m.agent("support").unwrap();
    assert_eq!((s.prompt_tokens, s.completion_tokens, s.total_tokens()), (1_000_000, 1_000_000, 2_000_000));
    assert!((s.token_cost - 12.0).abs() < 1e-9, "2.0 per M prompt + 10.0 per M completion = 12, got {}", s.token_cost);
    assert!((s.total_cost() - 12.5).abs() < 1e-9, "token cost + declared tool cost: {}", s.total_cost());
    assert_eq!((s.runs_started, s.steps, s.model_calls), (1, 2, 2));
    assert_eq!(s.runs_finished.get("completed"), Some(&1));
    let t = &s.tools["lookup"];
    assert_eq!((t.calls, t.ok, t.errors, t.denied), (1, 1, 0, 0));
    // per-agent pricing overrides the default
    let m2 = Arc::new(Metrics::new().pricing(Pricing::new(2.0, 10.0)).agent_pricing("support", Pricing::new(1.0, 1.0)));
    agent_with(m2.clone()).run("go").await.unwrap();
    assert!((m2.agent("support").unwrap().token_cost - 2.0).abs() < 1e-9);
}

#[tokio::test]
async fn prometheus_text_has_the_documented_series() {
    let m = Arc::new(Metrics::new().pricing(Pricing::new(1.0, 1.0)));
    agent_with(m.clone()).run("go").await.unwrap();
    let text = m.render_prometheus();
    for series in [
        "ruxiq_runs_started_total{agent=\"support\"}",
        "ruxiq_runs_finished_total{agent=\"support\",status=\"completed\"}",
        "ruxiq_steps_total{agent=\"support\"}",
        "ruxiq_model_calls_total{agent=\"support\"}",
        "ruxiq_tokens_total{agent=\"support\",kind=\"prompt\"}",
        "ruxiq_tokens_total{agent=\"support\",kind=\"completion\"}",
        "ruxiq_cost_total{agent=\"support\"}",
        "ruxiq_tool_calls_total{agent=\"support\",tool=\"lookup\"}",
    ] {
        assert!(text.contains(series), "missing `{series}` in:\n{text}");
    }
    for name in ["ruxiq_tool_errors_total", "ruxiq_tool_denied_total", "ruxiq_recoveries_total", "ruxiq_approvals_requested_total"] {
        assert!(text.contains(&format!("# TYPE {name} counter")), "{name} is documented");
    }
    assert!(text.contains("histogram") || text.contains("_bucket"), "latency histograms are exported:\n{text}");
}

#[tokio::test]
async fn jsonl_log_lines_have_the_documented_fields() {
    let path = std::env::temp_dir().join(format!("events-{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let log = Arc::new(JsonlLog::open(&path).unwrap());
    agent_with(log.clone()).run("go").await.unwrap();
    log.flush();
    let lines: Vec<Value> = std::fs::read_to_string(&path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert!(!lines.is_empty());
    for l in &lines {
        for k in ["at_ms", "agent", "run_id", "event"] {
            assert!(l.get(k).is_some(), "line lacks `{k}`: {l}");
        }
        assert_eq!(l["agent"], "support");
        assert!(l["run_id"].as_str().unwrap().starts_with("run_"));
    }
    assert!(!lines.iter().any(|l| l["event"]["event"] == "text_delta"), "text deltas are off by default");
}

#[tokio::test]
async fn otlp_sends_run_step_model_and_tool_spans_joined_to_the_callers_trace() {
    let received: Arc<Mutex<Vec<Value>>> = Arc::default();
    let sink = received.clone();
    let app = Router::new().route("/v1/traces", post(move |Json(v): Json<Value>| {
        let sink = sink.clone();
        async move { sink.lock().unwrap().push(v); "{}" }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await });

    let otlp = Arc::new(OtlpExporter::new(&url, "claims-svc"));
    let a = agent_with(otlp.clone());
    let tp = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
    a.run_with("go", RunOptions::new().metadata("traceparent", tp)).await.unwrap();
    otlp.flush().await;
    tokio::time::sleep(Duration::from_millis(200)).await;

    let batches = received.lock().unwrap().clone();
    assert!(!batches.is_empty(), "the collector received nothing");
    let spans: Vec<Value> = batches
        .iter()
        .flat_map(|b| b["resourceSpans"].as_array().unwrap().iter())
        .flat_map(|r| r["scopeSpans"].as_array().unwrap().iter())
        .flat_map(|s| s["spans"].as_array().unwrap().clone())
        .collect();
    let names: Vec<&str> = spans.iter().map(|s| s["name"].as_str().unwrap()).collect();
    for n in ["agent.run", "agent.step", "model.call", "tool.lookup"] {
        assert!(names.contains(&n), "span `{n}` missing from {names:?}");
    }
    assert!(spans.iter().all(|s| s["traceId"] == "0af7651916cd43dd8448eb211c80319c"), "all spans join the caller's trace");
    let run = spans.iter().find(|s| s["name"] == "agent.run").unwrap();
    assert_eq!(run["parentSpanId"], "b7ad6b7169203331", "the run is a child of the caller's span");
    let service = batches[0]["resourceSpans"][0]["resource"]["attributes"].to_string();
    assert!(service.contains("claims-svc"));
}
