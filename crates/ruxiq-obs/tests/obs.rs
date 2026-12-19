use std::sync::Arc;

use ruxiq_agent::{Agent, Decision, RunOptions};
use ruxiq_obs::{JsonlLog, Metrics, Pricing};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, Risk, ToolError};
use serde_json::json;

fn echo() -> Arc<FnTool<NoArgs, &'static str>> {
    Arc::new(
        FnTool::new("ping", "Pings", |_: NoArgs| async move {
            Ok::<_, ToolError>("pong")
        })
        .cost(0.5),
    )
}

fn boom() -> Arc<FnTool<NoArgs, &'static str>> {
    Arc::new(FnTool::new("boom", "Fails", |_: NoArgs| async move {
        Err::<&str, _>(ToolError::failed("no"))
    }))
}

fn risky() -> Arc<FnTool<NoArgs, &'static str>> {
    Arc::new(
        FnTool::new("wipe", "Deletes", |_: NoArgs| async move {
            Ok::<_, ToolError>("done")
        })
        .risk(Risk::Dangerous),
    )
}

#[tokio::test]
async fn counts_runs_tokens_tools_and_cost() {
    let metrics = Arc::new(Metrics::new().pricing(Pricing::new(1.0, 2.0)));
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::calls(vec![("ping", json!({})), ("boom", json!({}))]).with_usage(1_000_000, 0),
        Reply::text("done").with_usage(0, 500_000),
    ]));
    let agent = Agent::builder(llm)
        .name("helper")
        .tool(echo())
        .tool(boom())
        .observer(metrics.clone())
        .build()
        .unwrap();
    agent.run("go").await.unwrap();

    let s = metrics.agent("helper").unwrap();
    assert_eq!((s.runs_started, s.steps, s.model_calls), (1, 2, 2));
    assert_eq!(s.runs_finished["completed"], 1);
    assert_eq!(s.total_tokens(), 1_500_000);
    assert_eq!(s.tools["ping"].ok, 1);
    assert_eq!(s.tools["boom"].errors, 1);
    // 1.0 (prompt) + 1.0 (completion) + 0.5 (declared tool cost)
    assert!((s.total_cost() - 2.5).abs() < 1e-9, "{}", s.total_cost());
    assert_eq!(s.run_latency.count(), 1);
}

#[tokio::test]
async fn approvals_are_counted_and_prometheus_renders() {
    let metrics = Arc::new(Metrics::new());
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("wipe", json!({})),
        Reply::text("ok"),
    ]));
    let agent = Agent::builder(llm)
        .name("ops")
        .tool(risky())
        .observer(metrics.clone())
        .build()
        .unwrap();
    let r = agent.run("clean").await.unwrap();
    let id = r.pending_approvals[0].call_id.clone();
    agent
        .resume(
            r.state,
            vec![(id, Decision::Approve)],
            RunOptions::default(),
        )
        .await
        .unwrap();

    let s = metrics.agent("ops").unwrap();
    assert_eq!((s.approvals_requested, s.approvals_approved), (1, 1));
    assert_eq!(s.runs_finished["waiting_approval"], 1);
    assert_eq!(s.runs_finished["completed"], 1);

    let text = metrics.render_prometheus();
    assert!(
        text.contains("ruxiq_runs_started_total{agent=\"ops\"} 1"),
        "{text}"
    );
    assert!(text.contains("ruxiq_tool_calls_total{agent=\"ops\",tool=\"wipe\"} 1"));
    assert!(
        text.contains("ruxiq_tool_latency_ms_bucket{agent=\"ops\",tool=\"wipe\",le=\"+Inf\"} 1")
    );
}

#[tokio::test]
async fn events_are_logged_as_json_lines() {
    let path = std::env::temp_dir().join(format!("ruxiq_obs_{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&path);
    {
        let log = Arc::new(JsonlLog::open(&path).unwrap());
        let llm = Arc::new(ScriptedLlm::new(vec![
            Reply::call("ping", json!({})),
            Reply::text("done"),
        ]));
        let agent = Agent::builder(llm)
            .name("logger")
            .tool(echo())
            .observer(log)
            .build()
            .unwrap();
        agent.run("go").await.unwrap();
    }
    let lines: Vec<serde_json::Value> = std::fs::read_to_string(&path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let kinds: Vec<_> = lines
        .iter()
        .map(|l| l["event"]["event"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(kinds.first().map(String::as_str), Some("run_started"));
    assert_eq!(kinds.last().map(String::as_str), Some("run_finished"));
    assert!(kinds.contains(&"tool_call_finished".to_string()));
    assert!(
        lines
            .iter()
            .all(|l| l["agent"] == "logger" && l["at_ms"].as_u64().unwrap() > 0)
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn histogram_quantiles() {
    let mut h = ruxiq_obs::Histogram::default();
    for ms in [3, 8, 20, 40, 90, 200, 400, 900, 2000, 70_000] {
        h.observe_ms(ms);
    }
    assert_eq!(h.count(), 10);
    assert_eq!(h.quantile_ms(0.5), Some(100));
    assert_eq!(h.quantile_ms(1.0), Some(70_000));
    assert_eq!(h.max_ms(), 70_000);
    assert!(ruxiq_obs::Histogram::default().quantile_ms(0.5).is_none());
}
