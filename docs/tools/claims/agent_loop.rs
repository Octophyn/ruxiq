//! Claims made by modules/agent.md about the loop, limits and failure detection.
use std::sync::Arc;

use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::{Agent, AgentConfig, CallOutcome, Limit, RunOptions, RunStatus};
use ruxiq_models::prompt::Role;
use ruxiq_tools::{FnTool, Tool, ToolError};
use serde_json::json;

fn echo_tool(name: &str) -> Arc<dyn Tool> {
    Arc::new(FnTool::new(name, "echo", |_: serde_json::Value| async move { Ok::<_, ToolError>("ok") }))
}

fn failing_tool(name: &str) -> Arc<dyn Tool> {
    Arc::new(FnTool::new(name, "fails", |_: serde_json::Value| async move { Err::<String, _>(ToolError::failed("nope")) }))
}

#[test]
fn documented_defaults() {
    let c = AgentConfig::default();
    assert_eq!((c.name.as_str(), c.system_prompt.as_str()), ("agent", ""));
    assert_eq!((c.max_steps, c.max_tool_calls, c.max_calls_per_step), (12, 64, 8));
    assert!(c.parallel_tools);
    assert_eq!(c.tool_concurrency, 4);
    assert!(c.temperature.is_none() && c.max_output_tokens.is_none());
    assert_eq!(c.model_timeout, Some(std::time::Duration::from_secs(120)));
    assert_eq!(c.model_retries, 2);
    assert!(c.max_total_tokens.is_none() && c.max_cost.is_none());
    assert_eq!((c.max_consecutive_tool_errors, c.max_identical_calls), (3, 2));
    assert!(!c.stream);
    assert!(c.context_tokens.is_none());
    assert_eq!((c.reserve_tokens, c.keep_turns, c.max_tools), (1024, 2, 64));
    assert!(c.summarize_over.is_none());
}

#[tokio::test]
async fn tool_call_ids_are_rewritten_to_call_n() {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("t", json!({})), Reply::text("done")]));
    let agent = Agent::builder(llm.clone()).tool(echo_tool("t")).build().unwrap();
    let report = agent.run("go").await.unwrap();
    let ids: Vec<String> = report
        .state
        .messages
        .iter()
        .flat_map(|m| m.tool_calls.iter().map(|c| c.id.clone()))
        .collect();
    assert_eq!(ids, vec!["call_1"], "{ids:?}");
}

#[tokio::test]
async fn the_last_allowed_step_is_called_without_tools() {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("t", json!({"n": 1})), Reply::text("forced answer")]));
    let agent = Agent::builder(llm.clone()).tool(echo_tool("t")).max_steps(2).build().unwrap();
    let report = agent.run("go").await.unwrap();
    assert_eq!(report.status, RunStatus::Completed);
    let prompts = llm.prompts();
    assert!(!prompts[0].tools.is_empty(), "first step offers the tool");
    assert!(prompts[1].tools.is_empty(), "the last step must offer no tools");
}

#[tokio::test]
async fn too_many_steps_is_a_limit_and_continue_run_grants_a_new_allowance() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("t", json!({"a": 1})),
        Reply::call("t", json!({"a": 2})),
        Reply::text("finally"),
    ]));
    // With max_steps 1 the only step is the forced no-tools step, which here replies with a tool call -> limit.
    let agent = Agent::builder(llm).tool(echo_tool("t")).max_steps(1).build().unwrap();
    let report = agent.run("go").await.unwrap();
    assert!(matches!(report.status, RunStatus::LimitReached { limit: Limit::Steps }), "{:?}", report.status);
    let again = agent.continue_run(report.state, RunOptions::new()).await.unwrap();
    assert!(again.steps > report.steps, "the run must continue after raising the allowance");
}

#[tokio::test]
async fn calls_beyond_max_calls_per_step_are_skipped_but_every_call_gets_a_result() {
    let calls: Vec<(&str, serde_json::Value)> = (0..4).map(|i| ("t", json!({"i": i}))).collect();
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::calls(calls), Reply::text("done")]));
    let mut cfg = AgentConfig::default();
    cfg.max_calls_per_step = 2;
    let agent = Agent::builder(llm).config(cfg).tool(echo_tool("t")).build().unwrap();
    let report = agent.run("go").await.unwrap();
    let step = &report.state.steps[0];
    assert_eq!(step.calls.len(), 4);
    let ok = step.calls.iter().filter(|c| matches!(c.outcome, CallOutcome::Ok { .. })).count();
    let skipped = step.calls.iter().filter(|c| matches!(c.outcome, CallOutcome::Skipped { .. })).count();
    assert_eq!((ok, skipped), (2, 2));
    let results = report.state.messages.iter().filter(|m| m.role == Role::Tool).count();
    assert_eq!(results, 4, "history must never contain a call without a result");
}

#[tokio::test]
async fn identical_calls_are_refused_after_max_identical_calls() {
    let same = || Reply::call("t", json!({"x": 1}));
    let llm = Arc::new(ScriptedLlm::new(vec![same(), same(), same(), Reply::text("done")]));
    let agent = Agent::builder(llm).tool(echo_tool("t")).build().unwrap();
    let report = agent.run("go").await.unwrap();
    let outcomes: Vec<bool> = report.state.steps.iter().flat_map(|s| s.calls.iter()).map(|c| matches!(c.outcome, CallOutcome::Ok { .. })).collect();
    assert_eq!(outcomes, vec![true, true, false], "default max_identical_calls is 2");
}

#[tokio::test]
async fn three_all_failed_steps_in_a_row_fail_the_run() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("bad", json!({"a": 1})),
        Reply::call("bad", json!({"a": 2})),
        Reply::call("bad", json!({"a": 3})),
        Reply::text("unreached"),
    ]));
    let agent = Agent::builder(llm).tool(failing_tool("bad")).build().unwrap();
    let report = agent.run("go").await.unwrap();
    assert!(matches!(report.status, RunStatus::Failed { .. }), "{:?}", report.status);
    assert_eq!(report.steps, 3);
}

#[tokio::test]
async fn an_empty_reply_is_nudged_once_then_fails() {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text(""), Reply::text(""), Reply::text("never")]));
    let agent = Agent::builder(llm.clone()).build().unwrap();
    let report = agent.run("go").await.unwrap();
    assert!(matches!(report.status, RunStatus::Failed { .. }), "{:?}", report.status);
    assert_eq!(llm.calls(), 2, "one nudge, then give up");
}

#[tokio::test]
async fn a_model_error_ends_the_run_failed_and_resumable() {
    let llm = Arc::new(ScriptedLlm::new(vec![]).then_fail("down").then(Reply::text("back")));
    let mut cfg = AgentConfig::default();
    cfg.model_retries = 0;
    let agent = Agent::builder(llm).config(cfg).build().unwrap();
    let report = agent.run("go").await.unwrap();
    assert!(matches!(report.status, RunStatus::Failed { .. }), "{:?}", report.status);
    let again = agent.continue_run(report.state, RunOptions::new()).await.unwrap();
    assert_eq!(again.status, RunStatus::Completed, "continue_run retries a failed run");
    assert_eq!(again.text(), Some("back"));
}

#[tokio::test]
async fn max_tool_calls_stops_further_execution() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("t", json!({"i": 1})),
        Reply::call("t", json!({"i": 2})),
        Reply::call("t", json!({"i": 3})),
        Reply::text("done"),
    ]));
    let mut cfg = AgentConfig::default();
    cfg.max_tool_calls = 2;
    let agent = Agent::builder(llm).config(cfg).tool(echo_tool("t")).build().unwrap();
    let report = agent.run("go").await.unwrap();
    let executed = report.state.steps.iter().flat_map(|s| s.calls.iter()).filter(|c| matches!(c.outcome, CallOutcome::Ok { .. })).count();
    assert_eq!(executed, 2);
}

#[tokio::test]
async fn token_and_cost_limits_end_the_run_with_a_limit() {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("t", json!({"i": 1})).with_usage(900, 200), Reply::text("more").with_usage(10, 10)]));
    let agent = Agent::builder(llm).tool(echo_tool("t")).max_total_tokens(1000).build().unwrap();
    let report = agent.run("go").await.unwrap();
    assert!(matches!(report.status, RunStatus::LimitReached { limit: Limit::Tokens }), "{:?}", report.status);
}

#[tokio::test]
async fn builder_config_replaces_earlier_name_and_prompt() {
    // documented: call `config` first, then name/system_prompt (or put them inside the config)
    let a = Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).name("first").config(AgentConfig::default()).build().unwrap();
    assert_eq!(a.name(), "agent", "config() overwrote the name set before it");
    let b = Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).config(AgentConfig::default()).name("second").build().unwrap();
    assert_eq!(b.name(), "second");
}

#[tokio::test]
async fn invalid_settings_are_rejected_at_build() {
    // the `max_steps(n)` method clamps to 1; a config with 0 is rejected
    let one = Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).max_steps(0).build().unwrap();
    assert_eq!(one.config().max_steps, 1);
    let mut cfg = AgentConfig::default();
    cfg.max_steps = 0;
    let err = Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).config(cfg).build().err().expect("max_steps 0 is invalid");
    assert!(err.to_string().to_lowercase().contains("max_steps"), "{err}");
}
