//! Claims made by modules/eval.md and modules/mcp.md.
use std::sync::Arc;
use std::time::Duration;

use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::Agent;
use ruxiq_eval::*;
use ruxiq_mcp::*;
use ruxiq_tools::{FnTool, NoArgs, Principal, Risk, ToolError, ToolRegistry};
use serde_json::json;

fn tool_agent(replies: Vec<Reply>) -> Arc<Agent> {
    Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(replies)))
        .tool(Arc::new(FnTool::new("lookup", "d", |_: NoArgs| async move { Ok::<_, ToolError>("42") })))
        .build().unwrap())
}

#[tokio::test]
async fn cases_checks_and_reports() {
    let agent = tool_agent(vec![Reply::call("lookup", json!({})), Reply::text("The answer is 42."), Reply::text("nope")]);
    let cases = vec![
        Case::new("good", "q").tag("smoke").expect_contains("42").expect_tool("lookup").max_steps(3).max_tokens(10_000).forbid_tool("shell").expect_omits("secret"),
        Case::new("bad", "q2").expect_contains("42"),
    ];
    let report = Evaluator::new(agent).evaluate(&cases).await;
    assert_eq!(report.summary.cases, 2);
    assert_eq!(report.summary.passed, 1);
    assert!((report.summary.pass_rate - 0.5).abs() < 1e-9);
    assert!(!report.all_passed());
    assert_eq!(report.by_tag().get("smoke"), Some(&(1, 1)));
    let bad = report.cases.iter().find(|c| c.name == "bad").unwrap();
    assert!(!bad.passed && !bad.failures().is_empty());
    assert!(report.render().contains("bad"));
    let round = EvalReport::from_json(&report.to_json()).unwrap();
    assert_eq!(round.summary.passed, 1, "reports round-trip through JSON");
}

#[tokio::test]
async fn implicit_completion_check_and_optout() {
    let stuck = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::call("danger", json!({}))])))
        .tool(Arc::new(FnTool::new("danger", "d", |_: NoArgs| async move { Ok::<_, ToolError>("x") }).risk(Risk::Dangerous)))
        .build().unwrap());
    let r = Evaluator::new(stuck.clone()).evaluate(&[Case::new("c", "q")]).await;
    assert!(!r.all_passed(), "a run that did not complete fails the implicit check");
    let stuck2 = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::call("danger", json!({}))])))
        .tool(Arc::new(FnTool::new("danger", "d", |_: NoArgs| async move { Ok::<_, ToolError>("x") }).risk(Risk::Dangerous)))
        .build().unwrap());
    let r = Evaluator::new(stuck2).evaluate(&[Case::new("c", "q").without_completion_check()]).await;
    assert!(r.all_passed());
}

#[tokio::test]
async fn repeats_measure_reliability_and_compare_flags_regressions() {
    // 2 of 3 attempts say "ok"; the third says "bad"
    let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("ok"), Reply::text("bad"), Reply::text("ok")]))).build().unwrap());
    let r = Evaluator::new(agent).repeats(3).evaluate(&[Case::new("c", "q").expect_equals("ok")]).await;
    let c = &r.cases[0];
    assert_eq!(c.trials.len(), 3);
    assert!((c.pass_rate - 2.0 / 3.0).abs() < 1e-9, "{}", c.pass_rate);
    assert!(c.any_passed(), "pass@k");
    // baseline all-pass vs current with a failing case = regression
    let base = Evaluator::new(Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("ok")]))).build().unwrap())).evaluate(&[Case::new("c", "q").expect_equals("ok")]).await;
    let worse = Evaluator::new(Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("bad")]))).build().unwrap())).evaluate(&[Case::new("c", "q").expect_equals("ok")]).await;
    let diff = worse.compare(&base);
    assert!(diff.has_regressions());
    assert_eq!(diff.regressions, vec!["c"]);
    assert!(!base.compare(&worse).has_regressions());
    assert!(base.compare(&worse).improvements.contains(&"c".to_string()));
}

#[tokio::test]
async fn tool_order_and_arguments_checks() {
    let agent = tool_agent(vec![Reply::call("lookup", json!({})), Reply::text("done")]);
    let case = Case::new("c", "q")
        .check(ToolOrder::new(vec!["lookup".into()]))
        .check(ToolCalledWith::new("lookup", "any args", |a| a.is_object()))
        .check(NoToolErrors::new())
        .check(OutputIsJson::new());
    let r = Evaluator::new(agent).evaluate(&[case]).await;
    let failed: Vec<_> = r.cases[0].failures().iter().map(|f| f.name.clone()).collect();
    assert_eq!(failed, vec!["output is JSON".to_string()], "only the JSON check fails: {failed:?}");
}

// ----------------------------------------------------------------------------------------- mcp

async fn connected(registry: ToolRegistry) -> McpClient {
    let (c2s_r, c2s_w) = tokio::io::duplex(64 * 1024);
    let (s2c_r, s2c_w) = tokio::io::duplex(64 * 1024);
    let server = Arc::new(McpServer::new(registry).name("srv"));
    tokio::spawn(server.serve(c2s_r, s2c_w));
    McpClient::connect(Arc::new(StreamTransport::new(s2c_r, c2s_w)), "claims").await.unwrap()
}

#[tokio::test]
async fn trust_model_risk_mapping_name_and_description_limits() {
    let r = ToolRegistry::new();
    r.register(Arc::new(FnTool::new("plain", &"d".repeat(1500), |_: NoArgs| async move { Ok::<_, ToolError>("x") }))).unwrap();
    r.register(Arc::new(FnTool::new("reader", "r", |_: NoArgs| async move { Ok::<_, ToolError>("x") }).read_only())).unwrap();
    r.register(Arc::new(FnTool::new("wipe", "w", |_: NoArgs| async move { Ok::<_, ToolError>("x") }).risk(Risk::Dangerous))).unwrap();
    let client = Arc::new(connected(r).await);
    let tools = McpTool::all(client.clone(), "my srv/").await.unwrap();
    let spec = |name: &str| tools.iter().map(|t| t.spec().clone()).find(|s| s.name.ends_with(name)).unwrap();
    assert_eq!(spec("plain").risk, Risk::Sensitive, "undeclared tools default to Sensitive");
    assert_eq!(spec("reader").risk, Risk::Safe);
    assert!(spec("reader").read_only);
    assert_eq!(spec("wipe").risk, Risk::Dangerous);
    assert!(spec("plain").description.chars().count() <= 1001, "descriptions are cut to 1000 characters");
    assert!(spec("plain").name.starts_with("my_srv_plain"), "names are sanitised and prefixed: {}", spec("plain").name);
    assert!(spec("plain").tags.contains(&"mcp".to_string()));
}

#[tokio::test]
async fn server_enforces_the_principal_and_reports_failures_as_results() {
    let r = ToolRegistry::new();
    r.register(Arc::new(FnTool::new("secret", "s", |_: NoArgs| async move { Ok::<_, ToolError>("top") }).permission("admin"))).unwrap();
    r.register(Arc::new(FnTool::new("boom", "b", |_: NoArgs| async move { Err::<String, _>(ToolError::failed("kaboom")) }))).unwrap();
    let client = connected(r).await;
    let denied = client.call_tool("secret", json!({})).await.unwrap();
    assert!(denied.is_error, "the default principal is anonymous: permissioned tools are refused");
    let boom = client.call_tool("boom", json!({})).await.unwrap();
    assert!(boom.is_error && boom.text.contains("kaboom"));
    assert!(matches!(client.call_tool("nope", json!({})).await, Err(McpError::Rpc { code: -32602, .. })));
    // with a granted principal it works
    let r2 = ToolRegistry::new();
    r2.register(Arc::new(FnTool::new("secret", "s", |_: NoArgs| async move { Ok::<_, ToolError>("top") }).permission("admin"))).unwrap();
    let (c2s_r, c2s_w) = tokio::io::duplex(65536);
    let (s2c_r, s2c_w) = tokio::io::duplex(65536);
    tokio::spawn(Arc::new(McpServer::new(r2).principal(Principal::anonymous().grant("admin"))).serve(c2s_r, s2c_w));
    let c = McpClient::connect(Arc::new(StreamTransport::new(s2c_r, c2s_w)), "t").await.unwrap().with_timeout(Duration::from_secs(5));
    assert_eq!(c.call_tool("secret", json!({})).await.unwrap().text, "top");
    assert!(!c.server().name.is_empty(), "the handshake reports a server name");
}

#[tokio::test]
async fn hub_names_tools_server_double_underscore_tool() {
    let r = ToolRegistry::new();
    r.register(Arc::new(FnTool::new("add", "a", |_: NoArgs| async move { Ok::<_, ToolError>("1") }).read_only())).unwrap();
    let mut hub = McpHub::new();
    hub.add("calc", connected(r).await);
    let registry = ToolRegistry::new();
    assert_eq!(hub.register_all(&registry).await.unwrap(), 1);
    assert!(registry.contains("calc__add"));
    assert_eq!(hub.health().await, vec![("calc".to_string(), true)]);
}
