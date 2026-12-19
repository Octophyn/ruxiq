//! Claims made by modules/agent.md about approvals, guards, recovery, persistence, modes and patterns.
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::*;
use ruxiq_tools::{FnTool, Risk, Tool, ToolError, ToolRegistry};
use serde_json::{Value, json};

fn tool(name: &str, risk: Risk) -> Arc<dyn Tool> {
    Arc::new(FnTool::new(name, "t", |_: Value| async move { Ok::<_, ToolError>("done") }).risk(risk))
}

fn agent_with(replies: Vec<Reply>, policy: ApprovalPolicy, tools: Vec<Arc<dyn Tool>>) -> (Arc<ScriptedLlm>, Agent) {
    let llm = Arc::new(ScriptedLlm::new(replies));
    let mut b = Agent::builder(llm.clone()).approval_policy(policy);
    for t in tools {
        b = b.tool(t);
    }
    (llm, b.build().unwrap())
}

// ----------------------------------------------------------------------------------------- approvals

#[tokio::test]
async fn dangerous_tools_wait_by_default_and_safe_ones_do_not() {
    let (_, a) = agent_with(
        vec![Reply::calls(vec![("safe", json!({})), ("danger", json!({}))]), Reply::text("x")],
        ApprovalPolicy::new(),
        vec![tool("safe", Risk::Safe), tool("danger", Risk::Dangerous)],
    );
    let r = a.run("go").await.unwrap();
    assert_eq!(r.status, RunStatus::WaitingApproval);
    assert_eq!(r.pending_approvals.len(), 1);
    assert_eq!(r.pending_approvals[0].tool, "danger");
}

#[tokio::test]
async fn policy_rules_first_match_wins_then_threshold_documented_order() {
    // rules in the order added; deny before allow for the same name wins
    let p = ApprovalPolicy::new().deny("x_*", "no").allow("x_ok").risk_threshold(Some(Risk::Sensitive));
    let (_, a) = agent_with(
        vec![Reply::call("x_ok", json!({})), Reply::text("done")],
        p,
        vec![tool("x_ok", Risk::Dangerous)],
    );
    let r = a.run("go").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    let denied = matches!(r.state.steps[0].calls[0].outcome, CallOutcome::Denied { .. });
    assert!(denied, "the earlier `deny x_*` rule must win over the later `allow x_ok`: {:?}", r.state.steps[0].calls[0].outcome);
}

#[tokio::test]
async fn threshold_sensitive_asks_for_sensitive_and_none_disables() {
    let (_, a) = agent_with(vec![Reply::call("s", json!({}))], ApprovalPolicy::new().risk_threshold(Some(Risk::Sensitive)), vec![tool("s", Risk::Sensitive)]);
    assert_eq!(a.run("go").await.unwrap().status, RunStatus::WaitingApproval);
    let (_, a) = agent_with(vec![Reply::call("d", json!({})), Reply::text("ok")], ApprovalPolicy::new().risk_threshold(None), vec![tool("d", Risk::Dangerous)]);
    assert_eq!(a.run("go").await.unwrap().status, RunStatus::Completed);
    let (_, a) = agent_with(vec![Reply::call("d", json!({})), Reply::text("ok")], ApprovalPolicy::allow_all(), vec![tool("d", Risk::Dangerous)]);
    assert_eq!(a.run("go").await.unwrap().status, RunStatus::Completed);
}

#[tokio::test]
async fn require_if_asks_only_when_the_predicate_holds() {
    let p = ApprovalPolicy::new().require_if("pay", "large", |args| args["amount"].as_f64().unwrap_or(0.0) > 1000.0);
    let (_, a) = agent_with(vec![Reply::call("pay", json!({"amount": 5})), Reply::text("ok")], p.clone(), vec![tool("pay", Risk::Safe)]);
    assert_eq!(a.run("go").await.unwrap().status, RunStatus::Completed);
    let (_, a) = agent_with(vec![Reply::call("pay", json!({"amount": 5000}))], p, vec![tool("pay", Risk::Safe)]);
    assert_eq!(a.run("go").await.unwrap().status, RunStatus::WaitingApproval);
}

#[tokio::test]
async fn resume_with_approve_edit_deny_and_wrong_ids() {
    let seen: Arc<Mutex<Vec<Value>>> = Arc::default();
    let s = seen.clone();
    let t: Arc<dyn Tool> = Arc::new(FnTool::new("wipe", "w", move |a: Value| {
        let s = s.clone();
        async move {
            s.lock().unwrap().push(a);
            Ok::<_, ToolError>("wiped")
        }
    }).risk(Risk::Dangerous));
    let mk = |replies| {
        let llm = Arc::new(ScriptedLlm::new(replies));
        Agent::builder(llm).tool(t.clone()).build().unwrap()
    };
    // ApproveWith: arguments are replaced
    let a = mk(vec![Reply::call("wipe", json!({"dir": "a"})), Reply::text("done")]);
    let r = a.run("go").await.unwrap();
    let id = r.pending_approvals[0].call_id.clone();
    let done = a.resume(r.state, vec![(id, Decision::ApproveWith { arguments: json!({"dir": "b"}) })], RunOptions::new()).await.unwrap();
    assert_eq!(done.status, RunStatus::Completed);
    assert_eq!(seen.lock().unwrap().as_slice(), &[json!({"dir": "b"})]);
    // Deny: tool never runs, the run goes on
    let a = mk(vec![Reply::call("wipe", json!({"dir": "a"})), Reply::text("ok, not done")]);
    let r = a.run("go").await.unwrap();
    let id = r.pending_approvals[0].call_id.clone();
    let before = seen.lock().unwrap().len();
    let done = a.resume(r.state, vec![(id, Decision::Deny { reason: "no".into() })], RunOptions::new()).await.unwrap();
    assert_eq!(done.status, RunStatus::Completed);
    assert_eq!(seen.lock().unwrap().len(), before);
    // an id that was never asked is a State error; unanswered requests keep the run waiting
    let a = mk(vec![Reply::call("wipe", json!({"dir": "a"}))]);
    let r = a.run("go").await.unwrap();
    let err = a.resume(r.state.clone(), vec![("call_99".into(), Decision::Approve)], RunOptions::new()).await.err().expect("must be an error");
    assert!(matches!(err, AgentError::State(_)), "{err}");
    let still = a.resume(r.state, vec![], RunOptions::new()).await.unwrap();
    assert_eq!(still.status, RunStatus::WaitingApproval);
}

#[tokio::test]
async fn an_inline_approver_never_stops_the_run() {
    let (_, a) = {
        let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("d", json!({})), Reply::text("ok")]));
        (llm.clone(), Agent::builder(llm).tool(tool("d", Risk::Dangerous)).approver(Arc::new(AutoApprove)).build().unwrap())
    };
    assert_eq!(a.run("go").await.unwrap().status, RunStatus::Completed);
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("d", json!({})), Reply::text("ok")]));
    let a = Agent::builder(llm).tool(tool("d", Risk::Dangerous)).approver(Arc::new(AutoDeny("nope".into()))).build().unwrap();
    let r = a.run("go").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    assert!(matches!(r.state.steps[0].calls[0].outcome, CallOutcome::Denied { .. }));
}

// ----------------------------------------------------------------------------------------- guards

struct Script {
    input: GuardVerdict,
    output: GuardVerdict,
    tool_out: GuardVerdict,
    tool_call: GuardVerdict,
}
fn v(s: &GuardVerdict) -> GuardVerdict {
    match s {
        GuardVerdict::Allow => GuardVerdict::Allow,
        GuardVerdict::Rewrite(t) => GuardVerdict::Rewrite(t.clone()),
        GuardVerdict::Block(t) => GuardVerdict::Block(t.clone()),
        other => panic!("unscripted verdict {other:?}"),
    }
}
#[async_trait]
impl Guard for Script {
    async fn check_input(&self, _: &str, _: &GuardContext<'_>) -> GuardVerdict { v(&self.input) }
    async fn check_output(&self, _: &str, _: &GuardContext<'_>) -> GuardVerdict { v(&self.output) }
    async fn check_tool_output(&self, _: &str, _: &str, _: &GuardContext<'_>) -> GuardVerdict { v(&self.tool_out) }
    async fn check_tool_call(&self, _: &str, _: &Value, _: &GuardContext<'_>) -> GuardVerdict { v(&self.tool_call) }
}
fn allow() -> GuardVerdict { GuardVerdict::Allow }

#[tokio::test]
async fn blocked_input_fails_the_run_and_never_enters_history() {
    let g = Script { input: GuardVerdict::Block("bad".into()), output: allow(), tool_out: allow(), tool_call: allow() };
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("never")]));
    let a = Agent::builder(llm.clone()).guard(Arc::new(g)).build().unwrap();
    let r = a.run("secret thing").await.unwrap();
    assert!(matches!(r.status, RunStatus::Failed { .. }));
    assert_eq!(llm.calls(), 0, "the model must not be called");
    assert!(!r.state.messages.iter().any(|m| m.content.contains("secret thing")));
}

#[tokio::test]
async fn a_blocked_reply_leaves_the_earlier_conversation_intact() {
    struct OnlyBlockWord;
    #[async_trait]
    impl Guard for OnlyBlockWord {
        async fn check_input(&self, t: &str, _: &GuardContext<'_>) -> GuardVerdict {
            if t.contains("FORBIDDEN") { GuardVerdict::Block("no".into()) } else { GuardVerdict::Allow }
        }
    }
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("first answer")]));
    let a = Agent::builder(llm).guard(Arc::new(OnlyBlockWord)).build().unwrap();
    let r1 = a.run("hello").await.unwrap();
    let len = r1.state.messages.len();
    let r2 = a.reply(r1.state, "FORBIDDEN", RunOptions::new()).await.unwrap();
    assert!(matches!(r2.status, RunStatus::Failed { .. }));
    assert_eq!(r2.state.messages.len(), len, "earlier conversation intact, blocked text not added");
}

#[tokio::test]
async fn rewrites_chain_and_the_first_block_wins() {
    struct Upper;
    #[async_trait]
    impl Guard for Upper {
        async fn check_input(&self, t: &str, _: &GuardContext<'_>) -> GuardVerdict { GuardVerdict::Rewrite(t.to_uppercase()) }
    }
    struct Suffix;
    #[async_trait]
    impl Guard for Suffix {
        async fn check_input(&self, t: &str, _: &GuardContext<'_>) -> GuardVerdict { GuardVerdict::Rewrite(format!("{t}!")) }
    }
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("ok")]));
    let a = Agent::builder(llm.clone()).guard(Arc::new(Upper)).guard(Arc::new(Suffix)).build().unwrap();
    a.run("hi").await.unwrap();
    let last_user = llm.prompts()[0].history.last().unwrap().content.clone();
    assert_eq!(last_user, "HI!", "guards run in registration order and rewrites chain");
}

#[tokio::test]
async fn blocked_tool_output_is_withheld_and_blocked_calls_and_answers_behave() {
    let g = Script { input: allow(), output: allow(), tool_out: GuardVerdict::Block("secret".into()), tool_call: allow() };
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("t", json!({})), Reply::text("done")]));
    let a = Agent::builder(llm.clone()).tool(tool("t", Risk::Safe)).guard(Arc::new(g)).build().unwrap();
    a.run("go").await.unwrap();
    let second = &llm.prompts()[1];
    let tool_msg = second.history.iter().find(|m| m.role == ruxiq_models::prompt::Role::Tool).unwrap();
    assert!(tool_msg.content.contains("withheld by a security policy"), "{}", tool_msg.content);

    let g = Script { input: allow(), output: allow(), tool_out: allow(), tool_call: GuardVerdict::Block("not allowed".into()) };
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("t", json!({})), Reply::text("done")]));
    let a = Agent::builder(llm).tool(tool("t", Risk::Safe)).guard(Arc::new(g)).build().unwrap();
    let r = a.run("go").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    assert!(matches!(r.state.steps[0].calls[0].outcome, CallOutcome::Denied { .. }));

    let g = Script { input: allow(), output: GuardVerdict::Block("leak".into()), tool_out: allow(), tool_call: allow() };
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("the answer")]));
    let a = Agent::builder(llm).guard(Arc::new(g)).build().unwrap();
    let r = a.run("go").await.unwrap();
    assert!(matches!(r.status, RunStatus::Failed { .. }));
    assert!(r.output.is_none(), "no output may be returned from a blocked answer");
}

// ----------------------------------------------------------------------------------------- recovery

#[test]
fn failures_are_classified_as_documented() {
    assert_eq!(classify(&ToolError::Timeout(Duration::from_secs(1))), FailureClass::Timeout);
    assert_eq!(classify(&ToolError::InvalidInput("x".into())), FailureClass::InvalidInput);
    assert_eq!(classify(&ToolError::Cancelled), FailureClass::Cancelled);
    assert_eq!(classify(&ToolError::failed("HTTP 401 unauthorized")), FailureClass::Auth);
    assert_eq!(classify(&ToolError::failed("the token expired")), FailureClass::Auth);
}

#[tokio::test]
async fn an_unavailable_tool_falls_back_to_its_alternate() {
    let primary: Arc<dyn Tool> = Arc::new(FnTool::new("primary", "p", |_: Value| async move { Ok::<_, ToolError>("from primary") }));
    let backup: Arc<dyn Tool> = Arc::new(FnTool::new("backup", "b", |_: Value| async move { Ok::<_, ToolError>("from backup") }));
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("primary", json!({})), Reply::text("done")]));
    let registry = ToolRegistry::new();
    registry.register(primary).unwrap();
    registry.register(backup).unwrap();
    registry.set_enabled("primary", false).unwrap(); // an unavailable (disabled) tool
    let a = Agent::builder(llm.clone()).registry(registry).recovery(RecoveryPolicy::new().alternate("primary", ["backup"])).build().unwrap();
    let r = a.run("go").await.unwrap();
    assert!(matches!(r.state.steps[0].calls[0].outcome, CallOutcome::Ok { .. }), "{:?}", r.state.steps[0].calls[0].outcome);
    let tool_msg = llm.prompts()[1].history.iter().find(|m| m.role == ruxiq_models::prompt::Role::Tool).unwrap().content.clone();
    assert!(tool_msg.contains("from backup") && tool_msg.contains("backup"), "{tool_msg}");
}

// ----------------------------------------------------------------------------------------- events

#[tokio::test]
async fn events_serialize_as_snake_case_tagged_objects() {
    struct Collect(Mutex<Vec<Value>>);
    impl Observer for Collect {
        fn on_event(&self, _: &str, e: &AgentEvent) { self.0.lock().unwrap().push(serde_json::to_value(e).unwrap()); }
    }
    let c = Arc::new(Collect(Mutex::new(vec![])));
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("t", json!({})), Reply::text("done")]));
    let a = Agent::builder(llm).tool(tool("t", Risk::Safe)).observer(c.clone()).build().unwrap();
    a.run("go").await.unwrap();
    let names: Vec<String> = c.0.lock().unwrap().iter().map(|e| e["event"].as_str().unwrap().to_string()).collect();
    assert_eq!(
        names,
        ["run_started", "step_started", "model_replied", "tool_call_started", "tool_call_finished", "step_started", "model_replied", "run_finished"]
    );
}

// ----------------------------------------------------------------------------------------- persistence & state

#[tokio::test]
async fn file_run_store_saves_and_validates_ids() {
    let dir = std::env::temp_dir().join(format!("runs-claim-{}", std::process::id()));
    let store: Arc<dyn RunStore> = Arc::new(FileRunStore::open(&dir).await.unwrap());
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("d", json!({}))]));
    let a = Agent::builder(llm).tool(tool("d", Risk::Dangerous)).run_store(store.clone()).build().unwrap();
    let r = a.run("go").await.unwrap();
    assert!(dir.join(format!("{}.json", r.run_id)).exists(), "one JSON file per run");
    let waiting = a.runs_awaiting_approval().await.unwrap();
    assert_eq!(waiting.len(), 1);
    assert!(a.load_run(&r.run_id).await.unwrap().is_some());
    assert!(a.load_run("../../etc/passwd").await.is_err(), "ids that could escape the directory are rejected");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn timeline_state_at_fork_and_rollback_behave_as_documented() {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("t", json!({"a": 1})), Reply::call("t", json!({"a": 2})), Reply::text("done")]));
    let a = Agent::builder(llm).tool(tool("t", Risk::Safe)).build().unwrap();
    let r = a.run("go").await.unwrap();
    let state = r.state;
    let tl = state.timeline();
    assert_eq!(tl.len(), 3);
    let at1 = state.state_at(1).unwrap();
    assert_eq!(at1.run_id, state.run_id, "state_at keeps the run id");
    assert_eq!(at1.steps.len(), 1);
    let fork = state.fork_at(1, "run_fork_1").unwrap();
    assert_eq!(fork.run_id, "run_fork_1");
    assert_eq!(fork.status, RunStatus::Paused, "fork_at leaves the branch Paused");
    let mut rewound = state.clone();
    rewound.rollback_to(1).unwrap();
    assert_eq!(rewound.status, RunStatus::Paused);
    assert_eq!(rewound.steps.len(), 1);
}

// ----------------------------------------------------------------------------------------- modes & patterns

#[tokio::test]
async fn spawn_run_batch_keep_order_and_isolate_failures() {
    let a = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new((0..3).map(|i| Reply::text(format!("r{i}"))).collect()))).build().unwrap());
    let h = a.spawn("x", RunOptions::new());
    assert!(h.wait().await.unwrap().is_completed());
    let b = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("a"), Reply::text("b")]))).build().unwrap());
    let out = b.run_batch(vec!["1".into(), "2".into()], 1, RunOptions::new()).await;
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].as_ref().unwrap().text(), Some("a"));
    assert_eq!(out[1].as_ref().unwrap().text(), Some("b"));
}

#[tokio::test]
async fn run_typed_tolerates_fences_and_repairs_bad_output() {
    #[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
    struct V { ok: bool }
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("not json at all"), Reply::text("Here you go:\n```json\n{\"ok\": true}\n```")]));
    let a = Agent::builder(llm.clone()).build().unwrap();
    let t = a.run_typed::<V>("q", RunOptions::new(), 2).await.unwrap();
    assert!(t.value.ok);
    assert_eq!(llm.calls(), 2, "one repair round");
}

#[tokio::test]
async fn reflection_stops_when_the_review_says_ok() {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("draft"), Reply::text("OK")]));
    let a = Agent::builder(llm.clone()).build().unwrap();
    let r = a.run_reflective("write", RunOptions::new(), 3).await.unwrap();
    assert!(r.is_completed());
    assert_eq!(llm.calls(), 2);
}
