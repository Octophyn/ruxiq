//! Claims made by modules/multi.md and modules/plan.md.
use std::sync::Arc;

use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::{Agent, RunOptions, RunStatus};
use ruxiq_multi::*;
use ruxiq_plan::*;
use serde_json::json;

fn agent(replies: Vec<Reply>) -> Arc<Agent> {
    Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(replies))).build().unwrap())
}
fn named(name: &str, replies: Vec<Reply>) -> Arc<Agent> {
    Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(replies))).name(name).build().unwrap())
}

#[tokio::test]
async fn agent_tool_depth_limit_and_task_argument() {
    assert_eq!(DEFAULT_MAX_DEPTH, 3);
    let leaf = agent(vec![Reply::text("leaf answer")]);
    let mid_llm = Arc::new(ScriptedLlm::new(vec![Reply::call("leaf", json!({"task": "q"})), Reply::text("mid done")]));
    let mid = Arc::new(Agent::builder(mid_llm.clone()).tool(Arc::new(AgentTool::new("leaf", "leaf", leaf).max_depth(1))).build().unwrap());
    let top = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::call("mid", json!({"task": "go"})), Reply::text("top done")])))
        .tool(Arc::new(AgentTool::new("mid", "mid", mid)))
        .build().unwrap();
    let r = top.run("start").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    // the inner tool has max_depth(1) and is called one level down (depth 1), so it is refused and the model is told to do the work itself
    let second_prompt = &mid_llm.prompts()[1];
    let tool_result = second_prompt.history.iter().find(|m| m.role == ruxiq_models::prompt::Role::Tool).unwrap();
    assert!(tool_result.content.contains("nested") || tool_result.content.contains("deep"), "{}", tool_result.content);
}

#[tokio::test]
async fn pipeline_panels_and_failures() {
    let r = pipeline(&[agent(vec![Reply::text("one")]), agent(vec![Reply::text("two")])], "task", RunOptions::new()).await.unwrap();
    assert_eq!((r.outputs.clone(), r.output.as_str()), (vec!["one".to_string(), "two".to_string()], "two"));
    let stuck = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::call("danger", json!({}))])))
        .tool(Arc::new(ruxiq_tools::FnTool::new("danger", "d", |_: serde_json::Value| async move { Ok::<_, ruxiq_tools::ToolError>("x") }).risk(ruxiq_tools::Risk::Dangerous)))
        .build().unwrap());
    let err = pipeline(&[stuck], "task", RunOptions::new()).await.unwrap_err();
    assert!(matches!(err, MultiError::Unfinished { .. }), "{err}");

    let ok = named("ok", vec![Reply::text("answer")]);
    let bad = named("bad", vec![]);
    let chair = agent(vec![Reply::text("merged")]);
    let p = mixture_of_agents(&[ok.clone(), bad.clone()], &chair, "q", 1, RunOptions::new()).await.unwrap();
    assert_eq!(p.output, "merged");
    assert_eq!(p.answers.len(), 1);
    assert_eq!(p.failures.len(), 1, "failures are reported, not fatal while min_answers is met");
    let chair2 = agent(vec![Reply::text("never")]);
    let err = mixture_of_agents(&[named("x", vec![]), named("y", vec![])], &chair2, "q", 1, RunOptions::new()).await.unwrap_err();
    assert!(matches!(err, MultiError::NoAnswers), "{err}");
}

#[tokio::test]
async fn swarm_hands_over_and_reports_the_path() {
    let triage = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::call("transfer_to_billing", json!({"context": "double charge"}))])));
    let billing = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("refunded")])));
    let swarm = Swarm::new(vec![Member::new("triage", "routes", triage), Member::new("billing", "money", billing)]).unwrap();
    let r = swarm.run("charged twice", RunOptions::new()).await.unwrap();
    assert_eq!(r.path, vec!["triage", "billing"]);
    assert_eq!(r.report.text(), Some("refunded"));
    assert!(swarm.agent("billing").unwrap().tools().contains("transfer_to_triage"), "every member gets a transfer tool for every other member");
    assert!(Swarm::new(vec![]).is_err());
}

#[test]
fn bus_blackboard_and_registry() {
    let bus = EventBus::new().history(2);
    for i in 0..3 { bus.publish("t", "me", json!(i)); }
    let all = bus.read("t", 0, 10);
    assert_eq!(all.len(), 2, "history is bounded per topic");
    assert!(all[0].seq < all[1].seq);
    let dm = bus.send_to("a", "b", json!("hi"));
    assert_eq!(dm.topic, "to:b");
    let board = Blackboard::new();
    let v1 = board.set("k", json!(1), "a", None).unwrap();
    assert!(board.set("k", json!(2), "b", Some(v1 + 5)).is_err(), "stale version -> Conflict");
    let v2 = board.set("k", json!(2), "a", Some(v1)).unwrap();
    assert!(v2 > v1);
    assert_eq!(board.get("k").unwrap().author, "a");
    assert!(board.remove("k") && board.get("k").is_none());
    let reg = AgentRegistry::new();
    reg.register("tax", "taxes", ["tax", "finance"], agent(vec![]));
    assert_eq!(reg.with_capability("finance").len(), 1);
    assert!(reg.with_capability("legal").is_empty());
    assert!(reg.as_tool("tax").is_some() && reg.as_tool("ghost").is_none());
    assert!(reg.remove("tax") && reg.get("tax").is_none());
}

#[tokio::test]
async fn collaboration_tools_fix_the_author() {
    let bus = EventBus::new();
    let board = Blackboard::new();
    let tools = collaboration_tools("planner", bus.clone(), board.clone());
    let names: Vec<String> = tools.iter().map(|t| t.spec().name.clone()).collect();
    for n in ["send_message", "read_messages", "board_read", "board_write", "board_keys"] {
        assert!(names.contains(&n.to_string()), "{names:?}");
    }
    let reg = ruxiq_tools::ToolRegistry::new();
    reg.register_all(tools).unwrap();
    let ctx = ruxiq_tools::ToolContext::new("c");
    reg.execute("board_write", json!({"key": "plan", "value": ["a"]}), &ctx).await.unwrap();
    assert_eq!(board.get("plan").unwrap().author, "planner");
}

#[tokio::test]
async fn adaptive_routing_classifies_and_escalates() {
    let rules = RuleClassifier::new();
    let c = rules.classify("What is the capital of France?", &RouteKind::ALL).await.unwrap();
    assert_eq!(c.route, RouteKind::Direct);
    let cheap = agent(vec![Reply::text("Paris.")]);
    let adaptive = AdaptiveAgent::new(Arc::new(RuleClassifier::new())).route(RouteKind::Direct, cheap, Mode::Run);
    let r = adaptive.run("What is the capital of France?", RunOptions::new()).await.unwrap();
    assert_eq!(r.route, RouteKind::Direct);
    assert_eq!(r.text(), Some("Paris."));
    // a failing cheap route escalates to the next defined route
    let failing = agent(vec![]);
    let better = agent(vec![Reply::text("handled by the action route")]);
    let esc = AdaptiveAgent::new(Arc::new(RuleClassifier::new())).route(RouteKind::Direct, failing, Mode::Run).route(RouteKind::Action, better, Mode::Run);
    let r = esc.run("What is the capital of France?", RunOptions::new()).await.unwrap();
    assert_eq!(r.route, RouteKind::Action);
    assert_eq!(r.escalations.len(), 1);
    assert_eq!(esc.available(), vec![RouteKind::Direct, RouteKind::Action]);
}

// ----------------------------------------------------------------------------------------- plan

#[test]
fn plan_analysis_numbers() {
    let plan = Plan::new("g", vec![
        Task::new("a", "A").estimate(1000, 10.0),
        Task::new("b", "B").after(["a"]).estimate(1000, 30.0),
        Task::new("c", "C").after(["a"]).estimate(1000, 5.0),
        Task::new("d", "D").after(["b", "c"]).estimate(1000, 10.0),
    ]);
    plan.validate(10).unwrap();
    assert_eq!(plan.levels(), vec![vec!["a".to_string()], vec!["b".to_string(), "c".to_string()], vec!["d".to_string()]]);
    let (path, secs) = plan.critical_path();
    assert_eq!((path, secs), (vec!["a".to_string(), "b".to_string(), "d".to_string()], 50.0));
    let e = plan.estimate(2, 0.002);
    assert_eq!(e.tokens, 4000);
    assert!((e.cost - 0.008).abs() < 1e-9, "{}", e.cost);
    assert!((e.secs - 50.0).abs() < 1e-9, "parallelism 2 can't beat the critical path: {}", e.secs);
    assert_eq!(plan.downstream_of("b").into_iter().collect::<Vec<_>>(), vec!["b", "d"]);
    assert!(Plan::new("g", vec![Task::new("a", "A").after(["a"])]).validate(10).is_err(), "self dependency");
    assert!(Plan::new("g", vec![Task::new("a", "A"), Task::new("a", "B")]).validate(10).is_err());
    assert!(plan.validate(2).is_err(), "more than max_tasks");
}

#[test]
fn budgets_drop_optional_leaf_tasks_lowest_priority_first() {
    let plan = Plan::new("g", vec![
        Task::new("core", "x").estimate(5000, 30.0),
        Task::new("e1", "x").after(["core"]).estimate(8000, 40.0).optional(1),
        Task::new("e5", "x").after(["core"]).estimate(8000, 40.0).optional(5),
    ]);
    let budget = Budget::new().tokens(15_000);
    assert!(!budget.allows(&plan.estimate(2, 0.0)));
    let fit = plan.fit(&budget, 2).unwrap();
    assert_eq!(fit.dropped, vec!["e1"], "priority 1 (least important) goes first");
    assert!(budget.allows(&fit.estimate));
    let impossible = Budget::new().tokens(100);
    assert!(matches!(plan.fit(&impossible, 2), Err(PlanError::OverBudget(_))), "mandatory work alone exceeds the budget");
    assert_eq!(Task::new("t", "d").optional(99).priority, 10, "priority is clamped to 1..=10");
}

#[tokio::test]
async fn executor_runs_dependencies_first_passes_results_and_reports() {
    let plan = Plan::new("g", vec![Task::new("facts", "collect").assignee("r"), Task::new("draft", "write").after(["facts"]).assignee("w")]);
    let r_llm = Arc::new(ScriptedLlm::new(vec![Reply::text("FACT-42")]));
    let w_llm = Arc::new(ScriptedLlm::new(vec![Reply::text("written")]));
    let exec = Executor::new()
        .worker("r", Arc::new(Agent::builder(r_llm).build().unwrap()))
        .worker("w", Arc::new(Agent::builder(w_llm.clone()).build().unwrap()))
        .synthesizer(agent(vec![Reply::text("final")]));
    let rep = exec.execute(plan, RunOptions::new()).await.unwrap();
    assert!(rep.is_completed());
    assert_eq!(rep.answer.as_deref(), Some("final"));
    assert_eq!(rep.task("facts").unwrap().result.as_deref(), Some("FACT-42"));
    let prompt = &w_llm.prompts()[0];
    assert!(prompt.history.iter().any(|m| m.content.contains("FACT-42")), "a task's prompt contains its dependencies' results");
    // failure skips downstream
    let plan = Plan::new("g", vec![Task::new("a", "x").assignee("bad"), Task::new("b", "y").after(["a"]).assignee("bad")]);
    let exec = Executor::new().worker("bad", agent(vec![]));
    let rep = exec.execute(plan, RunOptions::new()).await.unwrap();
    assert!(matches!(rep.status, ExecutionStatus::Failed { .. }));
    assert!(matches!(rep.task("a").unwrap().status, TaskStatus::Failed { .. }));
    assert!(matches!(rep.task("b").unwrap().status, TaskStatus::Skipped { .. }));
}
