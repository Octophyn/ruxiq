use std::collections::BTreeSet;
use std::sync::Arc;

use ruxiq_agent::Agent;
use ruxiq_plan::*;
use ruxiq_testkit::{Reply, ScriptedLlm};

fn t(id: &str) -> Task {
    Task::new(id, format!("do {id}"))
}

fn agent(replies: Vec<Reply>) -> (Arc<ScriptedLlm>, Arc<Agent>) {
    let llm = Arc::new(ScriptedLlm::new(replies));
    (llm.clone(), Arc::new(Agent::builder(llm).build().unwrap()))
}

// ---- plans

#[test]
fn bad_plans_are_rejected_with_the_reason() {
    let none = BTreeSet::new();
    let err = |p: Plan| p.validate_with(5, &none).unwrap_err().to_string();
    assert!(err(Plan::new("g", vec![])).contains("no tasks"));
    assert!(err(Plan::new("g", vec![t("a"), t("a")])).contains("used twice"));
    assert!(err(Plan::new("g", vec![t("a").after(["ghost"])])).contains("unknown task `ghost`"));
    assert!(
        err(Plan::new(
            "g",
            vec![t("a").after(["b"]), t("b").after(["a"])]
        ))
        .contains("cycle")
    );
    assert!(err(Plan::new("g", vec![t("a").after(["a"])])).contains("itself"));
    assert!(
        err(Plan::new(
            "g",
            (0..6).map(|i| t(&format!("t{i}"))).collect()
        ))
        .contains("limit is 5")
    );
    assert!(err(Plan::new("g", vec![Task::new("a", "  ")])).contains("no description"));
    // finished work can be depended on, but not redone under the same id
    let done = BTreeSet::from(["old".to_string()]);
    assert!(
        Plan::new("g", vec![t("new").after(["old"])])
            .validate_with(5, &done)
            .is_ok()
    );
    assert!(
        Plan::new("g", vec![t("old")])
            .validate_with(5, &done)
            .is_err()
    );
}

fn diamond() -> Plan {
    Plan::new(
        "g",
        vec![
            t("fetch").estimate(1000, 10.0),
            t("analyse_a").after(["fetch"]).estimate(3000, 30.0),
            t("analyse_b").after(["fetch"]).estimate(2000, 20.0),
            t("report")
                .after(["analyse_a", "analyse_b"])
                .estimate(1000, 10.0),
        ],
    )
}

#[test]
fn a_plan_shows_what_can_run_in_parallel_and_how_long_it_must_take() {
    let p = diamond();
    assert_eq!(p.order(), vec!["fetch", "analyse_a", "analyse_b", "report"]);
    assert_eq!(
        p.levels(),
        vec![
            vec!["fetch".to_string()],
            vec!["analyse_a".into(), "analyse_b".into()],
            vec!["report".into()]
        ]
    );
    let (path, secs) = p.critical_path();
    assert_eq!(
        (path, secs),
        (
            vec!["fetch".to_string(), "analyse_a".into(), "report".into()],
            50.0
        )
    );
    // two lanes: the analyses overlap; one lane: everything is serial
    let two = p.estimate(2, 0.002);
    assert_eq!((two.tokens, two.secs), (7000, 50.0));
    assert!((two.cost - 0.014).abs() < 1e-9);
    assert_eq!(p.estimate(1, 0.0).secs, 70.0);
}

#[test]
fn budgets_drop_the_least_important_optional_work_first() {
    let p = Plan::new(
        "g",
        vec![
            t("core").estimate(4000, 40.0),
            t("polish").after(["core"]).optional(2).estimate(3000, 30.0),
            t("extras").after(["core"]).optional(6).estimate(3000, 30.0),
            t("extras_detail")
                .after(["extras"])
                .optional(6)
                .estimate(2000, 20.0),
        ],
    );
    // room for the core plus one more block of optional work
    let fit = p.fit(&Budget::new().tokens(7500), 2).unwrap();
    assert_eq!(
        fit.dropped,
        vec!["polish", "extras_detail"],
        "the least important goes first, then the leaf of what remains"
    );
    assert!(fit.plan.task("extras").is_some() && fit.estimate.tokens == 7000);
    // tighter: everything optional goes, leaves before the tasks they build on
    let fit = p.fit(&Budget::new().tokens(5000), 2).unwrap();
    assert_eq!(fit.plan.tasks.len(), 1);
    assert!(
        fit.dropped.contains(&"extras".to_string())
            && fit.dropped.contains(&"extras_detail".to_string())
    );
    // the required work alone does not fit
    assert!(matches!(
        p.fit(&Budget::new().tokens(1000), 2),
        Err(PlanError::OverBudget(_))
    ));
    // no limits: nothing changes
    assert_eq!(p.fit(&Budget::new(), 2).unwrap().plan, p);
    // time and cost limits count too
    assert_eq!(
        p.fit(&Budget::new().secs(45.0), 2)
            .unwrap()
            .plan
            .tasks
            .len(),
        1
    );
    assert_eq!(
        p.fit(&Budget::new().cost(0.01, 0.001), 2)
            .unwrap()
            .plan
            .tasks
            .len(),
        3,
        "cost 0.01 buys 10k tokens: only polish has to go"
    );
}

#[test]
fn a_required_task_keeps_the_optional_task_it_needs() {
    let p = Plan::new(
        "g",
        vec![
            t("a").optional(1).estimate(5000, 10.0),
            t("b").after(["a"]).estimate(5000, 10.0),
        ],
    );
    assert!(
        matches!(
            p.fit(&Budget::new().tokens(6000), 1),
            Err(PlanError::OverBudget(_))
        ),
        "b needs a, so a cannot be dropped"
    );
}

// ---- planning with a model

fn tasks_json(tasks: &str) -> Reply {
    Reply::text(format!(
        "Here is the plan:\n```json\n{{\"tasks\": {tasks}}}\n```"
    ))
}

#[tokio::test]
async fn a_model_plans_and_the_prompt_lists_the_workers() {
    let llm = Arc::new(ScriptedLlm::new(vec![tasks_json(
        r#"[
        {"id": "r", "description": "research the topic", "assignee": "researcher", "est_tokens": 3000},
        {"id": "w", "description": "write it up", "depends_on": ["r"], "assignee": "writer", "optional": true, "priority": 3}
    ]"#,
    )]));
    let planner = LlmPlanner::new(llm.clone())
        .assignee("researcher", "finds facts")
        .assignee("writer", "writes prose");
    let plan = planner.plan("explain tides").await.unwrap();
    assert_eq!(plan.tasks.len(), 2);
    assert_eq!(plan.tasks[0].est_tokens, 3000);
    assert_eq!(
        plan.tasks[0].est_secs, 20.0,
        "missing estimates get defaults"
    );
    assert!(plan.tasks[1].optional && plan.tasks[1].priority == 3);
    let system = &llm.prompts()[0].prompt_config.system_prompt;
    assert!(
        system.contains("researcher: finds facts") && system.contains("writer: writes prose"),
        "{system}"
    );
}

#[tokio::test]
async fn an_invalid_plan_is_sent_back_once_with_the_reason() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        tasks_json(
            r#"[{"id": "a", "description": "x", "depends_on": ["b"]}, {"id": "b", "description": "y", "depends_on": ["a"]}]"#,
        ),
        tasks_json(
            r#"[{"id": "a", "description": "x"}, {"id": "b", "description": "y", "depends_on": ["a"]}]"#,
        ),
    ]));
    let plan = LlmPlanner::new(llm.clone()).plan("g").await.unwrap();
    assert_eq!(plan.order(), vec!["a", "b"]);
    let feedback = llm.prompts()[1].history.last().unwrap().content.clone();
    assert!(feedback.contains("cycle"), "{feedback}");

    // an unknown worker is also caught
    let llm = Arc::new(ScriptedLlm::new(vec![
        tasks_json(r#"[{"id": "a", "description": "x", "assignee": "nobody"}]"#),
        tasks_json(r#"[{"id": "a", "description": "x", "assignee": "dba"}]"#),
    ]));
    let plan = LlmPlanner::new(llm.clone())
        .assignee("dba", "databases")
        .plan("g")
        .await
        .unwrap();
    assert_eq!(plan.tasks[0].assignee.as_deref(), Some("dba"));
    assert!(
        llm.prompts()[1]
            .history
            .last()
            .unwrap()
            .content
            .contains("unknown worker `nobody`")
    );

    // it gives up after the allowed repairs
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::text("no idea"),
        Reply::text("still no idea"),
    ]));
    assert!(matches!(
        LlmPlanner::new(llm).plan("g").await,
        Err(PlanError::Planner(_))
    ));
}

#[tokio::test]
async fn complex_tasks_are_broken_down_into_subplans() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        tasks_json(
            r#"[{"id": "a", "description": "gather"}, {"id": "b", "description": "build the thing", "depends_on": ["a"], "complex": true}, {"id": "c", "description": "ship", "depends_on": ["b"]}]"#,
        ),
        tasks_json(
            r#"[{"id": "x", "description": "design"}, {"id": "y", "description": "implement", "depends_on": ["x"]}]"#,
        ),
    ]));
    let plan = LlmPlanner::new(llm)
        .hierarchical(1)
        .plan("g")
        .await
        .unwrap();
    let ids: Vec<_> = plan.tasks.iter().map(|t| t.id.as_str()).collect();
    assert_eq!(ids, vec!["a", "b.x", "b.y", "c"]);
    assert_eq!(
        plan.task("b.x").unwrap().depends_on,
        vec!["a"],
        "the first subtask inherits the parent's dependencies"
    );
    assert_eq!(plan.task("b.y").unwrap().depends_on, vec!["b.x"]);
    assert_eq!(
        plan.task("c").unwrap().depends_on,
        vec!["b.y"],
        "what needed the parent now needs its last subtask"
    );
    assert!(plan.tasks.iter().all(|t| !t.complex));
}

// ---- executing

#[tokio::test]
async fn independent_tasks_run_together_and_results_flow_to_dependents() {
    let (_, fetcher) = agent(vec![Reply::text("raw data").with_usage(100, 10)]);
    let (a_llm, a) = agent(vec![Reply::text("finding A").with_usage(100, 10)]);
    let (b_llm, b) = agent(vec![Reply::text("finding B").with_usage(100, 10)]);
    let (rep_llm, reporter) = agent(vec![Reply::text("the report").with_usage(100, 10)]);
    let (syn_llm, synth) = agent(vec![Reply::text("FINAL ANSWER")]);
    let plan = Plan::new(
        "analyse the data",
        vec![
            t("fetch").assignee("fetcher"),
            t("a").after(["fetch"]).assignee("analyst_a"),
            t("b").after(["fetch"]).assignee("analyst_b"),
            t("report").after(["a", "b"]).assignee("reporter"),
        ],
    );
    let exec = Executor::new()
        .worker("fetcher", fetcher)
        .worker("analyst_a", a)
        .worker("analyst_b", b)
        .worker("reporter", reporter)
        .synthesizer(synth);
    let r = exec.execute(plan, Default::default()).await.unwrap();
    assert!(r.is_completed(), "{:?}", r.status);
    assert_eq!(r.answer.as_deref(), Some("FINAL ANSWER"));
    assert_eq!(
        r.tokens,
        4 * 110 + 15,
        "four tasks of 110 tokens plus the synthesizer"
    );
    // each task saw the goal, its own job and exactly its dependencies' results
    let seen = |llm: &Arc<ScriptedLlm>| llm.prompts()[0].history[0].content.clone();
    assert!(
        seen(&a_llm).contains("Overall goal: analyse the data")
            && seen(&a_llm).contains("[fetch] raw data")
    );
    let rep = seen(&rep_llm);
    assert!(
        rep.contains("[a] finding A") && rep.contains("[b] finding B") && !rep.contains("raw data"),
        "{rep}"
    );
    assert!(seen(&b_llm).contains("do b"));
    assert!(
        syn_llm.prompts()[0].history[0]
            .content
            .contains("the report")
    );
    assert!(
        r.task("fetch").unwrap().tokens == 110 && r.task("report").unwrap().assignee == "reporter"
    );
}

struct Replanner(Vec<Task>, std::sync::Mutex<Vec<ReplanInput>>);

#[async_trait::async_trait]
impl Planner for Replanner {
    async fn plan(&self, _: &str) -> ruxiq_plan::Result<Plan> {
        Err(PlanError::Planner("unused".into()))
    }
    async fn replan(&self, input: &ReplanInput) -> ruxiq_plan::Result<Vec<Task>> {
        self.1.lock().unwrap().push(input.clone());
        Ok(self.0.clone())
    }
}

#[tokio::test]
async fn a_failed_task_triggers_a_revised_plan_that_keeps_finished_work() {
    // the worker's model fails on its second job, then recovers for the replacement
    let llm = Arc::new(
        ScriptedLlm::new(vec![Reply::text("step one done")])
            .then_fail("backend down")
            .then(Reply::text("alternative done"))
            .then(Reply::text("last step done")),
    );
    // no agent-level retry, so the failure reaches the executor
    let worker = Arc::new(
        Agent::builder(llm.clone())
            .configure(|c| c.model_retries = 0)
            .build()
            .unwrap(),
    );
    let plan = Plan::new(
        "goal",
        vec![t("one"), t("two").after(["one"]), t("three").after(["two"])],
    );
    let replanner = Arc::new(Replanner(
        vec![
            Task::new("two_alt", "do it another way").after(["one"]),
            Task::new("three_alt", "finish").after(["two_alt"]),
        ],
        Default::default(),
    ));
    let exec = Executor::new()
        .worker("w", worker)
        .planner(replanner.clone());
    let r = exec.execute(plan, Default::default()).await.unwrap();
    assert!(r.is_completed(), "{:?}", r.status);
    assert_eq!(r.replans, 1);
    let ids: Vec<(&str, bool)> = r
        .tasks
        .iter()
        .map(|x| (x.id.as_str(), x.status == TaskStatus::Done))
        .collect();
    assert_eq!(
        ids,
        vec![
            ("one", true),
            ("two", false),
            ("three", false),
            ("two_alt", true),
            ("three_alt", true)
        ]
    );
    assert!(
        matches!(&r.task("three").unwrap().status, TaskStatus::Skipped { reason } if reason.contains("revised"))
    );
    let input = replanner.1.lock().unwrap()[0].clone();
    assert_eq!(input.failed.id, "two");
    assert!(
        input.error.contains("did not finish") || input.error.contains("backend"),
        "{}",
        input.error
    );
    assert_eq!(
        input.completed,
        vec![(
            "one".to_string(),
            "do one".to_string(),
            "step one done".to_string()
        )]
    );
    assert_eq!(
        input
            .remaining
            .iter()
            .map(|t| t.id.as_str())
            .collect::<Vec<_>>(),
        vec!["three"]
    );
    assert_eq!(r.answer.as_deref(), Some("last step done"));
}

#[tokio::test]
async fn without_a_planner_or_after_too_many_revisions_the_run_fails_and_says_why() {
    let (_, broken) = agent(vec![]);
    let plan = Plan::new("goal", vec![t("a"), t("b").after(["a"])]);
    let r = Executor::new()
        .worker("w", broken)
        .execute(plan.clone(), Default::default())
        .await
        .unwrap();
    assert!(
        matches!(&r.status, ExecutionStatus::Failed { reason } if reason.contains("task `a` failed"))
    );
    assert!(
        matches!(&r.task("b").unwrap().status, TaskStatus::Skipped { reason } if reason.contains("`a` failed"))
    );
    assert!(r.answer.is_none());

    // a planner that keeps proposing work that keeps failing is stopped
    let (_, broken) = agent(vec![]);
    let again = Arc::new(Replanner(
        vec![Task::new("retry", "again")],
        Default::default(),
    ));
    let r = Executor::new()
        .worker("w", broken)
        .planner(again)
        .max_replans(1)
        .execute(plan, Default::default())
        .await
        .unwrap();
    assert!(matches!(r.status, ExecutionStatus::Failed { .. }));
    assert_eq!(r.replans, 1);
}

#[tokio::test]
async fn optional_tasks_may_fail_without_failing_the_plan() {
    let (_, good) = agent(vec![Reply::text("core result")]);
    let (_, bad) = agent(vec![]);
    let plan = Plan::new(
        "goal",
        vec![
            t("core").assignee("good"),
            t("extra").assignee("bad").optional(3),
            t("extra_more")
                .after(["extra"])
                .assignee("good")
                .optional(3),
        ],
    );
    let r = Executor::new()
        .worker("good", good)
        .worker("bad", bad)
        .execute(plan, Default::default())
        .await
        .unwrap();
    assert!(r.is_completed(), "{:?}", r.status);
    assert!(matches!(
        r.task("extra").unwrap().status,
        TaskStatus::Failed { .. }
    ));
    assert!(
        matches!(&r.task("extra_more").unwrap().status, TaskStatus::Skipped { reason } if reason.contains("optional task `extra` failed"))
    );
    assert_eq!(r.answer.as_deref(), Some("core result"));
}

#[tokio::test]
async fn budgets_drop_optional_work_up_front_and_stop_the_run_when_exhausted() {
    let (_, w) = agent(vec![Reply::text("core").with_usage(3000, 1000)]);
    let plan = Plan::new(
        "goal",
        vec![
            t("core").estimate(4000, 10.0),
            t("nice").optional(2).estimate(5000, 10.0),
        ],
    );
    let r = Executor::new()
        .worker("w", w)
        .budget(Budget::new().tokens(6000))
        .execute(plan, Default::default())
        .await
        .unwrap();
    assert_eq!(r.dropped, vec!["nice"]);
    assert!(r.is_completed() && r.tasks.len() == 1);

    // the estimate said fine but the first task used far more than expected
    let (_, w) = agent(vec![
        Reply::text("hungry").with_usage(9000, 1000),
        Reply::text("never runs"),
    ]);
    let plan = Plan::new(
        "goal",
        vec![
            t("first").estimate(1000, 10.0),
            t("second").after(["first"]).estimate(1000, 10.0),
        ],
    );
    let r = Executor::new()
        .worker("w", w)
        .budget(Budget::new().tokens(5000))
        .execute(plan, Default::default())
        .await
        .unwrap();
    assert!(
        matches!(&r.status, ExecutionStatus::BudgetExceeded { reason } if reason.contains("token budget")),
        "{:?}",
        r.status
    );
    assert!(r.task("first").is_some() && r.task("second").is_none());
    assert!(r.answer.is_none());
}

#[tokio::test]
async fn setup_mistakes_are_reported_before_anything_runs() {
    let (llm, w) = agent(vec![Reply::text("x")]);
    assert!(matches!(
        Executor::new()
            .execute(Plan::new("g", vec![t("a")]), Default::default())
            .await,
        Err(PlanError::Setup(_))
    ));
    let err = Executor::new()
        .worker("w", w.clone())
        .execute(
            Plan::new("g", vec![t("a").assignee("ghost")]),
            Default::default(),
        )
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("no worker called `ghost`"),
        "{err}"
    );
    assert!(
        Executor::new()
            .worker("w", w)
            .execute(
                Plan::new("g", vec![t("a").after(["b"])]),
                Default::default()
            )
            .await
            .is_err()
    );
    assert_eq!(llm.calls(), 0);
}

#[tokio::test]
async fn a_goal_can_be_planned_and_executed_in_one_call() {
    let planner_llm = Arc::new(ScriptedLlm::new(vec![tasks_json(
        r#"[{"id": "a", "description": "look it up"}, {"id": "b", "description": "summarise", "depends_on": ["a"]}]"#,
    )]));
    let planner = LlmPlanner::new(planner_llm);
    let (_, w) = agent(vec![Reply::text("found it"), Reply::text("short summary")]);
    let r = Executor::new()
        .worker("w", w)
        .run_goal("tell me about X", &planner)
        .await
        .unwrap();
    assert!(r.is_completed());
    assert_eq!(r.answer.as_deref(), Some("short summary"));
    assert_eq!(r.goal, "tell me about X");
}

#[tokio::test]
async fn cancelling_stops_the_plan_without_replanning() {
    let control = ruxiq_agent::RunControl::new();
    let c = control.clone();
    // the first task's worker cancels the whole run (as a person pressing stop would)
    let stop = Arc::new(ruxiq_tools::FnTool::new(
        "stop_everything",
        "Stops the run.",
        move |_: ruxiq_tools::NoArgs| {
            let c = c.clone();
            async move {
                c.cancel();
                Ok::<_, ruxiq_tools::ToolError>("stopping".to_string())
            }
        },
    ));
    let worker = Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(vec![
            Reply::call("stop_everything", serde_json::json!({})),
            Reply::text("never"),
        ])))
        .tool(stop)
        .configure(|cfg| cfg.model_retries = 0)
        .build()
        .unwrap(),
    );
    let replanner = Arc::new(Replanner(vec![t("other")], Default::default()));
    let r = Executor::new()
        .worker("w", worker)
        .planner(replanner.clone())
        .execute(
            Plan::new("goal", vec![t("a"), t("b").after(["a"])]),
            ruxiq_agent::RunOptions::new().control(control),
        )
        .await
        .unwrap();
    assert_eq!(r.status, ExecutionStatus::Cancelled);
    assert_eq!(r.replans, 0, "no replanning after a cancel");
    assert!(replanner.1.lock().unwrap().is_empty());
    assert!(
        matches!(&r.task("b").unwrap().status, TaskStatus::Skipped { reason } if reason.contains("cancelled"))
    );
    assert!(r.answer.is_none());
}

#[tokio::test]
async fn optional_work_dropped_from_a_revised_plan_is_listed() {
    let llm = Arc::new(
        ScriptedLlm::new(vec![])
            .then_fail("down")
            .then(Reply::text("b2 done"))
            .then(Reply::text("answer")),
    );
    let worker = Arc::new(
        Agent::builder(llm)
            .configure(|cfg| cfg.model_retries = 0)
            .build()
            .unwrap(),
    );
    let replanner = Arc::new(Replanner(
        vec![
            Task::new("b2", "required").estimate(100, 1.0),
            Task::new("polish", "nice to have")
                .estimate(50_000, 1.0)
                .optional(1),
        ],
        Default::default(),
    ));
    let r = Executor::new()
        .worker("w", worker)
        .planner(replanner)
        .budget(Budget::new().tokens(1_000))
        .execute(
            Plan::new("goal", vec![t("b").estimate(100, 1.0)]),
            Default::default(),
        )
        .await
        .unwrap();
    assert!(r.is_completed(), "{:?}", r.status);
    assert_eq!(r.dropped, vec!["polish".to_string()]);
}

#[test]
fn work_that_fits_after_all_is_put_back() {
    // required 1 000; a cheap low-priority extra (500) and an expensive higher-priority one (5 000); budget 2 000
    let plan = Plan::new(
        "goal",
        vec![
            t("core").estimate(1_000, 1.0),
            t("tweet").after(["core"]).estimate(500, 1.0).optional(1),
            t("blog").after(["core"]).estimate(5_000, 1.0).optional(5),
        ],
    );
    let fit = plan.fit(&Budget::new().tokens(2_000), 1).unwrap();
    assert_eq!(
        fit.dropped,
        ["blog"],
        "dropping the tweet first was not needed once the blog went"
    );
    assert!(fit.plan.task("tweet").is_some());
    assert_eq!(fit.estimate.tokens, 1_500);
}
