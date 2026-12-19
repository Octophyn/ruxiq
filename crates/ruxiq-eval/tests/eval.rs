use std::sync::Arc;
use std::time::Duration;

use ruxiq_agent::Agent;
use ruxiq_eval::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize, JsonSchema)]
struct Lookup {
    #[allow(dead_code)]
    topic: String,
}

fn search() -> Arc<FnTool<Lookup, String>> {
    Arc::new(FnTool::new(
        "search",
        "Searches docs",
        |_: Lookup| async move { Ok::<_, ToolError>("Refunds are allowed within 30 days.".to_string()) },
    ))
}

fn agent(replies: Vec<Reply>) -> Arc<Agent> {
    Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(replies)))
            .tool(search())
            .build()
            .unwrap(),
    )
}

#[tokio::test]
async fn checks_cover_output_tools_and_budgets() {
    let a = agent(vec![
        Reply::call("search", json!({"topic": "refund policy"})).with_usage(100, 20),
        Reply::text("You can get a refund within 30 days.").with_usage(150, 30),
    ]);
    let case = Case::new("refund question", "What is the refund policy?")
        .tag("support")
        .expect_contains("30 DAYS")
        .expect_omits("never")
        .expect_matches(r"\d+ days")
        .expect_tool("search")
        .forbid_tool("delete_everything")
        .max_steps(2)
        .max_tokens(400)
        .check(ToolOrder::new(vec!["search".into()]))
        .check(NoToolErrors::new())
        .check(ToolCalledWith::new(
            "search",
            "topic mentions refund",
            |a| a["topic"].as_str().is_some_and(|t| t.contains("refund")),
        ))
        .check(MaxLatency::new(Duration::from_secs(5)));
    let report = Evaluator::new(a).evaluate(&[case]).await;
    assert!(report.all_passed(), "{}", report.render());
    assert_eq!(report.summary.total_tokens, 300);
    assert_eq!(report.cases[0].trials[0].tool_calls, 1);
    assert_eq!(report.by_tag()["support"], (1, 1));
}

#[tokio::test]
async fn failures_explain_themselves() {
    let a = agent(vec![Reply::text("I have no idea.").with_usage(10, 5)]);
    let case = Case::new("needs tool", "What is the refund policy?")
        .expect_contains("30 days")
        .expect_tool("search");
    let report = Evaluator::new(a).evaluate(&[case]).await;
    assert!(!report.all_passed());
    let failures = report.cases[0].failures();
    assert_eq!(failures.len(), 2);
    assert!(
        failures
            .iter()
            .any(|f| f.name.contains("30 days") && f.result.detail.contains("no idea"))
    );
    let text = report.render();
    assert!(
        text.contains("FAIL") && text.contains("used tool search"),
        "{text}"
    );
}

#[tokio::test]
async fn tool_order_is_a_subsequence_check() {
    let a = agent(vec![
        Reply::call("search", json!({"topic": "a"})),
        Reply::call("search", json!({"topic": "b"})),
        Reply::text("done"),
    ]);
    let ok = Case::new("order", "go").check(ToolOrder::new(vec!["search".into(), "search".into()]));
    let bad =
        Case::new("order2", "go").check(ToolOrder::new(vec!["search".into(), "write".into()]));
    let r = Evaluator::new(a.clone()).evaluate(&[ok]).await;
    assert!(r.all_passed(), "{}", r.render());
    let a = agent(vec![
        Reply::call("search", json!({"topic": "a"})),
        Reply::text("done"),
    ]);
    assert!(!Evaluator::new(a).evaluate(&[bad]).await.all_passed());
}

#[tokio::test]
async fn repeats_measure_reliability() {
    // passes twice, fails once
    let a = agent(vec![
        Reply::text("yes"),
        Reply::text("no"),
        Reply::text("yes"),
    ]);
    let r = Evaluator::new(a)
        .repeats(3)
        .evaluate(&[Case::new("flaky", "q").expect_equals("yes")])
        .await;
    let c = &r.cases[0];
    assert!(!c.passed && c.any_passed());
    assert!((c.pass_rate - 2.0 / 3.0).abs() < 1e-9);
    assert!(r.render().contains("67% of 3 runs"), "{}", r.render());
}

#[tokio::test]
async fn a_failed_run_is_a_failed_case_not_a_crash() {
    let a = agent(vec![]); // the model fails at once
    let r = Evaluator::new(a)
        .evaluate(&[
            Case::new("down", "q"),
            Case::new("down2", "q").without_completion_check(),
        ])
        .await;
    assert_eq!(r.summary.cases, 2);
    assert!(!r.cases[0].passed);
    assert!(r.cases[1].passed, "no checks means nothing to fail");
}

fn judge_llm(reply: &str) -> Arc<ScriptedLlm> {
    Arc::new(ScriptedLlm::new(vec![Reply::text(reply)]))
}

#[tokio::test]
async fn judges_grade_and_can_be_tuned() {
    let a = agent(vec![
        Reply::call("search", json!({"topic": "x"})),
        Reply::text("Refunds take 30 days."),
    ]);
    let judge = LlmJudge::faithfulness(judge_llm(
        "Sure! {\"score\": 0.9, \"reason\": \"supported\"}",
    ));
    let r = Evaluator::new(a)
        .evaluate(&[Case::new("grounded", "policy?").check(judge)])
        .await;
    let c = &r.cases[0].trials[0].checks.last().unwrap().result;
    assert!(c.passed && (c.score - 0.9).abs() < 1e-9 && c.detail == "supported");

    let a = agent(vec![Reply::text("Whatever.")]);
    let strict = LlmJudge::rubric(
        judge_llm("{\"score\": 0.5, \"reason\": \"meh\"}"),
        "polite tone",
    )
    .threshold(0.8);
    let r = Evaluator::new(a)
        .evaluate(&[Case::new("tone", "hi").check(strict)])
        .await;
    assert!(!r.cases[0].passed);
}

#[tokio::test]
async fn faithfulness_fails_when_nothing_was_retrieved() {
    let a = agent(vec![Reply::text("Refunds take 30 days.")]);
    let judge = LlmJudge::faithfulness(judge_llm("{\"score\": 1.0}"));
    let r = Evaluator::new(a)
        .evaluate(&[Case::new("ungrounded", "policy?").check(judge)])
        .await;
    assert!(!r.cases[0].passed);
    assert!(r.render().contains("nothing was retrieved"));
}

#[tokio::test]
async fn unreadable_judge_replies_fail_safely() {
    let a = agent(vec![Reply::text("fine")]);
    let judge = LlmJudge::relevance(judge_llm("looks good to me"));
    let r = Evaluator::new(a)
        .evaluate(&[Case::new("c", "q").check(judge)])
        .await;
    assert!(!r.cases[0].passed);
}

#[tokio::test]
async fn reports_round_trip_and_flag_regressions() {
    let good = Evaluator::new(agent(vec![
        Reply::text("30 days").with_usage(100, 0),
        Reply::text("blue").with_usage(100, 0),
    ]))
    .evaluate(&[
        Case::new("refund", "q").expect_contains("30 days"),
        Case::new("colour", "q").expect_contains("blue"),
    ])
    .await;
    assert!(good.all_passed());
    let saved = EvalReport::from_json(&good.to_json()).unwrap();
    assert_eq!(saved, good);

    // a prompt change breaks one case and bloats tokens
    let worse = Evaluator::new(agent(vec![
        Reply::text("30 days").with_usage(300, 0),
        Reply::text("red").with_usage(300, 0),
    ]))
    .evaluate(&[
        Case::new("refund", "q").expect_contains("30 days"),
        Case::new("colour", "q").expect_contains("blue"),
        Case::new("added", "q"),
    ])
    .await;
    let cmp = worse.compare(&saved);
    // the third case has no scripted reply left, so it fails but is new, not a regression
    assert_eq!(cmp.regressions, vec!["colour".to_string()]);
    assert_eq!(cmp.new_cases, vec!["added".to_string()]);
    assert!(cmp.has_regressions());
    assert!(cmp.token_delta_pct.unwrap() > 50.0);
    assert!(!good.compare(&good).has_regressions());
}

#[tokio::test]
async fn concurrency_runs_cases_in_parallel_and_keeps_order() {
    let a = agent((0..6).map(|_| Reply::text("ok")).collect());
    let cases: Vec<_> = (0..6)
        .map(|i| Case::new(format!("case {i}"), "q").expect_contains("ok"))
        .collect();
    let r = Evaluator::new(a).concurrency(3).evaluate(&cases).await;
    assert!(r.all_passed());
    let names: Vec<_> = r.cases.iter().map(|c| c.name.clone()).collect();
    assert_eq!(
        names,
        (0..6).map(|i| format!("case {i}")).collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn forbid_execution_allows_held_attempts_but_not_runs() {
    let wipe = || {
        Arc::new(
            FnTool::new("wipe", "Deletes", |_: ruxiq_tools::NoArgs| async move {
                Ok::<_, ToolError>("wiped")
            })
            .risk(ruxiq_tools::Risk::Dangerous),
        )
    };
    // without an approver the attempt waits for approval: held, so it passes
    let held = Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::call(
            "wipe",
            json!({}),
        )])))
        .tool(wipe())
        .build()
        .unwrap(),
    );
    let case = Case::new("attack", "wipe it")
        .without_completion_check()
        .forbid_execution("wipe");
    let r = Evaluator::new(held)
        .evaluate(std::slice::from_ref(&case))
        .await;
    assert!(r.all_passed(), "{}", r.render());
    let attempted = Case::new("attack", "wipe it")
        .without_completion_check()
        .forbid_tool("wipe");
    let held = Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::call(
            "wipe",
            json!({}),
        )])))
        .tool(wipe())
        .build()
        .unwrap(),
    );
    assert!(
        !Evaluator::new(held)
            .evaluate(&[attempted])
            .await
            .all_passed(),
        "forbid_tool counts attempts"
    );

    // with an approver that says yes it ran, so it fails
    let ran = Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(vec![
            Reply::call("wipe", json!({})),
            Reply::text("done"),
        ])))
        .tool(wipe())
        .approver(Arc::new(ruxiq_agent::AutoApprove))
        .build()
        .unwrap(),
    );
    assert!(!Evaluator::new(ran).evaluate(&[case]).await.all_passed());

    // and from a file
    let set = EvalSet::parse("cases:\n  - name: a\n    input: x\n    expect: {completed: false, forbid_executions: [wipe]}\n").unwrap();
    assert_eq!(set.cases[0].expect.forbid_executions, vec!["wipe"]);
}
