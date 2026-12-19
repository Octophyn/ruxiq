use std::sync::Arc;

use ruxiq_agent::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Debug, Deserialize, JsonSchema, PartialEq)]
struct Answer {
    n: i64,
}

fn agent(replies: Vec<Reply>) -> (Agent, Arc<ScriptedLlm>) {
    let llm = Arc::new(ScriptedLlm::new(replies));
    (Agent::builder(llm.clone()).build().unwrap(), llm)
}

#[tokio::test]
async fn typed_answer_parses_fenced_json() {
    let (a, _) = agent(vec![Reply::text("```json\n{\"n\": 4}\n```")]);
    let r = a
        .run_typed::<Answer>("2+2", RunOptions::default(), 1)
        .await
        .unwrap();
    assert_eq!(r.value, Answer { n: 4 });
}

#[tokio::test]
async fn typed_answer_is_repaired() {
    let (a, llm) = agent(vec![Reply::text("four"), Reply::text("{\"n\": 4}")]);
    let r = a
        .run_typed::<Answer>("2+2", RunOptions::default(), 1)
        .await
        .unwrap();
    assert_eq!(r.value.n, 4);
    assert_eq!(llm.calls(), 2);
}

#[tokio::test]
async fn typed_answer_gives_up_after_repairs() {
    let (a, _) = agent(vec![Reply::text("x"), Reply::text("y")]);
    assert!(
        a.run_typed::<Answer>("q", RunOptions::default(), 1)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn plan_then_execute_each_step() {
    let (a, llm) = agent(vec![
        Reply::text("[\"find it\", \"report it\"]"),
        Reply::text("found"),
        Reply::text("final answer"),
    ]);
    let r = a.run_plan("task", RunOptions::default()).await.unwrap();
    assert_eq!(r.plan, vec!["find it", "report it"]);
    assert_eq!(r.completed_steps, 2);
    assert_eq!(r.report.text(), Some("final answer"));
    assert_eq!(llm.calls(), 3);
}

#[tokio::test]
async fn numbered_plans_are_accepted() {
    let (a, _) = agent(vec![Reply::text("1. first\n2) second")]);
    assert_eq!(a.plan("t").await.unwrap(), vec!["first", "second"]);
}

#[tokio::test]
async fn reflection_revises_until_the_review_passes() {
    let (a, llm) = agent(vec![
        Reply::text("draft"),
        Reply::text("It is too short."),
        Reply::text("better draft"),
        Reply::text("OK"),
    ]);
    let r = a
        .run_reflective("write", RunOptions::default(), 3)
        .await
        .unwrap();
    assert_eq!(r.text(), Some("better draft"));
    assert_eq!(llm.calls(), 4);
}

#[tokio::test]
async fn reflection_stops_at_the_round_limit() {
    let (a, llm) = agent(vec![
        Reply::text("d1"),
        Reply::text("bad"),
        Reply::text("d2"),
    ]);
    let r = a
        .run_reflective("write", RunOptions::default(), 1)
        .await
        .unwrap();
    assert_eq!(r.text(), Some("d2"));
    assert_eq!(llm.calls(), 3);
}

#[tokio::test]
async fn long_conversations_are_summarised_and_rollback_still_works() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::text("first answer"),
        Reply::text("second answer"),
        Reply::text("SUMMARY: user asked a and b"),
        Reply::text("third answer"),
    ]));
    let a = Agent::builder(llm.clone())
        .summarize_over(5)
        .build()
        .unwrap();
    let r = a.run(&"alpha ".repeat(40)).await.unwrap();
    let r = a
        .reply(r.state, "beta", RunOptions::default())
        .await
        .unwrap();
    let r = a
        .reply(r.state, "gamma", RunOptions::default())
        .await
        .unwrap();
    assert_eq!(r.text(), Some("third answer"));
    let sum = r.state.summary.clone().expect("summarised");
    assert!(sum.text.contains("SUMMARY"));
    let last = llm.prompts().pop().unwrap();
    assert!(last.prompt_config.system_prompt.contains("SUMMARY"));
    assert!(last.history.len() < r.state.messages.len());
    // rewinding before the summarised region drops the summary
    let mut st = r.state;
    st.rollback_to(0).unwrap();
    assert!(st.summary.is_none());
}

#[tokio::test]
async fn reviews_are_counted_in_the_runs_usage() {
    let (a, _) = agent(vec![
        Reply::text("draft").with_usage(10, 1),
        Reply::text("It is too short.").with_usage(100, 10),
        Reply::text("better draft").with_usage(20, 2),
        Reply::text("OK").with_usage(200, 20),
    ]);
    let r = a
        .run_reflective("write", RunOptions::default(), 3)
        .await
        .unwrap();
    assert_eq!(r.usage.total_tokens, 11 + 110 + 22 + 220, "{:?}", r.usage);
    assert_eq!(r.state.usage.total_tokens, r.usage.total_tokens);
}
