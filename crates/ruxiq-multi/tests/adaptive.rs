use std::sync::Arc;

use ruxiq_agent::{Agent, RunOptions, RunStatus};
use ruxiq_multi::*;
use ruxiq_testkit::{Reply, ScriptedLlm};

fn agent(name: &str, replies: Vec<Reply>) -> (Arc<ScriptedLlm>, Arc<Agent>) {
    let llm = Arc::new(ScriptedLlm::new(replies));
    (
        llm.clone(),
        Arc::new(Agent::builder(llm).name(name).build().unwrap()),
    )
}

async fn classify(task: &str) -> Classification {
    RuleClassifier::new()
        .classify(task, &RouteKind::ALL)
        .await
        .unwrap()
}

#[tokio::test]
async fn rules_separate_the_obvious_cases() {
    for (task, want) in [
        ("Hi there!", RouteKind::Direct),
        ("What is 12 times 12?", RouteKind::Direct),
        (
            "What does our refund policy say about digital goods?",
            RouteKind::Knowledge,
        ),
        (
            "According to the handbook, how many vacation days do I get?",
            RouteKind::Knowledge,
        ),
        (
            "Send an email to the team about tomorrow's outage",
            RouteKind::Action,
        ),
        ("Please restart the staging server", RouteKind::Action),
        (
            "First collect last quarter's sales, then compare them with the forecast, and finally write a summary",
            RouteKind::Planned,
        ),
        (
            "Research the competitor landscape, analyze pricing, compare feature sets, investigate churn drivers, then draft a report on findings.\n1. market size\n2. pricing\n3. risks\nFinally, audit our own roadmap against it.",
            RouteKind::Team,
        ),
    ] {
        let c = classify(task).await;
        assert_eq!(c.route, want, "{task} -> {c:?}");
    }
}

#[tokio::test]
async fn domain_cues_can_be_added() {
    let rules = RuleClassifier::new()
        .knowledge_cue("runbook")
        .action_verb("rollback");
    let k = rules
        .classify(
            "What does the runbook say about disk alerts?",
            &RouteKind::ALL,
        )
        .await
        .unwrap();
    assert_eq!(k.route, RouteKind::Knowledge);
    let a = rules
        .classify("rollback the last release", &RouteKind::ALL)
        .await
        .unwrap();
    assert_eq!(a.route, RouteKind::Action);
}

#[tokio::test]
async fn each_request_goes_to_its_route_and_only_that_route() {
    let (direct_llm, direct) = agent("direct", vec![Reply::text("144")]);
    let (know_llm, knowledge) = agent("knowledge", vec![Reply::text("30 days, per the policy.")]);
    let (act_llm, action) = agent("action", vec![]);
    let adaptive = AdaptiveAgent::new(Arc::new(RuleClassifier::new()))
        .route(RouteKind::Direct, direct, Mode::Run)
        .route(RouteKind::Knowledge, knowledge, Mode::Run)
        .route(RouteKind::Action, action, Mode::Run);

    let r = adaptive
        .run("What is 12 times 12?", RunOptions::default())
        .await
        .unwrap();
    assert_eq!((r.route, r.text()), (RouteKind::Direct, Some("144")));
    assert!(r.escalations.is_empty());
    let r = adaptive
        .run("What is our refund policy?", RunOptions::default())
        .await
        .unwrap();
    assert_eq!(
        (r.route, r.text()),
        (RouteKind::Knowledge, Some("30 days, per the policy."))
    );
    assert_eq!(
        (direct_llm.calls(), know_llm.calls(), act_llm.calls()),
        (1, 1, 0)
    );
}

#[tokio::test]
async fn a_route_that_is_not_configured_is_replaced_by_the_nearest_more_capable_one() {
    let (_, action) = agent("action", vec![Reply::text("done")]);
    let adaptive = AdaptiveAgent::new(Arc::new(RuleClassifier::new())).route(
        RouteKind::Action,
        action,
        Mode::Run,
    );
    let r = adaptive.run("hello", RunOptions::default()).await.unwrap();
    assert_eq!(r.route, RouteKind::Action);
    assert!(r.reason.contains("no `direct` route"), "{}", r.reason);

    // if nothing more capable exists, the best available is used
    let (_, direct) = agent("direct", vec![Reply::text("best effort")]);
    let only_direct = AdaptiveAgent::new(Arc::new(RuleClassifier::new())).route(
        RouteKind::Direct,
        direct,
        Mode::Run,
    );
    let r = only_direct
        .run(
            "Send the report to everyone, then archive it, and finally close the ticket",
            RunOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(r.route, RouteKind::Direct);
}

#[tokio::test]
async fn a_failing_cheap_route_escalates_and_tokens_are_added_up() {
    let (_, direct) = agent("direct", vec![]); // the model is down: the run fails
    let (_, knowledge) = agent(
        "knowledge",
        vec![Reply::text("found it").with_usage(40, 10)],
    );
    let adaptive = AdaptiveAgent::new(Arc::new(RuleClassifier::new()))
        .route(RouteKind::Direct, direct, Mode::Run)
        .route(RouteKind::Knowledge, knowledge, Mode::Run);
    let r = adaptive.run("Hello", RunOptions::default()).await.unwrap();
    assert_eq!(r.route, RouteKind::Knowledge);
    assert_eq!(r.text(), Some("found it"));
    assert_eq!(r.escalations.len(), 1);
    assert_eq!(r.escalations[0].0, RouteKind::Direct);
    assert!(r.reason.contains("escalated from `direct`"));
    assert_eq!(r.total_tokens, 50);

    // with escalation off, the failure is returned
    let (_, direct) = agent("direct", vec![]);
    let (_, knowledge) = agent("knowledge", vec![Reply::text("unused")]);
    let strict = AdaptiveAgent::new(Arc::new(RuleClassifier::new()))
        .route(RouteKind::Direct, direct, Mode::Run)
        .route(RouteKind::Knowledge, knowledge, Mode::Run)
        .escalate_on_failure(false);
    let r = strict.run("Hello", RunOptions::default()).await.unwrap();
    assert!(matches!(r.report.status, RunStatus::Failed { .. }));

    // the last route failing ends the run with that failure
    let (_, only) = agent("only", vec![]);
    let r = AdaptiveAgent::new(Arc::new(RuleClassifier::new()))
        .route(RouteKind::Direct, only, Mode::Run)
        .run("Hello", RunOptions::default())
        .await
        .unwrap();
    assert!(!r.report.is_completed());
}

#[tokio::test]
async fn planned_routes_plan_before_acting() {
    let (llm, planner) = agent(
        "planner",
        vec![
            Reply::text("[\"gather\", \"summarise\"]"),
            Reply::text("gathered"),
            Reply::text("final summary"),
        ],
    );
    let (_, direct) = agent("direct", vec![]);
    let adaptive = AdaptiveAgent::new(Arc::new(RuleClassifier::new()))
        .route(RouteKind::Direct, direct, Mode::Run)
        .route(RouteKind::Planned, planner, Mode::Plan);
    let r = adaptive.run("First gather the figures, then compare them to last year, and finally summarise the result", RunOptions::default()).await.unwrap();
    assert_eq!(r.route, RouteKind::Planned);
    assert_eq!(r.text(), Some("final summary"));
    assert_eq!(llm.calls(), 3);
}

#[tokio::test]
async fn a_model_can_classify_and_a_hybrid_only_asks_when_the_rules_are_unsure() {
    let classifier_llm = Arc::new(ScriptedLlm::new(vec![Reply::text(
        "{\"route\": \"knowledge\", \"reason\": \"asks about internal docs\"}",
    )]));
    let llm_only = LlmClassifier::new(classifier_llm.clone());
    let c = llm_only
        .classify("anything", &[RouteKind::Direct, RouteKind::Knowledge])
        .await
        .unwrap();
    assert_eq!(
        (c.route, c.reason.as_str()),
        (RouteKind::Knowledge, "asks about internal docs")
    );
    let prompt = &classifier_llm.prompts()[0];
    assert!(
        prompt.prompt_config.system_prompt.contains("- knowledge:")
            && !prompt.prompt_config.system_prompt.contains("- team:"),
        "only available routes are offered"
    );

    // confident rules: the model is not consulted
    let spare = Arc::new(ScriptedLlm::new(vec![Reply::text("{\"route\": \"team\"}")]));
    let hybrid = HybridClassifier::new(RuleClassifier::new(), spare.clone(), 0.6);
    assert_eq!(
        hybrid
            .classify("Send an email to Sam", &RouteKind::ALL)
            .await
            .unwrap()
            .route,
        RouteKind::Action
    );
    assert_eq!(spare.calls(), 0);
    // unsure rules: it is
    let c = hybrid
        .classify(
            &"A long ambiguous description with no clear signal. ".repeat(4),
            &RouteKind::ALL,
        )
        .await
        .unwrap();
    assert_eq!((c.route, spare.calls()), (RouteKind::Team, 1));
}

#[tokio::test]
async fn classifier_failures_do_not_block_requests() {
    let broken = Arc::new(ScriptedLlm::new(vec![]));
    assert!(
        LlmClassifier::new(broken.clone())
            .classify("x", &RouteKind::ALL)
            .await
            .is_err()
    );
    let garbled = Arc::new(ScriptedLlm::new(vec![Reply::text(
        "I think it's complicated",
    )]));
    assert!(
        LlmClassifier::new(garbled)
            .classify("x", &RouteKind::ALL)
            .await
            .is_err()
    );
    // the hybrid falls back to what the rules guessed
    let hybrid = HybridClassifier::new(RuleClassifier::new(), broken, 0.99);
    assert_eq!(
        hybrid
            .classify("Hello", &RouteKind::ALL)
            .await
            .unwrap()
            .route,
        RouteKind::Direct
    );
    assert_eq!(RouteKind::parse(" \"Planned\" "), Some(RouteKind::Planned));
    assert_eq!(RouteKind::parse("nonsense"), None);
    assert!(
        AdaptiveAgent::new(Arc::new(RuleClassifier::new()))
            .run("x", RunOptions::default())
            .await
            .is_err()
    );
}
