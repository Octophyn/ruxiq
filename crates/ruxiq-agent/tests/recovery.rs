use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_agent::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, Tool, ToolError, ToolRegistry};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize, JsonSchema)]
struct N {
    n: i64,
}

#[derive(Default)]
struct Events(Mutex<Vec<(FailureClass, String)>>);

impl Observer for Events {
    fn on_event(&self, _agent: &str, e: &AgentEvent) {
        if let AgentEvent::Recovery { class, action, .. } = e {
            self.0.lock().unwrap().push((*class, action.clone()));
        }
    }
}

fn agent(
    replies: Vec<Reply>,
    tools: Vec<Arc<dyn Tool>>,
    policy: RecoveryPolicy,
) -> (Agent, Arc<ScriptedLlm>, Arc<Events>) {
    let llm = Arc::new(ScriptedLlm::new(replies));
    let ev = Arc::new(Events::default());
    let mut b = Agent::builder(llm.clone())
        .recovery(policy)
        .observer(ev.clone());
    for t in tools {
        b = b.tool(t);
    }
    (b.build().unwrap(), llm, ev)
}

#[test]
fn failures_are_classified() {
    use std::time::Duration as D;
    let cases = [
        (
            ToolError::InvalidInput("x".into()),
            FailureClass::InvalidInput,
        ),
        (ToolError::Timeout(D::from_secs(1)), FailureClass::Timeout),
        (
            ToolError::transient("connection reset"),
            FailureClass::Transient,
        ),
        (
            ToolError::failed("HTTP 401 Unauthorized"),
            FailureClass::Auth,
        ),
        (ToolError::transient("403 forbidden"), FailureClass::Auth),
        (ToolError::failed("no such record"), FailureClass::Permanent),
        (
            ToolError::RateLimited {
                retry_after: D::from_secs(1),
            },
            FailureClass::RateLimited,
        ),
        (
            ToolError::CircuitOpen {
                retry_after: D::from_secs(1),
            },
            FailureClass::Unavailable,
        ),
        (ToolError::NotFound("t".into()), FailureClass::Unavailable),
        (ToolError::Cancelled, FailureClass::Cancelled),
    ];
    for (e, want) in cases {
        assert_eq!(classify(&e), want, "{e}");
    }
}

struct Refresher(Arc<AtomicUsize>);

#[async_trait]
impl AuthRefresher for Refresher {
    async fn refresh(&self, _tool: &str, _p: &ruxiq_tools::Principal) -> bool {
        self.0.fetch_add(1, Ordering::SeqCst);
        true
    }
}

fn token_tool(valid: Arc<std::sync::atomic::AtomicBool>, calls: Arc<AtomicUsize>) -> Arc<dyn Tool> {
    Arc::new(FnTool::new(
        "secure_fetch",
        "Needs a token",
        move |_: NoArgs| {
            let (valid, calls) = (valid.clone(), calls.clone());
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                if valid.load(Ordering::SeqCst) {
                    Ok("secret data".to_string())
                } else {
                    Err(ToolError::failed("401 Unauthorized: token expired"))
                }
            }
        },
    ))
}

#[tokio::test]
async fn expired_credentials_are_refreshed_and_the_call_retried() {
    let valid = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (calls, refreshes) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    // the refresher "fixes" the token
    struct Fix(Arc<std::sync::atomic::AtomicBool>, Arc<AtomicUsize>);
    #[async_trait]
    impl AuthRefresher for Fix {
        async fn refresh(&self, _: &str, _: &ruxiq_tools::Principal) -> bool {
            self.0.store(true, Ordering::SeqCst);
            self.1.fetch_add(1, Ordering::SeqCst);
            true
        }
    }
    let (a, _, ev) = agent(
        vec![
            Reply::call("secure_fetch", json!({})),
            Reply::text("got it"),
        ],
        vec![token_tool(valid.clone(), calls.clone())],
        RecoveryPolicy::new().refresh_auth(Arc::new(Fix(valid, refreshes.clone()))),
    );
    let r = a.run("fetch").await.unwrap();
    assert!(r.is_completed());
    assert!(
        matches!(&r.state.steps[0].calls[0].outcome, CallOutcome::Ok { output } if output == "secret data")
    );
    assert_eq!(
        (
            calls.load(Ordering::SeqCst),
            refreshes.load(Ordering::SeqCst)
        ),
        (2, 1)
    );
    assert_eq!(
        ev.0.lock().unwrap()[0],
        (FailureClass::Auth, "refreshed credentials".to_string())
    );

    // without a refresher the failure goes to the model unchanged
    let (calls2, r2) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let _ = Refresher(r2);
    let (a, _, _) = agent(
        vec![Reply::call("secure_fetch", json!({})), Reply::text("sorry")],
        vec![token_tool(
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
            calls2.clone(),
        )],
        RecoveryPolicy::new(),
    );
    let r = a.run("fetch").await.unwrap();
    assert!(matches!(
        r.state.steps[0].calls[0].outcome,
        CallOutcome::Error { .. }
    ));
    assert_eq!(calls2.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn rejected_arguments_are_repaired_without_spending_a_step() {
    let tool: Arc<dyn Tool> = Arc::new(FnTool::new("square", "Squares n", |a: N| async move {
        Ok::<_, ToolError>(a.n * a.n)
    }));
    let (a, llm, ev) = agent(
        vec![
            Reply::call("square", json!({"n": "three"})), // step 1: the model gets it wrong
            Reply::text("{\"n\": 3}"),                    // the repair call
            Reply::text("9"),                             // step 2: the final answer
        ],
        vec![tool],
        RecoveryPolicy::new().repair_arguments(),
    );
    let r = a.run("square three").await.unwrap();
    assert_eq!(r.text(), Some("9"));
    assert_eq!(r.steps, 2, "the repair did not cost a step");
    assert!(
        matches!(&r.state.steps[0].calls[0].outcome, CallOutcome::Ok { output } if output == "9")
    );
    let repair_prompt = &llm.prompts()[1].history[0].content;
    assert!(
        repair_prompt.contains("square") && repair_prompt.contains("three"),
        "{repair_prompt}"
    );
    assert_eq!(ev.0.lock().unwrap()[0].0, FailureClass::InvalidInput);

    // an unusable repair falls back to telling the model
    let tool: Arc<dyn Tool> = Arc::new(FnTool::new("square", "Squares n", |a: N| async move {
        Ok::<_, ToolError>(a.n * a.n)
    }));
    let (a, _, _) = agent(
        vec![
            Reply::call("square", json!({"n": "three"})),
            Reply::text("I cannot fix this"),
            Reply::text("giving up"),
        ],
        vec![tool],
        RecoveryPolicy::new().repair_arguments(),
    );
    let r = a.run("square three").await.unwrap();
    assert!(matches!(
        r.state.steps[0].calls[0].outcome,
        CallOutcome::Error { .. }
    ));
}

#[tokio::test]
async fn an_unavailable_tool_falls_back_to_an_alternate() {
    let primary: Arc<dyn Tool> = Arc::new(FnTool::new(
        "search_a",
        "Search A",
        |_: NoArgs| async move { Ok::<_, ToolError>("from A") },
    ));
    let backup: Arc<dyn Tool> = Arc::new(FnTool::new(
        "search_b",
        "Search B",
        |_: NoArgs| async move { Ok::<_, ToolError>("from B") },
    ));
    let registry = ToolRegistry::new();
    registry.register_all(vec![primary, backup]).unwrap();
    registry.set_enabled("search_a", false).unwrap();
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("search_a", json!({})),
        Reply::text("done"),
    ]));
    let a = Agent::builder(llm)
        .registry(registry)
        .recovery(RecoveryPolicy::new().alternate("search_a", ["search_x", "search_b"]))
        .build()
        .unwrap();
    let r = a.run("search").await.unwrap();
    let CallOutcome::Ok { output } = &r.state.steps[0].calls[0].outcome else {
        panic!("{:?}", r.state.steps[0].calls[0].outcome)
    };
    assert!(
        output.contains("from B") && output.contains("`search_a` was unavailable"),
        "{output}"
    );
}

#[tokio::test(start_paused = true)]
async fn short_rate_limits_are_waited_out() {
    let tool: Arc<dyn Tool> = Arc::new(
        FnTool::new("api", "Rate limited", |a: N| async move {
            Ok::<_, ToolError>(a.n)
        })
        .rate_limit(1.0, 1),
    );
    let (a, _, ev) = agent(
        vec![
            Reply::calls(vec![("api", json!({"n": 1})), ("api", json!({"n": 2}))]),
            Reply::text("both done"),
        ],
        vec![tool],
        RecoveryPolicy::new().max_rate_limit_wait(Duration::ZERO),
    );
    let r = a.run("call twice").await.unwrap();
    // not willing to wait the second call is refused
    assert!(
        r.state.steps[0]
            .calls
            .iter()
            .any(|c| matches!(c.outcome, CallOutcome::Error { .. }))
    );
    assert!(ev.0.lock().unwrap().is_empty());

    let tool: Arc<dyn Tool> = Arc::new(
        FnTool::new("api", "Rate limited", |a: N| async move {
            Ok::<_, ToolError>(a.n)
        })
        .rate_limit(1.0, 1),
    );
    let (a, _, ev) = agent(
        vec![
            Reply::calls(vec![("api", json!({"n": 1})), ("api", json!({"n": 2}))]),
            Reply::text("both done"),
        ],
        vec![tool],
        RecoveryPolicy::new().max_rate_limit_wait(Duration::from_secs(5)),
    );
    let start = tokio::time::Instant::now();
    let r = a.run("call twice").await.unwrap();
    assert!(
        r.state.steps[0]
            .calls
            .iter()
            .all(|c| matches!(c.outcome, CallOutcome::Ok { .. })),
        "{:?}",
        r.state.steps[0].calls
    );
    assert!(
        start.elapsed() >= Duration::from_millis(900),
        "it really waited"
    );
    assert_eq!(ev.0.lock().unwrap()[0].0, FailureClass::RateLimited);
}

struct Decide(Escalation, Arc<Mutex<Vec<EscalationInfo>>>);

#[async_trait]
impl Escalator for Decide {
    async fn escalate(&self, info: EscalationInfo) -> Escalation {
        self.1.lock().unwrap().push(info);
        self.0.clone()
    }
}

fn broken() -> Arc<dyn Tool> {
    Arc::new(FnTool::new("deploy", "Deploys", |_: NoArgs| async move {
        Err::<String, _>(ToolError::failed("the build server is on fire"))
    }))
}

#[tokio::test]
async fn unrecoverable_failures_are_escalated_and_a_person_can_substitute_or_abort() {
    let seen = Arc::new(Mutex::new(vec![]));

    // a person does it by hand and supplies the result
    let (a, _, _) = agent(
        vec![Reply::call("deploy", json!({})), Reply::text("deployed")],
        vec![broken()],
        RecoveryPolicy::new().escalate_to(Arc::new(Decide(
            Escalation::Substitute("deployed manually by Sam".into()),
            seen.clone(),
        ))),
    );
    let r = a.run("deploy").await.unwrap();
    assert!(r.is_completed());
    assert!(
        matches!(&r.state.steps[0].calls[0].outcome, CallOutcome::Ok { output } if output == "deployed manually by Sam")
    );
    let info = seen.lock().unwrap()[0].clone();
    assert_eq!(
        (info.tool.as_str(), info.class),
        ("deploy", FailureClass::Permanent)
    );
    assert!(info.error.contains("on fire"));

    // or stops everything
    let (a, _, _) = agent(
        vec![Reply::call("deploy", json!({})), Reply::text("never")],
        vec![broken()],
        RecoveryPolicy::new().escalate_to(Arc::new(Decide(
            Escalation::Abort("change freeze".into()),
            seen.clone(),
        ))),
    );
    let r = a.run("deploy").await.unwrap();
    assert!(
        matches!(&r.status, RunStatus::Failed { reason } if reason.contains("change freeze")),
        "{:?}",
        r.status
    );

    // or lets the model deal with it
    let (a, _, _) = agent(
        vec![Reply::call("deploy", json!({})), Reply::text("it failed")],
        vec![broken()],
        RecoveryPolicy::new().escalate_to(Arc::new(Decide(Escalation::Continue, seen.clone()))),
    );
    let r = a.run("deploy").await.unwrap();
    assert!(r.is_completed());
    assert!(matches!(
        r.state.steps[0].calls[0].outcome,
        CallOutcome::Error { .. }
    ));

    // transient failures are not escalated by default
    seen.lock().unwrap().clear();
    let flaky: Arc<dyn Tool> = Arc::new(FnTool::new("flaky", "Flaky", |_: NoArgs| async move {
        Err::<String, _>(ToolError::transient("blip"))
    }));
    let (a, _, _) = agent(
        vec![Reply::call("flaky", json!({})), Reply::text("ok")],
        vec![flaky],
        RecoveryPolicy::new().escalate_to(Arc::new(Decide(
            Escalation::Abort("x".into()),
            seen.clone(),
        ))),
    );
    assert!(a.run("go").await.unwrap().is_completed());
    assert!(seen.lock().unwrap().is_empty());
}
