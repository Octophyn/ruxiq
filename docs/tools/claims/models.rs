//! Claims made by modules/models.md.
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_models::error::ModelError;
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Prompt, PromptConfig};
use ruxiq_models::reliability::{backoff_delay, with_retry};
use ruxiq_models::response::{ChatResponse, ChatStream, TokenUsage};
use ruxiq_models::router::{Router, RoutingPolicy, RoutingStrategy};
use serde_json::Value;

#[test]
fn error_table() {
    let d = Duration::from_secs(1);
    let cases: Vec<(ModelError, bool)> = vec![
        (ModelError::Config("x".into()), false),
        (ModelError::Network("x".into()), true),
        (ModelError::Timeout(d), true),
        (ModelError::Auth("x".into()), false),
        (ModelError::RateLimited { message: "x".into(), retry_after: None }, true),
        (ModelError::Provider { status: Some(500), message: "x".into() }, true),
        (ModelError::Provider { status: Some(503), message: "x".into() }, true),
        (ModelError::Provider { status: Some(400), message: "x".into() }, false),
        (ModelError::Provider { status: None, message: "x".into() }, false),
        (ModelError::InvalidRequest("x".into()), false),
        (ModelError::Serialization("x".into()), false),
        (ModelError::Stream("x".into()), false),
        (ModelError::Unsupported("x".into()), false),
        (ModelError::Routing("x".into()), false),
    ];
    for (e, retryable) in cases {
        assert_eq!(e.is_retryable(), retryable, "{e}");
    }
    assert_eq!(ModelError::RateLimited { message: "x".into(), retry_after: Some(d) }.retry_after(), Some(d));
    assert!(matches!(ModelError::from_status(401, "m".into(), None), ModelError::Auth(_)));
    assert!(matches!(ModelError::from_status(403, "m".into(), None), ModelError::Auth(_)));
    assert!(matches!(ModelError::from_status(429, "m".into(), Some(d)), ModelError::RateLimited { retry_after: Some(_), .. }));
    assert!(matches!(ModelError::from_status(404, "m".into(), None), ModelError::Provider { status: Some(404), .. }));
    assert!(matches!(ModelError::from_status(502, "m".into(), None), ModelError::Provider { status: Some(502), .. }));
}

#[test]
fn backoff_numbers() {
    assert_eq!(backoff_delay(0, None), Duration::from_millis(200));
    assert_eq!(backoff_delay(1, None), Duration::from_millis(400));
    assert_eq!(backoff_delay(10, None), Duration::from_secs(5), "capped at 5 s");
    assert_eq!(backoff_delay(0, Some(Duration::from_secs(2))), Duration::from_secs(2), "never shorter than Retry-After");
    assert_eq!(backoff_delay(0, Some(Duration::from_secs(300))), Duration::from_secs(30), "Retry-After is capped at 30 s");
}

#[tokio::test(start_paused = true)]
async fn with_retry_retries_only_retryable_errors_and_enforces_the_timeout() {
    let n = Arc::new(AtomicU32::new(0));
    let c = n.clone();
    let v = with_retry(None, 3, || {
        let c = c.clone();
        async move { if c.fetch_add(1, Ordering::SeqCst) < 2 { Err(ModelError::Network("down".into())) } else { Ok(42) } }
    }).await.unwrap();
    assert_eq!((v, n.load(Ordering::SeqCst)), (42, 3));
    n.store(0, Ordering::SeqCst);
    let c = n.clone();
    let err = with_retry(None, 3, || { let c = c.clone(); async move { c.fetch_add(1, Ordering::SeqCst); Err::<(), _>(ModelError::Auth("no".into())) } }).await.unwrap_err();
    assert!(matches!(err, ModelError::Auth(_)));
    assert_eq!(n.load(Ordering::SeqCst), 1, "non-retryable errors are not retried");
    let err = with_retry(Some(Duration::from_millis(50)), 0, || async { tokio::time::sleep(Duration::from_secs(5)).await; Ok::<_, ModelError>(1) }).await.unwrap_err();
    assert!(matches!(err, ModelError::Timeout(d) if d == Duration::from_millis(50)));
}

struct Fake { name: &'static str, fail: bool, calls: Arc<AtomicUsize> }
#[async_trait]
impl LLM for Fake {
    fn provider(&self) -> &str { self.name }
    fn model(&self) -> &str { "m" }
    async fn run(&self, _p: Prompt) -> Result<ChatResponse, ModelError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.fail { Err(ModelError::Network("down".into())) } else { Ok(ChatResponse::new(self.name, self.name).with_usage(TokenUsage::new(1, 1))) }
    }
    async fn stream(&self, _p: Prompt) -> Result<ChatStream, ModelError> { Err(ModelError::Unsupported("no".into())) }
    async fn run_json(&self, p: Prompt, _s: Value) -> Result<ChatResponse, ModelError> { self.run(p).await }
}
fn fake(name: &'static str, fail: bool) -> (Fake, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    (Fake { name, fail, calls: calls.clone() }, calls)
}
fn p() -> Prompt { Prompt::new("hi", PromptConfig::default()) }

#[tokio::test]
async fn router_strategies() {
    // Fallback: first route first, next on failure
    let (a, ac) = fake("a", true);
    let (b, bc) = fake("b", false);
    let r = Router::new(RoutingStrategy::Fallback).route(a).route(b);
    assert_eq!(r.run(p()).await.unwrap().model, "b", "the response names the route that answered");
    assert_eq!((ac.load(Ordering::SeqCst), bc.load(Ordering::SeqCst)), (1, 1));
    r.run(p()).await.unwrap();
    assert_eq!(ac.load(Ordering::SeqCst), 2, "no health memory: every request starts with the first route");

    // RoundRobin rotates the starting route
    let (a, _) = fake("a", false);
    let (b, _) = fake("b", false);
    let rr = Router::new(RoutingStrategy::RoundRobin).route(a).route(b);
    let first = rr.run(p()).await.unwrap().model;
    let second = rr.run(p()).await.unwrap().model;
    assert_ne!(first, second);

    // CostBased starts with the cheapest
    let (exp, _) = fake("expensive", false);
    let (cheap, _) = fake("cheap", false);
    let cb = Router::new(RoutingStrategy::CostBased).priced_route(exp, 5.0).priced_route(cheap, 0.1);
    assert_eq!(cb.run(p()).await.unwrap().model, "cheap");
}

#[tokio::test]
async fn router_policy_and_aggregate_error() {
    let (a, _) = fake("a", true);
    let (b, bc) = fake("b", false);
    let strict = Router::new(RoutingStrategy::Fallback).policy(RoutingPolicy { fallback_on_error: false, max_attempts: None }).route(a).route(b);
    assert!(matches!(strict.run(p()).await, Err(ModelError::Network(_))), "first error returned as-is");
    assert_eq!(bc.load(Ordering::SeqCst), 0);

    let (a, _) = fake("a", true);
    let (b, _) = fake("b", true);
    let (c, cc) = fake("c", false);
    let capped = Router::new(RoutingStrategy::Fallback).policy(RoutingPolicy { fallback_on_error: true, max_attempts: Some(2) }).route(a).route(b).route(c);
    match capped.run(p()).await {
        Err(ModelError::Routing(m)) => assert!(m.contains("a/m") && m.contains("b/m") && !m.contains("c/m"), "{m}"),
        other => panic!("{other:?}"),
    }
    assert_eq!(cc.load(Ordering::SeqCst), 0, "max_attempts caps how many routes are tried");
    assert!(matches!(Router::new(RoutingStrategy::Fallback).run(p()).await, Err(ModelError::Config(_))), "no routes");
}
