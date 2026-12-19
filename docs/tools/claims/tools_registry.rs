//! Claims made by modules/tools.md about the registry pipeline, defaults and errors.
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use ruxiq_tools::*;
use serde_json::{Value, json};

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Num {
    n: i64,
}

fn ctx() -> ToolContext {
    ToolContext::new("c1")
}

#[test]
fn documented_defaults() {
    let c = RegistryConfig::default();
    assert_eq!(c.default_timeout, Some(Duration::from_secs(30)));
    assert_eq!(c.breaker_threshold, 5);
    assert_eq!(c.breaker_cooldown, Duration::from_secs(30));
    assert_eq!(c.health_check_timeout, Duration::from_secs(5));
    let t = FnTool::new("a", "d", |_: NoArgs| async move { Ok::<_, ToolError>("x") });
    let s = t.spec();
    assert_eq!(s.risk, Risk::Safe);
    assert_eq!(s.version, "1.0.0");
    assert_eq!(s.max_output_bytes, 16 * 1024);
    assert!(!s.read_only && !s.idempotent);
    assert!(s.permissions.is_empty() && s.rate_limit.is_none() && s.max_concurrency.is_none());
    assert_eq!(s.cost, 0.0);
}

#[tokio::test]
async fn disabled_unknown_denied_invalid_are_distinct_errors_in_documented_order() {
    let r = ToolRegistry::new();
    r.register(Arc::new(FnTool::new("add", "d", |a: Num| async move { Ok::<_, ToolError>(a.n + 1) }).permission("math:add"))).unwrap();
    assert!(matches!(r.execute("nope", json!({}), &ctx()).await, Err(ToolError::NotFound(_))));
    // permission is checked before validation: a caller without it gets Denied even for bad arguments
    let anon = ToolContext::new("c").with_principal(Principal::anonymous());
    assert!(matches!(r.execute("add", json!({"n": "x"}), &anon).await, Err(ToolError::Denied(_))));
    // with the permission, bad arguments are InvalidInput
    let ok = ToolContext::new("c").with_principal(Principal::anonymous().grant("math:add"));
    assert!(matches!(r.execute("add", json!({"n": "x"}), &ok).await, Err(ToolError::InvalidInput(_))));
    assert_eq!(r.execute("add", json!({"n": 1}), &ok).await.unwrap().text, "2");
    // disabled is checked first
    r.set_enabled("add", false).unwrap();
    assert!(matches!(r.execute("add", json!({"n": 1}), &anon).await, Err(ToolError::Disabled(_))));
    assert!(!r.list().iter().any(|s| s.name == "add"), "list() shows enabled tools only");
}

#[tokio::test]
async fn only_idempotent_tools_are_retried() {
    let calls = Arc::new(AtomicU32::new(0));
    let mk = |name: &str, idem: bool| {
        let c = calls.clone();
        let t = FnTool::new(name, "d", move |_: NoArgs| {
            let c = c.clone();
            async move {
                let n = c.fetch_add(1, Ordering::SeqCst);
                if n < 2 { Err(ToolError::transient("flaky")) } else { Ok("fine") }
            }
        })
        .retry(RetryPolicy::exponential(3, Duration::from_millis(1)));
        if idem { Arc::new(t.idempotent()) as Arc<dyn Tool> } else { Arc::new(t) as Arc<dyn Tool> }
    };
    let r = ToolRegistry::new();
    r.register(mk("plain", false)).unwrap();
    r.register(mk("idem", true)).unwrap();
    assert!(r.execute("plain", json!({}), &ctx()).await.is_err());
    assert_eq!(calls.load(Ordering::SeqCst), 1, "a non-idempotent tool must not be retried");
    calls.store(0, Ordering::SeqCst);
    let run = r.execute("idem", json!({}), &ctx()).await.unwrap();
    assert_eq!((run.attempts, run.text.as_str()), (3, "fine"));
}

#[tokio::test]
async fn timeouts_panics_and_truncation() {
    let r = ToolRegistry::new();
    r.register(Arc::new(FnTool::new("slow", "d", |_: NoArgs| async move {
        tokio::time::sleep(Duration::from_secs(5)).await;
        Ok::<_, ToolError>("late")
    }).timeout(Duration::from_millis(30)))).unwrap();
    assert!(matches!(r.execute("slow", json!({}), &ctx()).await, Err(ToolError::Timeout(_))));
    r.register(Arc::new(FnTool::new("boom", "d", |_: NoArgs| async move {
        if true { panic!("kaboom") }
        Ok::<_, ToolError>("x")
    }))).unwrap();
    match r.execute("boom", json!({}), &ctx()).await {
        Err(ToolError::Failed { retryable, .. }) => assert!(!retryable, "a panic is a non-retryable Failed"),
        other => panic!("{other:?}"),
    }
    r.register(Arc::new(FnTool::new("big", "d", |_: NoArgs| async move { Ok::<_, ToolError>("é".repeat(100)) }).max_output_bytes(11))).unwrap(); // clamped up to the 64-byte minimum
    let run = r.execute("big", json!({}), &ctx()).await.unwrap();
    assert!(run.truncated);
    // the limit is clamped to at least 64 bytes; "é" is two bytes so the cut lands on a boundary at exactly 64; a marker says how much was dropped
    assert!(run.text.starts_with(&"é".repeat(32)) && !run.text.starts_with(&"é".repeat(33)), "{}", run.text);
    assert!(run.text.ends_with("\n…[truncated 136 bytes]"), "{}", run.text);
}

#[tokio::test]
async fn rate_limit_and_breaker_behave_as_documented() {
    let r = ToolRegistry::new();
    r.register(Arc::new(FnTool::new("rl", "d", |_: NoArgs| async move { Ok::<_, ToolError>("ok") }).rate_limit(1.0, 2))).unwrap();
    let mut limited = 0;
    for _ in 0..5 {
        if matches!(r.execute("rl", json!({}), &ctx()).await, Err(ToolError::RateLimited { .. })) { limited += 1; }
    }
    assert!(limited >= 2, "a burst of 2 allows at most ~2-3 immediate calls, got {limited} limited of 5");

    r.register(Arc::new(FnTool::new("bad", "d", |_: NoArgs| async move { Err::<String, _>(ToolError::failed("x")) }))).unwrap();
    for _ in 0..5 { let _ = r.execute("bad", json!({}), &ctx()).await; }
    assert!(r.circuit_open("bad"), "5 consecutive tool faults open the circuit");
    assert!(matches!(r.execute("bad", json!({}), &ctx()).await, Err(ToolError::CircuitOpen { .. })));
    // bad arguments do not count against health
    r.register(Arc::new(FnTool::new("typed", "d", |a: Num| async move { Ok::<_, ToolError>(a.n) }))).unwrap();
    for _ in 0..10 { let _ = r.execute("typed", json!({"n": "x"}), &ctx()).await; }
    assert!(!r.circuit_open("typed"));
}

#[tokio::test]
async fn update_returns_the_old_version_and_duplicates_are_rejected() {
    let r = ToolRegistry::new();
    let mk = |v: &str| Arc::new(FnTool::new("t", "d", |_: NoArgs| async move { Ok::<_, ToolError>("x") }).version(v));
    r.register(mk("1.0.0")).unwrap();
    assert!(r.register(mk("1.1.0")).is_err(), "duplicate");
    assert_eq!(r.update(mk("2.0.0")).unwrap(), "1.0.0");
    assert!(r.remove("t") && !r.contains("t"));
}

#[test]
fn tool_names_must_be_provider_safe() {
    assert!(ToolSpec::validate_name("good_name-1"));
    assert!(!ToolSpec::validate_name("bad name"));
    assert!(!ToolSpec::validate_name(&"x".repeat(65)));
    assert!(!ToolSpec::validate_name(""));
}

#[test]
fn error_semantics_table() {
    assert!(!ToolError::failed("x").is_retryable());
    assert!(ToolError::transient("x").is_retryable());
    assert!(ToolError::Timeout(Duration::from_secs(1)).is_retryable());
    assert!(!ToolError::InvalidInput("x".into()).is_retryable());
    assert!(ToolError::failed("x").is_tool_fault() && ToolError::Timeout(Duration::from_secs(1)).is_tool_fault());
    assert!(!ToolError::Denied("x".into()).is_tool_fault() && !ToolError::InvalidInput("x".into()).is_tool_fault());
}

#[tokio::test]
async fn selectors_behave_as_documented() {
    let r = ToolRegistry::new();
    for (n, tag) in [("zeta", "misc"), ("alpha", "crm"), ("mid", "crm")] {
        r.register(Arc::new(FnTool::new(n, &format!("tool about {tag}"), |_: NoArgs| async move { Ok::<_, ToolError>("x") }).tag(tag))).unwrap();
    }
    assert_eq!(r.select(&AllTools, "anything", 2), vec!["alpha", "mid"], "everything in name order, up to the limit");
    let crm = r.select(&TagSelector(vec!["crm".into()]), "x", 10);
    assert_eq!(crm, vec!["alpha", "mid"]);
    let kw = r.select(&KeywordSelector::new(), "look at the misc thing", 1);
    assert_eq!(kw, vec!["zeta"]);
}

#[test]
fn principal_wildcards() {
    assert!(permission_matches("agents:*:run", "agents:x:run"));
    let p = Principal::anonymous().grant("a:b");
    assert_eq!(p.missing(&["a:b".into(), "a:c".into()]), Some("a:c"));
    let _: Value = json!(null);
}
