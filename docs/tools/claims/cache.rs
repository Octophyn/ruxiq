//! Claims made by modules/cache.md.
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_cache::*;
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Prompt, PromptConfig};
use ruxiq_tools::*;
use serde_json::json;

#[test]
fn key_shape_and_scope_path() {
    let s = Scope::global().tenant("acme").version("2025-06");
    assert_eq!(s.path(), "acme/-/2025-06");
    assert_eq!(Scope::global().tenant("a").user("u").version("v").path(), "a/u/v");
    assert_eq!(Scope::global().path(), "-/-/-");
    let k = key("tool", &s, &["search", "{}"]);
    assert!(k.starts_with("tool/acme/-/2025-06/"), "{k}");
    assert_ne!(k, key("tool", &Scope::global().tenant("other").version("2025-06"), &["search", "{}"]));
    assert_eq!(canonical(&json!({"b": 1, "a": 2})), canonical(&json!({"a": 2, "b": 1})), "sorted keys");
}

#[tokio::test]
async fn memory_cache_expiry_lru_prefix_and_stats() {
    let c = MemoryCache::new(2);
    c.put("a", json!(1), Some(Duration::from_millis(30))).await;
    c.put("b", json!(2), None).await;
    assert_eq!(c.get("a").await, Some(json!(1)));
    tokio::time::sleep(Duration::from_millis(60)).await;
    assert_eq!(c.get("a").await, None, "expired");
    c.put("c", json!(3), None).await;
    c.put("d", json!(4), None).await; // evicts the least recently used
    assert_eq!(c.stats().entries, 2);
    assert_eq!(c.invalidate_prefix("c").await + c.invalidate_prefix("d").await, 2);
    let st = c.stats();
    assert!(st.hits >= 1 && st.misses >= 1 && st.expired >= 1 && st.evictions >= 1, "{st:?}");
    assert!((st.hit_rate() - st.hits as f64 / (st.hits + st.misses) as f64).abs() < 1e-9);
}

fn prompt(temp: Option<f64>, text: &str) -> Prompt {
    let mut b = PromptConfig::builder();
    if let Some(t) = temp { b = b.temperature(t); }
    Prompt::new(text, b.build())
}

#[tokio::test]
async fn cached_llm_policy_zero_temperature_and_scopes() {
    let inner = Arc::new(ScriptedLlm::new((0..10).map(|i| Reply::text(format!("answer {i}"))).collect()));
    let llm = CachedLlm::new(inner.clone(), Arc::new(MemoryCache::new(100)), Duration::from_secs(60)).when(CacheWhen::ZeroTemperature);
    let a = llm.run(prompt(Some(0.0), "q")).await.unwrap();
    let b = llm.run(prompt(Some(0.0), "q")).await.unwrap();
    assert_eq!(a.text, b.text);
    assert_eq!(inner.calls(), 1, "an exact repeat at temperature 0 is served from the cache");
    llm.run(prompt(Some(0.7), "q")).await.unwrap();
    llm.run(prompt(Some(0.7), "q")).await.unwrap();
    assert_eq!(inner.calls(), 3, "non-zero temperature is never cached under ZeroTemperature");
    llm.run(prompt(None, "q")).await.unwrap();
    llm.run(prompt(None, "q")).await.unwrap();
    assert_eq!(inner.calls(), 5, "no temperature set is not temperature 0");

    // different scopes never share entries
    let shared = Arc::new(MemoryCache::new(100));
    let inner2 = Arc::new(ScriptedLlm::new((0..10).map(|i| Reply::text(format!("x{i}"))).collect()));
    let t1 = CachedLlm::new(inner2.clone(), shared.clone(), Duration::from_secs(60)).scope(Scope::global().tenant("a"));
    let t2 = CachedLlm::new(inner2.clone(), shared.clone(), Duration::from_secs(60)).scope(Scope::global().tenant("b"));
    t1.run(prompt(None, "q")).await.unwrap();
    t2.run(prompt(None, "q")).await.unwrap();
    assert_eq!(inner2.calls(), 2);
    t1.run(prompt(None, "q")).await.unwrap();
    assert_eq!(inner2.calls(), 2, "same scope hits");
    assert!(t1.clear().await >= 1);
    t1.run(prompt(None, "q")).await.unwrap();
    assert_eq!(inner2.calls(), 3, "clear() dropped tenant a's entries");
    t2.run(prompt(None, "q")).await.unwrap();
    assert_eq!(inner2.calls(), 3, "…but not tenant b's");
}

#[tokio::test]
async fn cached_tool_rules() {
    let calls = Arc::new(AtomicU32::new(0));
    let c2 = calls.clone();
    let lookup: Arc<dyn Tool> = Arc::new(FnTool::new("lookup", "d", move |_: serde_json::Value| {
        let c = c2.clone();
        async move { c.fetch_add(1, Ordering::SeqCst); Ok::<_, ToolError>("v") }
    }).read_only());
    let plain: Arc<dyn Tool> = Arc::new(FnTool::new("mutate", "d", |_: NoArgs| async move { Ok::<_, ToolError>("v") }));
    let cache = Arc::new(MemoryCache::new(100));
    assert!(CachedTool::new(plain.clone(), cache.clone(), Duration::from_secs(5)).is_err(), "tools not marked read-only/idempotent are refused");
    let _forced = CachedTool::force(plain, cache.clone(), Duration::from_secs(5));

    let reg = ToolRegistry::new();
    reg.register(Arc::new(CachedTool::new(lookup.clone(), cache.clone(), Duration::from_secs(60)).unwrap())).unwrap(); // Share::User default
    let as_user = |u: &str, t: &str| ToolContext::new("c").with_principal(Principal::anonymous().subject(u).tenant(t));
    reg.execute("lookup", json!({"q": 1}), &as_user("alice", "acme")).await.unwrap();
    reg.execute("lookup", json!({"q": 1}), &as_user("alice", "acme")).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1, "same user, same args: cached");
    reg.execute("lookup", json!({"q": 1}), &as_user("bob", "acme")).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2, "Share::User (default): another user does not see alice's result");

    let reg2 = ToolRegistry::new();
    let cache2 = Arc::new(MemoryCache::new(100));
    reg2.register(Arc::new(CachedTool::new(lookup.clone(), cache2.clone(), Duration::from_secs(60)).unwrap().share(Share::Tenant))).unwrap();
    calls.store(0, Ordering::SeqCst);
    reg2.execute("lookup", json!({"q": 1}), &as_user("alice", "acme")).await.unwrap();
    reg2.execute("lookup", json!({"q": 1}), &as_user("bob", "acme")).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1, "Share::Tenant: shared inside the tenant");
    reg2.execute("lookup", json!({"q": 1}), &as_user("carol", "other")).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2, "…but not across tenants");

    // version retires old entries
    let reg3 = ToolRegistry::new();
    reg3.register(Arc::new(CachedTool::new(lookup.clone(), cache2.clone(), Duration::from_secs(60)).unwrap().share(Share::Tenant).version("v2"))).unwrap();
    reg3.execute("lookup", json!({"q": 1}), &as_user("alice", "acme")).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 3, "a new version does not see the old entries");

    // failures are never cached
    let fails = Arc::new(AtomicU32::new(0));
    let f2 = fails.clone();
    let flaky: Arc<dyn Tool> = Arc::new(FnTool::new("flaky", "d", move |_: NoArgs| {
        let f = f2.clone();
        async move { if f.fetch_add(1, Ordering::SeqCst) == 0 { Err(ToolError::failed("first fails")) } else { Ok("fine") } }
    }).read_only());
    let reg4 = ToolRegistry::new();
    reg4.register(Arc::new(CachedTool::new(flaky, Arc::new(MemoryCache::new(10)), Duration::from_secs(60)).unwrap())).unwrap();
    assert!(reg4.execute("flaky", json!({}), &as_user("a", "t")).await.is_err());
    assert_eq!(reg4.execute("flaky", json!({}), &as_user("a", "t")).await.unwrap().text, "fine");
}

#[tokio::test]
async fn flight_shares_one_computation() {
    let cache = Arc::new(MemoryCache::new(10));
    let flight = Arc::new(Flight::new());
    let runs = Arc::new(AtomicU32::new(0));
    let mut hs = vec![];
    for _ in 0..5 {
        let (cache, flight, runs) = (cache.clone(), flight.clone(), runs.clone());
        hs.push(tokio::spawn(async move {
            flight.get_or_compute(cache.as_ref(), "k", Some(Duration::from_secs(5)), || async move {
                runs.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(50)).await;
                Ok::<_, std::convert::Infallible>(json!(42))
            }).await.unwrap()
        }));
    }
    let results: Vec<_> = futures_util::future::join_all(hs).await.into_iter().map(|r| r.unwrap()).collect();
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    assert!(results.iter().all(|(v, _)| *v == json!(42)));
    assert_eq!(results.iter().filter(|(_, cached)| !*cached).count(), 1, "exactly one caller computed");
}
