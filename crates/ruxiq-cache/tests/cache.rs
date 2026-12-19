use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_cache::*;
use ruxiq_models::embedding::EmbeddingModel;
use ruxiq_models::error::ModelError;
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Prompt, PromptConfig};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, Tool, ToolContext, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

fn prompt(text: &str) -> Prompt {
    Prompt::new(
        text,
        PromptConfig::builder()
            .system_prompt("be brief")
            .temperature(0.0)
            .build(),
    )
}

fn llm(n: usize) -> Arc<ScriptedLlm> {
    Arc::new(ScriptedLlm::new(
        (0..n)
            .map(|i| Reply::text(format!("answer {i}")).with_usage(10, 5))
            .collect(),
    ))
}

// ---- the cache itself

#[tokio::test(start_paused = true)]
async fn entries_expire_and_the_least_recently_used_go_first() {
    let c = MemoryCache::new(2);
    c.put("a", json!(1), Some(Duration::from_secs(10))).await;
    c.put("b", json!(2), None).await;
    assert_eq!(c.get("a").await, Some(json!(1)));
    c.put("c", json!(3), None).await; // full: b is the least recently used (a was just read)
    assert!(c.get("b").await.is_none());
    assert!(c.get("a").await.is_some() && c.get("c").await.is_some());
    tokio::time::sleep(Duration::from_secs(11)).await;
    assert!(c.get("a").await.is_none(), "expired");
    let s = c.stats();
    assert_eq!((s.evictions, s.hits), (1, 3));
    assert!(s.hit_rate() > 0.5);
}

#[tokio::test]
async fn invalidation_by_prefix_retires_a_scope() {
    let c = MemoryCache::new(10);
    let acme = Scope::global().tenant("acme");
    let globex = Scope::global().tenant("globex");
    c.put(&key("tool:x", &acme, &["1"]), json!(1), None).await;
    c.put(&key("tool:x", &acme, &["2"]), json!(2), None).await;
    c.put(&key("tool:x", &globex, &["1"]), json!(3), None).await;
    assert_eq!(
        c.invalidate_prefix(&format!("tool:x/{}/", acme.path()))
            .await,
        2
    );
    assert_eq!(c.stats().entries, 1);
}

#[test]
fn keys_are_stable_scoped_and_unambiguous() {
    let s = Scope::global().tenant("a");
    assert_eq!(key("l", &s, &["x", "y"]), key("l", &s, &["x", "y"]));
    assert_ne!(key("l", &s, &["ab", "c"]), key("l", &s, &["a", "bc"]));
    assert_ne!(
        key("l", &s, &["x"]),
        key("l", &Scope::global().tenant("b"), &["x"])
    );
    assert_ne!(
        key("l", &s, &["x"]),
        key("l", &s.clone().version("2"), &["x"])
    );
    assert_eq!(
        canonical(&json!({"b": 1, "a": [2, {"d": 1, "c": 2}]})),
        canonical(&json!({"a": [2, {"c": 2, "d": 1}], "b": 1}))
    );
    assert_eq!(
        Scope::global().tenant("a/b").path(),
        "a_b/-/-",
        "a slash cannot fake another scope"
    );
}

#[tokio::test]
async fn concurrent_identical_requests_share_one_computation() {
    let cache = MemoryCache::new(10);
    let flight = Flight::new();
    let calls = Arc::new(AtomicUsize::new(0));
    let run = || {
        let calls = calls.clone();
        let (cache, flight) = (&cache, &flight);
        async move {
            flight
                .get_or_compute(cache, "k", None, || async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    Ok::<_, ()>(json!("v"))
                })
                .await
                .unwrap()
        }
    };
    let results = futures_util::future::join_all((0..8).map(|_| run())).await;
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(results.iter().filter(|(_, cached)| *cached).count(), 7);
    // a failed computation is not cached
    let r: Result<_, &str> = flight
        .get_or_compute(&cache, "bad", None, || async { Err("boom") })
        .await;
    assert!(r.is_err() && cache.get("bad").await.is_none());
}

// ---- model responses

#[tokio::test]
async fn repeated_requests_are_answered_from_the_cache() {
    let inner = llm(5);
    let cached = CachedLlm::new(
        inner.clone(),
        Arc::new(MemoryCache::new(100)),
        Duration::from_secs(60),
    );
    let first = cached.run(prompt("what is rust?")).await.unwrap();
    let again = cached.run(prompt("what is rust?")).await.unwrap();
    assert_eq!(first.text, again.text);
    assert_eq!(first.usage.total_tokens, again.usage.total_tokens);
    assert_eq!(inner.calls(), 1);
    // anything that changes the request changes the answer
    cached.run(prompt("what is go?")).await.unwrap();
    cached
        .run(Prompt::new(
            "what is rust?",
            PromptConfig::builder()
                .system_prompt("be verbose")
                .temperature(0.0)
                .build(),
        ))
        .await
        .unwrap();
    assert_eq!(inner.calls(), 3);
}

#[tokio::test]
async fn tool_calls_and_json_responses_round_trip() {
    let inner = Arc::new(ScriptedLlm::new(vec![
        Reply::call("search", json!({"q": "x"})),
        Reply::text("{\"a\":1}"),
    ]));
    let cached = CachedLlm::new(
        inner.clone(),
        Arc::new(MemoryCache::new(10)),
        Duration::from_secs(60),
    );
    let r1 = cached.run(prompt("find x")).await.unwrap();
    let r2 = cached.run(prompt("find x")).await.unwrap();
    assert_eq!(r1.tool_calls, r2.tool_calls);
    assert_eq!(r2.tool_calls[0].name, "search");
    let schema = json!({"type": "object"});
    cached
        .run_json(prompt("give json"), schema.clone())
        .await
        .unwrap();
    assert_eq!(
        cached
            .run_json(prompt("give json"), schema)
            .await
            .unwrap()
            .text,
        "{\"a\":1}"
    );
    assert_eq!(inner.calls(), 2);
}

#[tokio::test]
async fn the_policy_decides_what_is_cacheable() {
    let inner = llm(5);
    let cached = CachedLlm::new(
        inner.clone(),
        Arc::new(MemoryCache::new(10)),
        Duration::from_secs(60),
    )
    .when(CacheWhen::ZeroTemperature);
    let warm = || Prompt::new("hi", PromptConfig::builder().temperature(0.9).build());
    cached.run(warm()).await.unwrap();
    cached.run(warm()).await.unwrap();
    assert_eq!(
        inner.calls(),
        2,
        "a warm request is never cached under ZeroTemperature"
    );
    cached.run(prompt("hi")).await.unwrap();
    cached.run(prompt("hi")).await.unwrap();
    assert_eq!(inner.calls(), 3);
}

#[tokio::test(start_paused = true)]
async fn expired_responses_are_asked_for_again() {
    let inner = llm(3);
    let cached = CachedLlm::new(
        inner.clone(),
        Arc::new(MemoryCache::new(10)),
        Duration::from_secs(60),
    );
    cached.run(prompt("q")).await.unwrap();
    tokio::time::sleep(Duration::from_secs(61)).await;
    assert_eq!(cached.run(prompt("q")).await.unwrap().text, "answer 1");
    assert_eq!(inner.calls(), 2);
}

#[tokio::test]
async fn scopes_keep_tenants_apart_on_a_shared_cache() {
    let shared: Arc<dyn Cache> = Arc::new(MemoryCache::new(100));
    let inner = Arc::new(ScriptedLlm::new(vec![
        Reply::text("acme's answer"),
        Reply::text("globex's answer"),
    ]));
    let acme = CachedLlm::new(inner.clone(), shared.clone(), Duration::from_secs(60))
        .scope(Scope::global().tenant("acme"));
    let globex = CachedLlm::new(inner.clone(), shared.clone(), Duration::from_secs(60))
        .scope(Scope::global().tenant("globex"));
    assert_eq!(
        acme.run(prompt("pricing?")).await.unwrap().text,
        "acme's answer"
    );
    assert_eq!(
        globex.run(prompt("pricing?")).await.unwrap().text,
        "globex's answer",
        "same question, other tenant: not shared"
    );
    assert_eq!(
        acme.run(prompt("pricing?")).await.unwrap().text,
        "acme's answer"
    );
    assert_eq!(acme.clear().await, 1);
    assert_eq!(shared.stats().entries, 1, "only acme's entry went");
}

#[tokio::test]
async fn simultaneous_identical_calls_hit_the_model_once() {
    let inner = llm(5);
    let cached = Arc::new(CachedLlm::new(
        inner.clone(),
        Arc::new(MemoryCache::new(10)),
        Duration::from_secs(60),
    ));
    let rs = futures_util::future::join_all((0..6).map(|_| {
        let c = cached.clone();
        async move { c.run(prompt("same")).await.unwrap().text }
    }))
    .await;
    assert!(rs.iter().all(|t| t == "answer 0"));
    assert_eq!(inner.calls(), 1);
}

#[tokio::test]
async fn failures_are_not_cached() {
    let inner = Arc::new(
        ScriptedLlm::new(vec![])
            .then_fail("down")
            .then(Reply::text("recovered")),
    );
    let cached = CachedLlm::new(
        inner.clone(),
        Arc::new(MemoryCache::new(10)),
        Duration::from_secs(60),
    );
    assert!(cached.run(prompt("q")).await.is_err());
    assert_eq!(cached.run(prompt("q")).await.unwrap().text, "recovered");
}

#[tokio::test]
async fn a_cached_answer_streams_as_one_chunk() {
    use futures_util::StreamExt;
    let inner = llm(2);
    let cached = CachedLlm::new(
        inner.clone(),
        Arc::new(MemoryCache::new(10)),
        Duration::from_secs(60),
    );
    cached.run(prompt("q")).await.unwrap();
    let chunks: Vec<_> = cached.stream(prompt("q")).await.unwrap().collect().await;
    assert_eq!(chunks.len(), 1);
    let c = chunks[0].as_ref().unwrap();
    assert!(c.done && c.delta == "answer 0");
    assert_eq!(inner.calls(), 1);
}

// ---- semantic

struct BagEmbedder;

#[async_trait]
impl EmbeddingModel for BagEmbedder {
    fn model(&self) -> &str {
        "bag"
    }
    async fn batch_embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, ModelError> {
        Ok(texts
            .iter()
            .map(|t| {
                let mut v = vec![0f32; 64];
                for w in t
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| w.len() > 1)
                {
                    let h = w
                        .to_lowercase()
                        .bytes()
                        .fold(5381u64, |h, b| h.wrapping_mul(33) ^ b as u64);
                    v[(h as usize) % 64] += 1.0;
                }
                v
            })
            .collect())
    }
}

#[tokio::test]
async fn similar_questions_reuse_an_answer_only_in_the_same_context() {
    let inner = llm(5);
    let cached = CachedLlm::new(
        inner.clone(),
        Arc::new(MemoryCache::new(10)),
        Duration::from_secs(60),
    )
    .semantic(Semantic {
        embedder: Arc::new(BagEmbedder),
        threshold: 0.8,
        max_entries: 100,
    });
    cached
        .run(prompt("how do I reset my password"))
        .await
        .unwrap();
    // same words in a different order: not an exact match, but semantically the same
    let r = cached
        .run(prompt("reset my password, how do I"))
        .await
        .unwrap();
    assert_eq!(r.text, "answer 0");
    assert_eq!(cached.semantic_hits(), 1);
    assert_eq!(inner.calls(), 1);
    // a different question is a miss
    cached
        .run(prompt("what is the refund policy"))
        .await
        .unwrap();
    assert_eq!(inner.calls(), 2);
    // same question under different instructions is a different context
    let other = Prompt::new(
        "reset my password, how do I",
        PromptConfig::builder()
            .system_prompt("be rude")
            .temperature(0.0)
            .build(),
    );
    cached.run(other).await.unwrap();
    assert_eq!(inner.calls(), 3);
}

// ---- tools

#[derive(Deserialize, JsonSchema)]
struct Lookup {
    #[allow(dead_code)]
    id: u32,
}

fn counted_tool(counter: Arc<AtomicUsize>, read_only: bool) -> Arc<dyn Tool> {
    let t = FnTool::new("lookup", "Looks up a record", move |a: Lookup| {
        let c = counter.clone();
        async move {
            Ok::<_, ToolError>(format!(
                "record {} #{}",
                a.id,
                c.fetch_add(1, Ordering::SeqCst)
            ))
        }
    });
    Arc::new(if read_only { t.read_only() } else { t })
}

fn ctx(tenant: &str, user: &str) -> ToolContext {
    ToolContext::default().with_principal(
        ruxiq_tools::Principal::superuser()
            .tenant(tenant)
            .subject(user),
    )
}

#[tokio::test]
async fn tool_results_are_cached_per_arguments_and_scope() {
    let n = Arc::new(AtomicUsize::new(0));
    let tool = CachedTool::new(
        counted_tool(n.clone(), true),
        Arc::new(MemoryCache::new(10)),
        Duration::from_secs(60),
    )
    .unwrap()
    .share(Share::Tenant);
    let a = tool
        .call(&ctx("acme", "u1"), json!({"id": 1}))
        .await
        .unwrap()
        .to_model_text();
    assert_eq!(
        tool.call(&ctx("acme", "u2"), json!({"id": 1}))
            .await
            .unwrap()
            .to_model_text(),
        a,
        "same tenant shares"
    );
    assert_eq!(n.load(Ordering::SeqCst), 1);
    tool.call(&ctx("acme", "u1"), json!({"id": 2}))
        .await
        .unwrap();
    tool.call(&ctx("globex", "u1"), json!({"id": 1}))
        .await
        .unwrap();
    assert_eq!(
        n.load(Ordering::SeqCst),
        3,
        "other arguments and other tenants miss"
    );

    let per_user = CachedTool::new(
        counted_tool(n.clone(), true),
        Arc::new(MemoryCache::new(10)),
        Duration::from_secs(60),
    )
    .unwrap()
    .share(Share::User);
    per_user
        .call(&ctx("acme", "u1"), json!({"id": 1}))
        .await
        .unwrap();
    per_user
        .call(&ctx("acme", "u2"), json!({"id": 1}))
        .await
        .unwrap();
    assert_eq!(n.load(Ordering::SeqCst), 5);
}

#[tokio::test]
async fn unsafe_tools_cannot_be_cached_by_accident_and_errors_are_not_cached() {
    let n = Arc::new(AtomicUsize::new(0));
    assert!(
        CachedTool::new(
            counted_tool(n.clone(), false),
            Arc::new(MemoryCache::new(10)),
            Duration::from_secs(60)
        )
        .is_err()
    );
    assert!(
        CachedTool::force(
            counted_tool(n, false),
            Arc::new(MemoryCache::new(10)),
            Duration::from_secs(60)
        )
        .spec()
        .name
            == "lookup"
    );

    let fails = Arc::new(AtomicUsize::new(0));
    let f = fails.clone();
    let flaky: Arc<dyn Tool> = Arc::new(
        FnTool::new("flaky", "Fails first", move |_: Lookup| {
            let f = f.clone();
            async move {
                if f.fetch_add(1, Ordering::SeqCst) == 0 {
                    Err(ToolError::failed("first call fails"))
                } else {
                    Ok("fine".to_string())
                }
            }
        })
        .read_only(),
    );
    let cached = CachedTool::new(
        flaky,
        Arc::new(MemoryCache::new(10)),
        Duration::from_secs(60),
    )
    .unwrap();
    assert!(
        cached
            .call(&ToolContext::default(), json!({"id": 1}))
            .await
            .is_err()
    );
    assert_eq!(
        cached
            .call(&ToolContext::default(), json!({"id": 1}))
            .await
            .unwrap()
            .to_model_text(),
        "fine"
    );
}

#[tokio::test]
async fn a_new_version_retires_old_results() {
    let n = Arc::new(AtomicUsize::new(0));
    let cache: Arc<dyn Cache> = Arc::new(MemoryCache::new(10));
    let v1 = CachedTool::new(
        counted_tool(n.clone(), true),
        cache.clone(),
        Duration::from_secs(60),
    )
    .unwrap()
    .version("2024-01");
    let v2 = CachedTool::new(
        counted_tool(n.clone(), true),
        cache.clone(),
        Duration::from_secs(60),
    )
    .unwrap()
    .version("2024-02");
    v1.call(&ToolContext::default(), json!({"id": 1}))
        .await
        .unwrap();
    v2.call(&ToolContext::default(), json!({"id": 1}))
        .await
        .unwrap();
    assert_eq!(n.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_cached_tool_works_in_a_registry_with_validation_intact() {
    let n = Arc::new(AtomicUsize::new(0));
    let reg = ruxiq_tools::ToolRegistry::new();
    reg.register(Arc::new(
        CachedTool::new(
            counted_tool(n.clone(), true),
            Arc::new(MemoryCache::new(10)),
            Duration::from_secs(60),
        )
        .unwrap(),
    ))
    .unwrap();
    let c = ToolContext::default();
    reg.execute("lookup", json!({"id": 7}), &c).await.unwrap();
    reg.execute("lookup", json!({"id": 7}), &c).await.unwrap();
    assert_eq!(n.load(Ordering::SeqCst), 1);
    assert!(matches!(
        reg.execute("lookup", json!({"id": "x"}), &c).await,
        Err(ToolError::InvalidInput(_))
    ));
}

#[tokio::test]
async fn tool_results_are_private_to_the_user_by_default() {
    let n = Arc::new(AtomicUsize::new(0));
    let tool = CachedTool::new(
        counted_tool(n.clone(), true),
        Arc::new(MemoryCache::new(10)),
        Duration::from_secs(60),
    )
    .unwrap();
    tool.call(&ctx("acme", "u1"), json!({"id": 1}))
        .await
        .unwrap();
    tool.call(&ctx("acme", "u1"), json!({"id": 1}))
        .await
        .unwrap();
    assert_eq!(n.load(Ordering::SeqCst), 1);
    tool.call(&ctx("acme", "u2"), json!({"id": 1}))
        .await
        .unwrap();
    assert_eq!(
        n.load(Ordering::SeqCst),
        2,
        "another user in the same tenant must not get u1's cached result"
    );
}

#[tokio::test]
async fn the_memory_cache_passes_the_cache_suite() {
    ruxiq_testkit::conformance::cache(|| async { MemoryCache::new(1000) }).await;
}
