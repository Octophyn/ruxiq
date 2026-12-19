# `ruxiq-cache` — caching model calls, tool results and retrievals

The three most expensive repeatable things in an agent system are **model calls**, **tool calls** (slow APIs, paid APIs) and **retrievals**. This crate puts a
cache in front of each, with one rule above all: **a cache must never serve one tenant's or user's data to another.** Every key carries a `Scope`.

- Crate: `ruxiq-cache` · umbrella features: `cache`, `cache-rag`
- Cargo feature: `rag` (`CachedRetriever`)
- Depends on: `ruxiq-models`, `ruxiq-tools` (and `ruxiq-rag` with `rag`)
- Embedding caching lives in `ruxiq-rag` (`CachedEmbedder`); enrichment caching too.

## Contents

1. [The cache store](#the-cache-store)
2. [Scopes and keys](#scopes-and-keys)
3. [`CachedLlm`: exact and semantic response caching](#cachedllm-exact-and-semantic-response-caching)
4. [`CachedTool`](#cachedtool)
5. [`CachedRetriever`](#cachedretriever)
6. [`Flight`: de-duplicating concurrent work](#flight-de-duplicating-concurrent-work)
7. [Custom backends (Redis, database)](#custom-backends-redis-database)
8. [What to cache, what not to](#what-to-cache-what-not-to)
9. [Production notes](#production-notes)

## The cache store

`Cache` is a small async trait over JSON values with expiry: `get`, `peek` (uncounted get), `put(key, value, ttl)`, `invalidate(key)`,
`invalidate_prefix(prefix)` (retire a whole layer, tenant or user at once), `stats()`.

`MemoryCache::new(max_entries)` is the in-process implementation: least-recently-used eviction, per-entry expiry, shared by cloning the `Arc`.
`CacheStats { hits, misses, inserts, evictions, expired, entries }` with `hit_rate()`.

```rust
use std::sync::Arc;
use ruxiq_cache::{Cache, MemoryCache};

let cache: Arc<dyn Cache> = Arc::new(MemoryCache::new(10_000));
cache.put("greeting", serde_json::json!("hello"), Some(std::time::Duration::from_secs(60))).await;
assert_eq!(cache.get("greeting").await, Some(serde_json::json!("hello")));
println!("hit rate {:.0}%", cache.stats().hit_rate() * 100.0);
```

One cache can back all three wrappers (keys are namespaced by layer: `llm:…`, `tool:<name>`, `rag:<retriever>`), which also lets `invalidate_prefix("tool:search/acme")` retire one tool's entries for one tenant.

## Scopes and keys

`Scope` says who an entry may be shared with: `Scope::global().tenant("acme").user("alice").version("v3")`. Its `path()` (`tenant/user/version`, `-` for unset) is part of every key, so
entries under different scopes can never collide. `version` is your invalidation lever: bump it when the underlying data, prompt or model changes and the old
entries simply stop matching (they expire on their own). `key(layer, &scope, &parts)` builds a key; `canonical(&json)` renders JSON with sorted keys so equal values hash equally.

```rust
use ruxiq_cache::{Scope, key};

let scope = Scope::global().tenant("acme").version("2025-06");
let k = key("tool", &scope, &["search_docs", r#"{"q":"refund policy"}"#]);
println!("{k}");   // tool/acme/-/2025-06/<hash>   (layer, then the scope path, then a hash of the parts)
```

## `CachedLlm`: exact and semantic response caching

`CachedLlm::new(inner, cache, ttl)` is itself an `LLM`, so it drops in anywhere (agents, RAG, routers). An **exact** repeat — same model, instructions, tools,
conversation and sampling settings — is answered from the cache; identical concurrent requests share one model call (`Flight`).

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_cache::{CacheWhen, CachedLlm, MemoryCache, Scope};
use ruxiq_models::llm::LLM;

let cache = Arc::new(MemoryCache::new(5_000));
let inner: Arc<dyn LLM> = Arc::new(ScriptedLlm::new(vec![]));

let llm = CachedLlm::new(inner, cache, Duration::from_secs(3600))
    .scope(Scope::global().tenant("acme"))          // one CachedLlm per tenant if answers must not be shared
    .when(CacheWhen::ZeroTemperature);               // default policy shown below

let agent = Agent::builder(Arc::new(llm)).build()?;
```

| `CacheWhen` | Caches |
|---|---|
| `Always` | every request |
| `ZeroTemperature` | only `temperature == 0` requests, where the same input *should* give the same answer anyway |
| `TemperatureAtMost(t)` | requests with a temperature set and ≤ `t` |

Rules of thumb: cache deterministic work (classification, extraction, rewriting, summaries, FAQ-style answers). Do **not** cache creative generation where users expect variety,
or anything whose correct answer depends on state the prompt does not contain (time, account data). Responses that contain tool calls are cached and replayed as they are; the tool
runs again when the agent executes the call — only the *model decision* is cached.

**Semantic caching** answers questions that are *close to* ones already answered, using embeddings — good for support bots where users phrase the same question many ways, dangerous if the
threshold is loose, because a wrong reuse is worse than a miss:

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_cache::{CachedLlm, MemoryCache, Semantic};
use ruxiq_testkit::HashEmbedder;

let llm = CachedLlm::new(Arc::new(ScriptedLlm::new(vec![])), Arc::new(MemoryCache::new(5_000)), Duration::from_secs(3600))
    .semantic(Semantic { embedder: Arc::new(HashEmbedder::new(256)), threshold: 0.95, max_entries: 2_000 });
println!("answered semantically so far: {}", llm.semantic_hits());
```

The semantic layer only matches within the same scope **and** the same context (instructions, tools, earlier conversation), comparing the final user question. Start at 0.95+ and
review hits (`semantic_hits()`) against a sample before loosening. `clear()` drops everything this model's scope cached.

**Streaming** calls pass through: a cached answer is replayed as a single chunk, but streamed answers are not recorded.

## `CachedTool`

Wrap a tool to remember its results. Only for tools whose result depends on their arguments alone: read-only lookups, searches, idempotent fetches. Wrapping a tool that
is not marked `read_only` or `idempotent` is **refused** (`CachedTool::new` returns an error) unless you use `CachedTool::force` and take responsibility. **Failures are never cached.**

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_cache::{CachedTool, MemoryCache, Share};
use ruxiq_tools::{FnTool, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Deserialize, JsonSchema)]
struct Q { query: String }

let slow_search = Arc::new(FnTool::new("search", "Slow paid search API.", |q: Q| async move { Ok::<_, ToolError>(format!("results for {}", q.query)) }).read_only());

let cached = CachedTool::new(slow_search, Arc::new(MemoryCache::new(2_000)), Duration::from_secs(900))?
    .share(Share::Tenant)        // who may share results: Everyone (public data) | Tenant | User (default, safest)
    .version("catalog-v7");      // bump when the data behind the tool changes
// registry.register(Arc::new(cached))?;
```

| `Share` | Reuse across |
|---|---|
| `User` (default) | only the same user |
| `Tenant` | callers in the same tenant |
| `Everyone` | everyone — public data only |

The key covers the tool name, version, canonical arguments and the share scope taken from the call's `Principal`. The wrapper **is** the tool, so permissions, schema validation, approvals and guards in the registry/agent still run first on every call; only the tool's own execution is skipped on a hit.

## `CachedRetriever`

With feature `rag`, `ruxiq_cache::CachedRetriever::new(inner, cache, ttl)` remembers retrieval results. The key covers query text, `top_k`, filter, min score **and the caller's access context**, so
one user's results are never served to another. Call `invalidate()` after ingesting or deleting documents (or version the scope).

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_cache::{CachedRetriever, MemoryCache, Scope};
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::{InMemoryVectorStore, KnowledgeBase};

let kb = KnowledgeBase::new(Arc::new(HashEmbedder::new(256)), Arc::new(InMemoryVectorStore::new()))?;
let cached = CachedRetriever::new(kb.retriever(), Arc::new(MemoryCache::new(10_000)), Duration::from_secs(300))
    .scope(Scope::global().tenant("acme"));
// after an ingestion run:
let dropped = cached.invalidate().await;
println!("dropped {dropped} cached retrievals");
```

(`ruxiq-rag` also has a simpler built-in `CachedRetriever` with its own TTL map and stats; use this one when you want one cache backend — e.g. Redis — shared with LLM and tool caching.)

## `Flight`: de-duplicating concurrent work

`Flight::get_or_compute(cache, key, ttl, compute)` makes identical concurrent requests share one computation: the first computes, the rest wait and reuse the result (the cache is re-checked
with `peek`, so waiting does not skew the stats). It returns `(value, was_cached)`. The wrappers use it internally; use it directly for your own expensive, cacheable work.

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_cache::{Flight, MemoryCache};

let cache = MemoryCache::new(100);
let flight = Flight::new();
let (value, cached) = flight
    .get_or_compute(&cache, "report/2025-06", Some(Duration::from_secs(600)), || async { Ok::<_, std::convert::Infallible>(serde_json::json!({"rows": 42})) })
    .await?;
println!("{value} (cached: {cached})");
let _ = Arc::new(flight);
```

## Custom backends (Redis, database)

Implement `Cache` and everything above works over it, including across processes:

```rust,items
use std::time::Duration;
use async_trait::async_trait;
use ruxiq_cache::{Cache, CacheStats};
use serde_json::Value;

pub struct RedisCache { /* connection pool */ }

#[async_trait]
impl Cache for RedisCache {
    async fn get(&self, _key: &str) -> Option<Value> { None /* GET key → parse JSON; treat errors as a miss */ }
    async fn put(&self, _key: &str, _value: Value, _ttl: Option<Duration>) { /* SET key json EX ttl; ignore errors (a cache failing must not fail the request) */ }
    async fn invalidate(&self, _key: &str) -> bool { false /* DEL */ }
    async fn invalidate_prefix(&self, _prefix: &str) -> usize { 0 /* SCAN MATCH prefix* + UNLINK, in batches */ }
    fn stats(&self) -> CacheStats { CacheStats::default() }
}
```

Check a backend with `ruxiq_testkit::conformance::cache` (feature `cache`); override `peek` so it does not count towards the statistics (the default calls `get`). The contract: **a cache failure is a miss, never an error.** Keep values small (they are JSON), set TTLs on every `put`, and make `invalidate_prefix` safe on large keyspaces (SCAN, not KEYS).

## What to cache, what not to

| Cache it | Don't |
|---|---|
| Deterministic LLM calls (extraction, classification, rewriting) | Creative generation, anything meant to vary |
| Read-only tool lookups (search, catalog, FX rates) with a sensible TTL | Tools with side effects, or results depending on hidden state (time, balances) |
| Retrievals over slowly changing corpora | Retrievals when documents change continuously and freshness is critical |
| Embeddings (in `ruxiq-rag`) | — |
| Results shared only within the right scope | Anything per-user under a shared scope |

## Production notes

- **Scope is a security boundary.** Pick `Share` and `Scope` deliberately; the safe defaults (`User`, per-tenant `CachedLlm`) trade hit rate for isolation.
- **Set TTLs from data freshness**, not from convenience. Add a `version` you can bump on deploys that change prompts, tools or data.
- **Watch the hit rate** (`stats()`): a cache with a 2% hit rate is cost without benefit. Keep `max_entries` bounded.
- **Invalidate on writes**: after ingestion (`invalidate()`), after a tool's data changes (`version`), after a prompt change (new scope version).
- **Cached outputs bypass guards that ran on the original** only if you cache *below* them: place `CachedLlm` underneath the agent (guards still check each use), not above a whole guarded run.
- **Semantic caching is a quality risk.** Evaluate it with `ruxiq-eval` before enabling in front of users.
