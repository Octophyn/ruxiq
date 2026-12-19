# `ruxiq-store-postgres` — shared state for many pods

The SQLite and file stores keep state on one machine. When several API pods and workers must share approvals, runs, memories, jobs and caches, use PostgreSQL. One `PostgresStore` implements every durable store trait over a single connection pool:

| Trait | Crate | Table(s) | Notes |
|---|---|---|---|
| `RunStore` | `ruxiq-agent` | `ruxiq_runs`, `ruxiq_run_cancels` | Includes the cross-instance **cancel** flag. |
| `MemoryStore` | `ruxiq-memory` | `ruxiq_memories` | Primary key `(tenant, id)`. |
| `JobStore` | `ruxiq-worker` | `ruxiq_jobs` | Claims use row locks (`FOR UPDATE SKIP LOCKED`): any number of workers on any number of hosts share one queue. |
| `StateStore` | `ruxiq-workflow` | `ruxiq_workflow_states` | |
| `CheckpointStore` | `ruxiq-graph` | `ruxiq_graph_checkpoints` | One row per step of a thread; delete threads you no longer need. |
| `Cache` | `ruxiq-cache` | `ruxiq_cache` | Expiry uses the **database clock**, so hosts with skewed clocks agree. |
| `SessionStore` | `ruxiq-session` | `ruxiq_sessions`, `ruxiq_session_events`, `ruxiq_session_scopes` | Commits check the version under a row lock; `user:`/`app:` state is merged key by key. |
| `ArtifactStore` | `ruxiq-session` | `ruxiq_artifacts` | One row per version. Keep artifacts small here (the default limit is 8 MiB); use `ObjectStoreArtifacts` for large files. |
| `TaskStore` (feature `a2a`) | `ruxiq-a2a` | `ruxiq_a2a_tasks`, `ruxiq_a2a_contexts` | `take_context` deletes and returns in one statement, so one instance answers each approval. |
| `RateLimitBackend` | `ruxiq-tools` | `ruxiq_rate_buckets`, `ruxiq_breakers` | Token buckets and circuit breakers shared by every process: tool limits, `RequestLimiter`, model-call limits. |
| `VectorStore` via `db.vectors(name)` (feature `rag`) | `ruxiq-rag` | `ruxiq_vec_<name>`, `ruxiq_vector_collections` | pgvector with an HNSW index. |
| `KeywordIndex` via `db.keywords(name)` (feature `rag`) | `ruxiq-rag` | `ruxiq_keyword_chunks`, `ruxiq_keyword_collections` | Full-text search (`tsvector`, GIN index). |
| `GraphStore` via `db.graph_chunks(name)` (feature `rag`) | `ruxiq-rag` | `ruxiq_graph_chunks` | Entity-graph facts for `PersistentGraph`. |

- Crate: `ruxiq-store-postgres` · umbrella feature: `store-postgres` (with `a2a`, also the A2A task store; with `rag`, the retrieval stores)
- Cargo features: `a2a` (`TaskStore` for `ruxiq-a2a`), `rag` (`PgVectorStore`, `PgKeywordIndex`, `PgGraphStore` for `ruxiq-rag`)

## Contents

1. [Connecting](#connecting)
2. [Wiring it into an application](#wiring-it-into-an-application)
3. [Retrieval: pgvector, full text and the entity graph](#retrieval-pgvector-full-text-and-the-entity-graph)
4. [Shared rate limits and circuit breakers](#shared-rate-limits-and-circuit-breakers)
5. [Schema and migrations](#schema-and-migrations)
6. [Guarantees](#guarantees)
7. [Cross-instance cancel](#cross-instance-cancel)
8. [Testing against a real database](#testing-against-a-real-database)
9. [Writing your own backend](#writing-your-own-backend)
10. [Production notes](#production-notes)

## Connecting

```rust
use std::time::Duration;
use ruxiq_store_postgres::PostgresStore;

// Connects and creates the tables if they are missing. Safe to call from every pod at start-up.
let store = PostgresStore::connect("postgres://ruxiq:secret@db.internal:5432/ruxiq?sslmode=require").await?;

// A schema of its own, pool size, timeout, and a private certificate authority:
let store = PostgresStore::builder("postgres://ruxiq:secret@db.internal/ruxiq")
    .schema("ruxiq")
    .max_connections(32)
    .timeout(Duration::from_secs(5))
    .root_certificates(std::fs::read("/etc/ruxiq/db-ca.pem")?)
    .connect()
    .await?;
```

### TLS

| `sslmode` | Behaviour |
|---|---|
| `disable` | No TLS. |
| `prefer` (default) | TLS if the server offers it, otherwise plaintext. |
| `require` | TLS or fail. |
| `verify-ca`, `verify-full` | Accepted, and behave like `require`. |

Whenever TLS is used the server's certificate **and host name are verified**, which is stricter than `libpq`'s `prefer` and `require`: a self-signed or private-authority certificate is refused until you trust it. Across a network use `require`, because `prefer` can be downgraded by an attacker who answers "no TLS".

Certificates are checked against the system trust store. For a private authority (most managed databases) add `?sslrootcert=/path/ca.pem` to a `postgres://` URL or call `root_certificates`; then only that authority is trusted. For client certificates or another connector, build a `deadpool_postgres::Pool` yourself and use `PostgresStore::from_pool`.

### Timeouts

Waiting for a pooled connection, opening one and recycling one each give up after 10 seconds (`builder(..).timeout(..)`), so an unreachable database produces errors, not hung requests. Add `statement_timeout` through the URL's `options` parameter if you want to bound queries too.

## Wiring it into an application

The same `Arc<PostgresStore>` serves every role:

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_cache::{CachedLlm, CacheWhen};
use ruxiq_memory::MemoryManager;
use ruxiq_store_postgres::PostgresStore;
use ruxiq_worker::WorkerPool;
use ruxiq_workflow::Engine;

let store = Arc::new(PostgresStore::connect("postgres://ruxiq:secret@db.internal/ruxiq").await?);
let llm = Arc::new(ScriptedLlm::new(vec![]));

// runs (and approvals, and cancel requests) are visible to every pod
let agent = Arc::new(Agent::builder(llm.clone()).run_store(store.clone()).build()?);
// memories shared by every pod
let memory = MemoryManager::new(store.clone());
// one queue for every worker process
let pool = WorkerPool::builder(store.clone()).agent("support", agent.clone()).workers(8).start()?;
// workflow state that survives restarts and moves between pods
let engine = Engine::new().store(store.clone());
// a cache every pod shares
let cached = CachedLlm::new(llm, store.clone(), std::time::Duration::from_secs(3600)).when(CacheWhen::ZeroTemperature);
```

With `ruxiq-config`, the `ruxiq` command line does this wiring for you when `store.postgres` is set: every services section
(`[memory]`, `[knowledge]`, `[cache]`, `[sessions]`, `[artifacts]`, `limits.shared`, workflow state) then lives in the database. Your
own programs pass the store to the `Catalog` (`memory_store`, `vector_store`, `keyword_index`, `cache`, `sessions`, `artifacts`, `limits`,
`workflow_store`); see [config](config.md#services-memory-knowledge-cache-sessions-artifacts).

## Retrieval: pgvector, full text and the entity graph

With the `rag` feature the store holds whole knowledge bases, so every pod searches the same index and nothing is rebuilt on start.
Each collection is named `[a-z0-9_]{1,48}`; each store can be narrowed to a tenant (`.tenant("acme")`), and tenants never see each other's rows.

```rust
use std::sync::Arc;
use ruxiq_rag::KnowledgeBase;
use ruxiq_store_postgres::PostgresStore;
use ruxiq_testkit::HashEmbedder;

let db = PostgresStore::connect("postgres://ruxiq:secret@db.internal/ruxiq").await?;
let vectors = db.vectors("handbook").await?.tenant("acme");
let keywords = db.keywords("handbook")?.language("english").tenant("acme");
let kb = KnowledgeBase::new(Arc::new(HashEmbedder::new(256)), Arc::new(vectors))?
    .with_hybrid_search(Arc::new(keywords));
let _ = kb;
```

- **`PgVectorStore`** creates the `vector` extension if it is missing (the database user needs the right to, or create it once as an
  administrator) and the collection's table on the first upsert, sized to the embedding. Embeddings up to 2,000 dimensions get an HNSW
  cosine index; up to 4,000, an HNSW index over a half-precision copy; larger ones are searched exactly (no index). The embedding model
  and dimension are recorded per collection, and a different model is refused (migrate with `reembed`). Filters run in SQL over the
  metadata (`jsonb`). With pgvector 0.8 or newer, filtered searches use iterative index scans, so a selective filter still returns
  `top_k` hits; older versions may return fewer.
- **`PgKeywordIndex`** keeps a `tsvector` per chunk with a GIN index and ranks with `ts_rank_cd`. `.language(..)` is any PostgreSQL
  text-search configuration (default `simple`: no stemming, works for every language); a collection keeps the language it was created
  with, and a different one is refused. Query words are matched as plain words, never as query syntax.
- **`PgGraphStore`** stores the entity and relation facts of each chunk for `PersistentGraph`
  ([rag](rag.md#graph-link-temporal-sql-and-iterative-retrieval)); `reload()` picks up what other pods ingested.

## Shared rate limits and circuit breakers

`PostgresStore` implements `ruxiq_tools::RateLimitBackend`, so a budget ("5 calls a second to the payments API", "trip the breaker after
3 failures") holds across every process instead of per process:

```rust
use std::sync::Arc;
use ruxiq_sec::RequestLimiter;
use ruxiq_store_postgres::PostgresStore;
use ruxiq_tools::{RegistryConfig, ToolRegistry};

let db = Arc::new(PostgresStore::connect("postgres://ruxiq:secret@db.internal/ruxiq").await?);
let tools = ToolRegistry::with_limits(RegistryConfig::default(), db.clone());
let per_user = RequestLimiter::new(2.0, 10).backend(db.clone());
// agents: Agent::builder(llm).model_rate_limit("openai", 50.0, 100).limits(db.clone())
let _ = (tools, per_user);
```

Buckets refill by the **database clock** and are updated under a row lock, so concurrent pods never over-grant. Breakers open after the
configured failures; after the cooldown exactly one process gets the half-open trial, and a trial that never reports back is released
after another cooldown. If the database cannot be reached, limits **fail open** (the call proceeds and a warning is logged): an outage
of the limiter does not become an outage of the application. `purge_rate_limits(idle)` removes buckets and breakers unused for `idle`.

## Schema and migrations

`PostgresStore::migrate()` (called by every constructor) creates the tables and indexes with `CREATE … IF NOT EXISTS`, under an advisory lock so several pods starting together do not collide. It never alters or drops anything. Tables are named
`ruxiq_*`; pass a schema to keep them apart from your own. There is no automatic data migration between SQLite/file stores and Postgres: drain the queue and finish approvals first, or copy rows by id with the store traits
(`list` + `load` + `save`).

Each knowledge-base collection gets its own `ruxiq_vec_<name>` table; the other retrieval tables are shared and keyed by collection
and tenant. `PostgresStore::purge_expired_cache()` removes expired cache rows (expired entries are also ignored on read and dropped lazily); run it from a periodic task. `JobStore::purge(cutoff)` removes old finished jobs.

## Guarantees

- **Jobs**: at-least-once delivery with leases, exactly like the SQLite store. A claim locks one row and re-checks it, so two workers never receive the same job, and a worker holding a row never blocks the others (they skip to the next candidate). Ids are unique across processes and hosts.
- **Idempotent enqueue**: the unique `idem` column makes a repeated key return the existing job, atomically.
- **Isolation**: every memory is keyed by `(tenant, id)`; tenants never see each other's rows through the store API.
- **Cache failures are misses**: a database error on get/put is logged and never fails the request.
- **Times**: job times come from the caller's clock (as in `ruxiq-worker` generally); run your hosts with NTP. Cache TTLs use the database clock.

## Cross-instance cancel

`RunStore::request_cancel(run_id)` writes a flag in `ruxiq_run_cancels`; the instance that is executing the run polls it about every half second and cancels the run locally. `Agent::request_cancel`, the HTTP `…/cancel` endpoint and gRPC `Cancel` use it when the run is not executing in the receiving
process, so any pod can cancel a run that another pod is executing. The flag is cleared when read (and when the run stops), so a late request cannot cancel a later continuation of the run.

## Testing against a real database

The tests run the shared conformance suites from `ruxiq-testkit` plus scenarios with several independent clients (two worker pods over one database, a cancel travelling between two agent instances), TLS against a server that refuses plaintext, and the CLI against the database. They are skipped without a server. One script starts both servers (podman or docker, and openssl), runs the tests and removes the containers:

```sh
scripts/test-postgres.sh
```

To use a server of your own, set `RUXIQ_TEST_POSTGRES=postgres://user:password@host/db` (and for TLS `RUXIQ_TEST_POSTGRES_TLS` plus `RUXIQ_TEST_POSTGRES_CA`). Each scenario uses a schema of its own and leaves it behind, so point it at a throw-away database.

## Writing your own backend

Any other database works the same way: implement the traits and run the suites against it. The suites are ordinary async functions that take a factory returning an **empty** store:

```rust,ignore
#[tokio::test]
async fn my_job_store_conforms() {
    ruxiq_testkit::conformance::job_store(|| async { MyJobStore::connect_to_an_empty_database().await }).await;
}
```

For `JobStore` the state transitions are shared: `ruxiq_worker::ops` (`try_claim`, `heartbeat`, `complete`, `fail`, `release`, `cancel`, …) are public so a backend only has to provide atomic load/lock/save around them, as this crate does, and `ruxiq_worker::new_job` builds jobs with process-unique ids.

## Production notes

- **Pool size**: each in-flight store call uses a connection; `max_connections` ≥ (workers + expected concurrent API requests that touch state). With a pooler such as PgBouncer use **session** pooling, or run `migrate()` through a direct connection first: it takes a session-level advisory lock, and `with_schema` sets `search_path` as a connection start-up option, which some poolers reject.
- **Back up the database**: queued jobs, pending approvals and memories live there now.
- **Run-state size**: a `RunState` is stored as `jsonb` and rewritten after every step; very long conversations make large rows. Use `summarize_over` and prune finished runs (`RunStore::delete`).
- **Index maintenance**: `ruxiq_jobs` is small if you `purge` finished jobs regularly; `ruxiq_cache` benefits from `purge_expired_cache`, the limit tables from `purge_rate_limits`.
- **Vectors**: HNSW indexes build in memory; raise `maintenance_work_mem` before large first ingests. Search widens `hnsw.ef_search` to `top_k` (at least 40) per query.
- **Failover**: connection errors surface as store errors; the worker pool retries on its next poll and leases protect in-flight jobs. Use a managed Postgres with automatic failover, and keep leases comfortably longer than a failover.
