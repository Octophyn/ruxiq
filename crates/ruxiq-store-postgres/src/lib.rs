//! PostgreSQL backends for Ruxiq, for deployments with several API pods and workers that must share state.
//!
//! One [`PostgresStore`] implements every durable store trait, over one connection pool:
//!
//! | Trait | Crate | Tables |
//! |---|---|---|
//! | [`RunStore`](ruxiq_agent::RunStore) (with cross-instance cancel) | `ruxiq-agent` | `ruxiq_runs`, `ruxiq_run_cancels` |
//! | [`MemoryStore`](ruxiq_memory::MemoryStore) | `ruxiq-memory` | `ruxiq_memories` |
//! | [`JobStore`](ruxiq_worker::JobStore) | `ruxiq-worker` | `ruxiq_jobs` |
//! | [`StateStore`](ruxiq_workflow::StateStore) | `ruxiq-workflow` | `ruxiq_workflow_states` |
//! | [`CheckpointStore`](ruxiq_graph::CheckpointStore) | `ruxiq-graph` | `ruxiq_graph_checkpoints` |
//! | [`Cache`](ruxiq_cache::Cache) | `ruxiq-cache` | `ruxiq_cache` |
//! | [`RateLimitBackend`](ruxiq_tools::RateLimitBackend) (rate limits and circuit breakers) | `ruxiq-tools` | `ruxiq_rate_buckets`, `ruxiq_breakers` |
//! | [`SessionStore`](ruxiq_session::SessionStore) | `ruxiq-session` | `ruxiq_sessions`, `ruxiq_session_events`, `ruxiq_session_scopes` |
//! | [`ArtifactStore`](ruxiq_session::ArtifactStore) | `ruxiq-session` | `ruxiq_artifacts` |
//! | `TaskStore` (feature `a2a`) | `ruxiq-a2a` | `ruxiq_a2a_tasks`, `ruxiq_a2a_contexts` |
//! | `VectorStore` (feature `rag`, [`PostgresStore::vectors`]) | `ruxiq-rag` | `ruxiq_vec_<collection>`, `ruxiq_vector_collections` (pgvector) |
//! | `KeywordIndex` (feature `rag`, [`PostgresStore::keywords`]) | `ruxiq-rag` | `ruxiq_keyword_chunks`, `ruxiq_keyword_collections` |
//! | `GraphStore` (feature `rag`, [`PostgresStore::graph_chunks`]) | `ruxiq-rag` | `ruxiq_graph_chunks` |
//!
//! ```ignore
//! let store = Arc::new(PostgresStore::connect("postgres://user:pw@db/ruxiq").await?);   // creates the tables if missing
//! let agent = Agent::builder(llm).run_store(store.clone()).build()?;
//! let pool = WorkerPool::builder(store.clone()).agent("support", agent).start()?;
//! let memory = MemoryManager::new(store.clone());
//! ```
//!
//! Every store passes the same behaviour suites as the in-memory and SQLite ones
//! (`ruxiq_testkit::conformance`); see `tests/conformance.rs`.
//!
//! TLS
//! * `sslmode` in the URL is `disable`, `prefer` (default: TLS if the server offers it) or `require`. Whenever TLS is
//!   used the server's certificate **and host name are verified** (so `verify-ca` and `verify-full` are accepted and
//!   behave like `require`).
//! * Certificates are checked against the system's trust store. For a private authority (most managed databases) add
//!   `?sslrootcert=/path/ca.pem` to a `postgres://` URL, or use [`PostgresBuilder::root_certificates`]; then only that
//!   authority is trusted.
//! * Client certificates need your own connector: build a pool and use [`PostgresStore::from_pool`].
//!
//! Notes
//! * Waiting for a pooled connection, opening one and recycling one each give up after 10 seconds
//!   ([`PostgresBuilder::timeout`]), so an unreachable database produces errors rather than hung requests.
//! * Jobs are claimed with row locks (`FOR UPDATE SKIP LOCKED`), so any number of workers on any number of hosts can share
//!   one queue; delivery is at-least-once, exactly as with the SQLite store.
//! * Times in jobs are the caller's clock (as everywhere in `ruxiq-worker`); cache expiry uses the **database** clock, so
//!   hosts with skewed clocks agree on what has expired.
//! * Use [`PostgresStore::with_schema`] to keep Ruxiq's tables in their own schema.
#![warn(missing_docs)]

#[cfg(feature = "a2a")]
mod a2a;
mod cache;
mod connect;
mod graph;
mod jobs;
mod limits;
mod memory;
#[cfg(feature = "rag")]
mod rag;
mod runs;
mod session;
mod workflow;

use std::time::Duration;

pub use connect::PostgresBuilder;
use deadpool_postgres::{Pool, PoolError};
#[cfg(feature = "rag")]
pub use rag::{PgGraphStore, PgKeywordIndex, PgVectorStore};

/// What can go wrong connecting or preparing the database.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PgError {
    /// The connection settings are not usable (URL, TLS files, pool size).
    #[error("invalid connection settings: {0}")]
    Config(String),
    /// The server refused a statement or could not be reached.
    #[error("database error: {0}")]
    Database(String),
}

impl From<tokio_postgres::Error> for PgError {
    fn from(e: tokio_postgres::Error) -> Self {
        PgError::Database(e.describe())
    }
}

/// `tokio_postgres::Error` prints just "db error" for server errors; this adds the server's message, detail and SQLSTATE.
pub(crate) trait Describe {
    fn describe(&self) -> String;
}

impl Describe for tokio_postgres::Error {
    fn describe(&self) -> String {
        match self.as_db_error() {
            Some(d) => format!(
                "{} (SQLSTATE {}){}",
                d.message(),
                d.code().code(),
                d.detail().map(|x| format!(": {x}")).unwrap_or_default()
            ),
            None => {
                let mut s = self.to_string();
                let mut src = std::error::Error::source(self);
                while let Some(e) = src {
                    s.push_str(&format!(": {e}"));
                    src = e.source();
                }
                s
            }
        }
    }
}

impl Describe for String {
    fn describe(&self) -> String {
        self.clone()
    }
}

/// A connection pool plus the Ruxiq tables. Cheap to clone; share it as `Arc<PostgresStore>`.
#[derive(Clone)]
pub struct PostgresStore {
    pool: Pool,
    stats: std::sync::Arc<cache::Counters>,
}

const MIGRATIONS: &[&str] = &[
    "CREATE TABLE IF NOT EXISTS ruxiq_runs (id text PRIMARY KEY, data jsonb NOT NULL, updated_at timestamptz NOT NULL DEFAULT now())",
    "CREATE TABLE IF NOT EXISTS ruxiq_run_cancels (run_id text PRIMARY KEY, requested_at timestamptz NOT NULL DEFAULT now())",
    "CREATE TABLE IF NOT EXISTS ruxiq_memories (tenant text NOT NULL, id text NOT NULL, data jsonb NOT NULL, PRIMARY KEY (tenant, id))",
    // the scope as `type:id` (see `Scope::storage_key`), derived from the row so existing rows are covered
    "ALTER TABLE ruxiq_memories ADD COLUMN IF NOT EXISTS scope_key text COLLATE \"C\" GENERATED ALWAYS AS ((data->'scope'->>'type') || ':' || coalesce(data->'scope'->>'id', '')) STORED",
    "CREATE INDEX IF NOT EXISTS ruxiq_memories_scope ON ruxiq_memories (tenant, scope_key)",
    "CREATE TABLE IF NOT EXISTS ruxiq_workflow_states (id text PRIMARY KEY, data jsonb NOT NULL)",
    "CREATE TABLE IF NOT EXISTS ruxiq_jobs (
        ord bigserial NOT NULL,
        id text PRIMARY KEY,
        status text NOT NULL,
        priority integer NOT NULL,
        due_ms bigint NOT NULL,
        created_ms bigint NOT NULL,
        finished_ms bigint,
        idem text UNIQUE,
        data jsonb NOT NULL)",
    "CREATE INDEX IF NOT EXISTS ruxiq_jobs_due ON ruxiq_jobs (status, due_ms)",
    "CREATE INDEX IF NOT EXISTS ruxiq_jobs_finished ON ruxiq_jobs (finished_ms) WHERE finished_ms IS NOT NULL",
    "CREATE TABLE IF NOT EXISTS ruxiq_cache (key text PRIMARY KEY, value jsonb NOT NULL, expires_ms bigint)",
    // `json`, not `jsonb`: model output may contain \u0000, which `jsonb` refuses. Ids compare byte by byte, as elsewhere.
    "CREATE TABLE IF NOT EXISTS ruxiq_graph_checkpoints (
        scope text NOT NULL,
        thread text COLLATE \"C\" NOT NULL,
        seq bigint NOT NULL,
        id text NOT NULL,
        data json NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (scope, thread, seq),
        UNIQUE (scope, thread, id))",
    "CREATE INDEX IF NOT EXISTS ruxiq_cache_expiry ON ruxiq_cache (expires_ms) WHERE expires_ms IS NOT NULL",
    // sessions: `json` for the same reason as checkpoints (state and events hold model output)
    "CREATE TABLE IF NOT EXISTS ruxiq_sessions (
        tenant text COLLATE \"C\" NOT NULL,
        app text COLLATE \"C\" NOT NULL,
        user_id text COLLATE \"C\" NOT NULL,
        id text COLLATE \"C\" NOT NULL,
        version bigint NOT NULL,
        state json NOT NULL,
        run json,
        created_ms bigint NOT NULL,
        updated_ms bigint NOT NULL,
        PRIMARY KEY (tenant, app, user_id, id))",
    "CREATE TABLE IF NOT EXISTS ruxiq_session_events (
        seq bigserial PRIMARY KEY,
        tenant text COLLATE \"C\" NOT NULL,
        app text COLLATE \"C\" NOT NULL,
        user_id text COLLATE \"C\" NOT NULL,
        session text COLLATE \"C\" NOT NULL,
        data json NOT NULL)",
    "CREATE INDEX IF NOT EXISTS ruxiq_session_events_by_session ON ruxiq_session_events (tenant, app, user_id, session, seq)",
    // shared state: user_id '' is the app's, anything else that user's (user ids are never empty)
    "CREATE TABLE IF NOT EXISTS ruxiq_session_scopes (
        tenant text COLLATE \"C\" NOT NULL,
        app text COLLATE \"C\" NOT NULL,
        user_id text COLLATE \"C\" NOT NULL,
        data json NOT NULL,
        PRIMARY KEY (tenant, app, user_id))",
    // artifacts: session '' holds the user's `user:` names (session ids are never empty)
    "CREATE TABLE IF NOT EXISTS ruxiq_artifacts (
        tenant text COLLATE \"C\" NOT NULL,
        app text COLLATE \"C\" NOT NULL,
        user_id text COLLATE \"C\" NOT NULL,
        session text COLLATE \"C\" NOT NULL,
        name text COLLATE \"C\" NOT NULL,
        version bigint NOT NULL,
        mime_type text NOT NULL,
        data bytea NOT NULL,
        created_ms bigint NOT NULL,
        PRIMARY KEY (tenant, app, user_id, session, name, version))",
    // A2A (feature `a2a`); created either way so a deployment can turn the feature on without a migration step
    "CREATE TABLE IF NOT EXISTS ruxiq_a2a_tasks (
        seq bigserial PRIMARY KEY,
        id text COLLATE \"C\" NOT NULL UNIQUE,
        context_id text COLLATE \"C\" NOT NULL,
        data json NOT NULL)",
    "CREATE INDEX IF NOT EXISTS ruxiq_a2a_tasks_context ON ruxiq_a2a_tasks (context_id)",
    "CREATE TABLE IF NOT EXISTS ruxiq_a2a_contexts (id text COLLATE \"C\" PRIMARY KEY, data json NOT NULL)",
    "CREATE TABLE IF NOT EXISTS ruxiq_rate_buckets (key text COLLATE \"C\" PRIMARY KEY, tokens float8 NOT NULL, at timestamptz NOT NULL)",
    "CREATE TABLE IF NOT EXISTS ruxiq_breakers (key text COLLATE \"C\" PRIMARY KEY, failures integer NOT NULL, opened_at timestamptz, trial_until timestamptz)",
    "CREATE TABLE IF NOT EXISTS ruxiq_vector_collections (name text PRIMARY KEY, embedding_model text NOT NULL, dims integer NOT NULL)",
    "CREATE TABLE IF NOT EXISTS ruxiq_keyword_collections (name text PRIMARY KEY, language text NOT NULL)",
    "CREATE TABLE IF NOT EXISTS ruxiq_keyword_chunks (
        collection text COLLATE \"C\" NOT NULL,
        tenant text COLLATE \"C\" NOT NULL,
        id text COLLATE \"C\" NOT NULL,
        doc_id text COLLATE \"C\" NOT NULL,
        chunk json NOT NULL,
        metadata jsonb NOT NULL,
        tsv tsvector NOT NULL,
        PRIMARY KEY (collection, tenant, id)
    )",
    "CREATE INDEX IF NOT EXISTS ruxiq_keyword_chunks_doc ON ruxiq_keyword_chunks (collection, tenant, doc_id)",
    "CREATE INDEX IF NOT EXISTS ruxiq_keyword_chunks_tsv ON ruxiq_keyword_chunks USING gin (tsv)",
    "CREATE TABLE IF NOT EXISTS ruxiq_graph_chunks (
        collection text COLLATE \"C\" NOT NULL,
        tenant text COLLATE \"C\" NOT NULL,
        doc_id text COLLATE \"C\" NOT NULL,
        id text COLLATE \"C\" NOT NULL,
        chunk json NOT NULL,
        PRIMARY KEY (collection, tenant, doc_id, id)
    )",
];

impl PostgresStore {
    /// Connects and creates any missing tables. TLS follows the URL's `sslmode` (default `prefer`); see the crate
    /// documentation.
    pub async fn connect(url: &str) -> Result<Self, PgError> {
        Self::builder(url).connect().await
    }

    /// Like [`connect`](Self::connect) but keeps the tables in `schema` (created if missing). Also useful for test isolation.
    pub async fn with_schema(url: &str, schema: &str) -> Result<Self, PgError> {
        Self::builder(url).schema(schema).connect().await
    }

    /// Connection settings beyond what the URL says: schema, pool size, timeout, trusted certificates.
    pub fn builder(url: impl Into<String>) -> PostgresBuilder {
        PostgresBuilder {
            url: url.into(),
            schema: None,
            max_connections: 16,
            timeout: Duration::from_secs(10),
            root_certificates: None,
        }
    }

    /// Uses a pool you built (a client certificate, a custom connector, …) and creates any missing tables.
    pub async fn from_pool(pool: Pool) -> Result<Self, PgError> {
        let store = Self {
            pool,
            stats: Default::default(),
        };
        store.migrate().await?;
        Ok(store)
    }

    /// Creates the tables and indexes if they do not exist. Safe to run from every process at start-up.
    pub async fn migrate(&self) -> Result<(), PgError> {
        let client = self.client().await.map_err(PgError::Database)?;
        // serialise concurrent migrations from several processes starting together
        client
            .batch_execute("SELECT pg_advisory_lock(1651335799)")
            .await?;
        let result = async {
            for sql in MIGRATIONS {
                client.batch_execute(sql).await?;
            }
            Ok::<_, tokio_postgres::Error>(())
        }
        .await;
        client
            .batch_execute("SELECT pg_advisory_unlock(1651335799)")
            .await?;
        result.map_err(Into::into)
    }

    /// Removes expired cache entries (they are also ignored, and dropped lazily, on access). Returns how many.
    pub async fn purge_expired_cache(&self) -> Result<u64, PgError> {
        let client = self.client().await.map_err(PgError::Database)?;
        Ok(client
            .execute(
                &format!(
                    "DELETE FROM ruxiq_cache WHERE expires_ms IS NOT NULL AND expires_ms <= {}",
                    cache::DB_NOW_MS
                ),
                &[],
            )
            .await?)
    }

    pub(crate) async fn client(&self) -> Result<deadpool_postgres::Object, String> {
        self.pool.get().await.map_err(|e| match e {
            PoolError::Backend(e) => e.describe(),
            other => other.to_string(),
        })
    }
}
