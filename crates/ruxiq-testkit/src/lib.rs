//! Test support for applications built on Ruxiq. Add it under `[dev-dependencies]` only: nothing here belongs in a
//! production binary.
//!
//! * [`ScriptedLlm`] plays back canned model replies, so agent behaviour can be tested without a provider.
//! * [`HashEmbedder`] is a deterministic embedder for retrieval and memory tests.
//! * [`ModelServer`] is a rule-based OpenAI-compatible server, for testing whole programs over HTTP.
//! * `conformance` (one feature per area) holds the behaviour suites custom implementations must pass: stores,
//!   model providers, retrieval components, tools and guards.
//!
//! | Feature | Adds |
//! |---|---|
//! | `runs` | `conformance::run_store` for `ruxiq_agent::RunStore` |
//! | `memory` | `conformance::memory_store` for `ruxiq_memory::MemoryStore` |
//! | `jobs` | `conformance::job_store` for `ruxiq_worker::JobStore` |
//! | `workflow` | `conformance::state_store` for `ruxiq_workflow::StateStore` |
//! | `cache` | `conformance::cache` for `ruxiq_cache::Cache` |
//! | `graph` | `conformance::checkpoint_store` for `ruxiq_graph::CheckpointStore` |
//! | `models` | `conformance::llm` for `ruxiq_models::llm::LLM`, `conformance::embedding` for `EmbeddingModel` |
//! | `rag` | `conformance::{vector_store, keyword_index, chunk_store, retriever, reranker, chunker, parser, loader}` for the `ruxiq_rag` traits |
//! | `tools` | `conformance::tool` for `ruxiq_tools::Tool`, `conformance::rate_limit_backend` for `ruxiq_tools::RateLimitBackend` |
//! | `guards` | `conformance::guard` for `ruxiq_agent::Guard` |
//! | `sessions` | `conformance::session_store` for `ruxiq_session::SessionStore`, `conformance::artifact_store` for `ArtifactStore` |
//! | `a2a` | `conformance::task_store` for `ruxiq_a2a::TaskStore` |
//! | `pki` | [`pki::TestPki`]: a throwaway CA with server and client certificates for TLS tests |
#![warn(missing_docs)]

#[cfg(any(
    feature = "runs",
    feature = "memory",
    feature = "jobs",
    feature = "workflow",
    feature = "cache",
    feature = "graph",
    feature = "models",
    feature = "rag",
    feature = "tools",
    feature = "guards",
    feature = "sessions",
    feature = "a2a"
))]
pub mod conformance;
mod embed;
mod llm;
mod model_server;
#[cfg(feature = "pki")]
pub mod pki;

pub use embed::HashEmbedder;
pub use llm::{Reply, ScriptedLlm};
pub use model_server::ModelServer;
