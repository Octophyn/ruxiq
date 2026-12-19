//! Ruxiq: agentic AI applications in Rust.
//!
//! This crate re-exports the Ruxiq crates behind feature flags, so an application depends on one crate and compiles
//! only what it uses. Nothing is enabled by default.
//!
//! ```toml
//! [dependencies]
//! ruxiq = { version = "0.1", features = ["agent", "tools", "anthropic", "serve", "store-postgres"] }
//!
//! [dev-dependencies]
//! ruxiq-testkit = "0.1"   # scripted model and store conformance suites
//! ```
//!
//! `use ruxiq::prelude::*;` brings in the types most applications need ([`prelude`]), including the `#[tool]`,
//! `#[derive(ToolArgs)]` and `#[derive(GraphState)]` macros. Runnable programs for every feature are in this
//! crate's `examples/` directory.
//!
//! | Module | Feature | Related features |
//! |---|---|---|
//! | `models` | `models` | `openai`, `anthropic`, `gemini` (Ollama is included) |
//! | `agent` | `agent` | `agent-memory` |
//! | `tools` | `tools` | `tools-fs`, `tools-shell`, `tools-http`, `tools-openapi`, `tools-code`, `tools-sql`, `tools-builtin` |
//! | `rag` | `rag` | `rag-sqlite`, `rag-qdrant`, `rag-parsers`, `rag-web`, `rag-git`, `rag-api`, `rag-code`, `rag-rerank-http`, `rag-agent-tool`, `rag-object-store`, `rag-s3` |
//! | `memory` | `memory` | `memory-sqlite`, `memory-agent-tool` |
//! | `mcp` | `mcp` | `mcp-http` |
//! | `graph` | `graph` | `graph-sqlite`, `graph-memory` |
//! | `workflow`, `multi`, `plan` | same name | |
//! | `sec`, `eval`, `plugin` | same name | |
//! | `cache` | `cache` | `cache-rag` |
//! | `config` | `config` | `config-s3`; `openai`, `anthropic`, `gemini` also apply to it |
//! | `obs` | `obs` | `obs-otlp` |
//! | `session` | `session` | `session-sqlite`, `session-object-store`, `session-s3`, `session-memory` |
//! | `serve`, `grpc`, `auth` | same name | |
//! | `a2a` | `a2a` | `a2a-sqlite` |
//! | `worker` | `worker` | |
//! | `store_postgres` | `store-postgres` | with `rag`, its pgvector, full-text and entity-graph stores; with `a2a`, its task store |
#![warn(missing_docs)]

pub mod prelude;

#[cfg(feature = "models")]
pub use ruxiq_models as models;

#[cfg(feature = "tools")]
pub use ruxiq_tools as tools;

#[cfg(feature = "rag")]
pub use ruxiq_rag as rag;

#[cfg(feature = "mcp")]
pub use ruxiq_mcp as mcp;

#[cfg(feature = "agent")]
pub use ruxiq_agent as agent;

#[cfg(feature = "memory")]
pub use ruxiq_memory as memory;

#[cfg(feature = "obs")]
pub use ruxiq_obs as obs;

#[cfg(feature = "sec")]
pub use ruxiq_sec as sec;

#[cfg(feature = "eval")]
pub use ruxiq_eval as eval;

#[cfg(feature = "workflow")]
pub use ruxiq_workflow as workflow;

#[cfg(feature = "graph")]
pub use ruxiq_graph as graph;

#[cfg(feature = "multi")]
pub use ruxiq_multi as multi;

#[cfg(feature = "cache")]
pub use ruxiq_cache as cache;

#[cfg(feature = "config")]
pub use ruxiq_config as config;

#[cfg(feature = "serve")]
pub use ruxiq_serve as serve;

#[cfg(feature = "plan")]
pub use ruxiq_plan as plan;

#[cfg(feature = "plugin")]
pub use ruxiq_plugin as plugin;

#[cfg(feature = "a2a")]
pub use ruxiq_a2a as a2a;

#[cfg(feature = "session")]
pub use ruxiq_session as session;

#[cfg(feature = "auth")]
pub use ruxiq_auth as auth;

#[cfg(feature = "worker")]
pub use ruxiq_worker as worker;

#[cfg(feature = "grpc")]
pub use ruxiq_grpc as grpc;

#[cfg(feature = "store-postgres")]
pub use ruxiq_store_postgres as store_postgres;
