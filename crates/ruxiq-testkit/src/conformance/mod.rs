//! Behaviour suites for Ruxiq's extension traits: stores, model providers, retrieval components, tools and guards.
//! A custom implementation that passes its suite behaves like the built-in ones and fits every place they do.
//!
//! Store suites: Run the matching one against your own implementation:
//!
//! ```ignore
//! #[tokio::test]
//! async fn my_store_is_a_run_store() {
//!     ruxiq_testkit::conformance::run_store(|| async { MyStore::connect_fresh().await }).await;
//! }
//! ```
//!
//! Every factory must return an **empty** store each time it is called; failures panic with the scenario named.

#[cfg(feature = "a2a")]
mod a2a;
#[cfg(feature = "cache")]
mod cache;
#[cfg(feature = "graph")]
mod graph;
#[cfg(feature = "guards")]
mod guard;
#[cfg(feature = "jobs")]
mod jobs;
#[cfg(feature = "tools")]
mod limits;
#[cfg(feature = "memory")]
mod memory;
#[cfg(feature = "models")]
mod models;
#[cfg(feature = "rag")]
mod rag;
#[cfg(feature = "runs")]
mod runs;
#[cfg(feature = "sessions")]
mod sessions;
#[cfg(feature = "tools")]
mod tool;
#[cfg(feature = "workflow")]
mod workflow;

#[cfg(feature = "a2a")]
pub use a2a::task_store;
#[cfg(feature = "cache")]
pub use cache::cache;
#[cfg(feature = "graph")]
pub use graph::checkpoint_store;
#[cfg(feature = "guards")]
pub use guard::*;
#[cfg(feature = "jobs")]
pub use jobs::job_store;
#[cfg(feature = "tools")]
pub use limits::rate_limit_backend;
#[cfg(feature = "memory")]
pub use memory::memory_store;
#[cfg(feature = "models")]
pub use models::*;
#[cfg(feature = "rag")]
pub use rag::*;
#[cfg(feature = "runs")]
pub use runs::run_store;
#[cfg(feature = "sessions")]
pub use sessions::{artifact_store, session_store};
#[cfg(feature = "tools")]
pub use tool::*;
#[cfg(feature = "workflow")]
pub use workflow::state_store;
