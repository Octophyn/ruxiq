//! Memory for agents: more than a vector store.
//!
//! * **Scopes** decide who owns a memory (session, task, agent, user, shared group, organisation);
//!   a [`Caller`] only ever sees and changes what its identity allows, and tenants never mix.
//! * **Tiers and kinds** say how long and what about (working / short / long term; episodic, semantic,
//!   procedural, preference, task).
//! * **Ranking** blends relevance, recency, importance and confidence; recalling a memory reinforces it,
//!   neglected ones fade and are swept away, and TTLs expire.
//! * **Upkeep**: duplicates merge, contradicted memories are replaced, old episodes consolidate into summaries.
//! * **Governance**: redaction before storage, per-caller access control, an audit trail, erasure by scope.
#![warn(missing_docs)]

mod access;
mod audit;
mod error;
mod intel;
mod manager;
mod model;
#[cfg(feature = "sqlite")]
mod sqlite;
mod store;
#[cfg(feature = "agent-tool")]
mod tool;

pub use access::Caller;
pub use audit::{AuditEvent, AuditSink, MemoryAudit};
pub use error::{MemoryError, Result};
pub use intel::{ContradictionDetector, LlmContradiction, LlmSummarizer, Summarizer};
pub use manager::{
    Consolidated, MemoryConfig, MemoryManager, Outcome, RecallQuery, Recalled, Remembered,
    SweepReport, Update,
};
pub use model::{
    Clock, Kind, ManualClock, Memory, NewMemory, Scope, SystemClock, Tier, UnixSeconds,
};
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteStore;
pub use store::{InMemoryStore, MemoryStore};
#[cfg(feature = "agent-tool")]
pub use tool::{memory_tools, shared_memory_tools};
