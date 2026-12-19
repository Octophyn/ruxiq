//! Caching for the expensive, repeatable parts of an agent: model responses, tool results and
//! retrievals.
//!
//! * [`MemoryCache`] (or your own [`Cache`]) holds values with expiry and a size limit.
//! * [`CachedLlm`] — exact and (optionally) semantic response caching for any model.
//! * [`CachedTool`] — result caching for read-only or idempotent tools, scoped by tenant or user.
//! * `CachedRetriever` (feature `rag`) — retrieval caching that respects the caller's access.
//! * [`Flight`] makes identical concurrent requests share one computation.
//!
//! Every key carries a [`Scope`] (tenant, user, version) so entries are never shared by accident, and
//! `invalidate_prefix` retires a scope at once. Embedding caching lives in `ruxiq-rag` (`CachedEmbedder`).
#![warn(missing_docs)]

mod cache;
mod key;
mod llm;
#[cfg(feature = "rag")]
mod rag;
mod tool;

pub use cache::{Cache, CacheStats, Flight, MemoryCache};
pub use key::{Scope, canonical, key};
pub use llm::{CacheWhen, CachedLlm, Semantic};
#[cfg(feature = "rag")]
pub use rag::CachedRetriever;
pub use tool::{CachedTool, Share};
