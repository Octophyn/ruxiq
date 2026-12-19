//! Retrieval-augmented generation building blocks for Ruxiq.
//!
//! The pipeline is `Loader → Chunker → EmbeddingModel → VectorStore` for
//! ingestion and `Retriever → ContextBuilder` for answering, with every
//! retrieved chunk traceable to its document and source.
//! [`KnowledgeBase`] wires the defaults together; each stage is a trait so
//! it can be replaced.
#![warn(missing_docs)]

#[cfg(feature = "agent-tool")]
mod agent_tool;
pub mod answer;
pub mod cache;
pub mod checkpoint;
/// Splitting documents into chunks.
pub mod chunk;
pub mod chunkstore;
pub mod compare;
/// Building the context a model answers from, with citations.
pub mod context;
pub mod dedup;
pub mod embed;
pub mod enrich;
/// Errors.
pub mod error;
pub mod eval;
/// Metadata filters for search.
pub mod filter;
pub mod graph;
#[cfg(any(feature = "qdrant", feature = "rerank-http"))]
mod http_util;
/// The ingestion pipeline.
pub mod ingest;
pub mod iterative;
pub mod judge;
/// [`KnowledgeBase`]: the defaults wired together.
pub mod kb;
/// Keyword (BM25) indexes.
pub mod keyword;
pub mod links;
mod llm_util;
/// Loaders for files, the web, Git, databases, APIs and object stores.
pub mod loader;
pub mod model;
pub mod observe;
pub mod ops;
pub mod parse;
pub mod query;
/// Rerankers.
pub mod rank;
/// Retrievers: vector, keyword, hybrid and parent-document.
pub mod retrieve;
pub mod route;
pub mod security;
#[cfg(feature = "sqlite")]
pub mod sql;
/// Vector stores.
pub mod store;
pub mod temporal;
/// Token counting.
pub mod tokenizer;
/// A retriever as a model tool.
pub mod tool;
#[cfg(feature = "agent-tool")]
pub use agent_tool::AgentRetrieverTool;

pub use cache::{CachedRetriever, RetrievalCacheStats};
pub use checkpoint::{FileCheckpoint, IngestCheckpoint, MemoryCheckpoint};
pub use chunkstore::{ChunkStore, MemoryChunkStore};
pub use context::{Citation, Context, ContextBuilder, ContextOrder};
pub use error::{RagError, Result};
pub use filter::Filter;
pub use graph::{
    GraphIndex, GraphRetriever, GraphStore, InMemoryGraph, InMemoryGraphStore, PersistentGraph,
};
pub use ingest::{DuplicateSkip, IngestReport, Ingestor, SyncReport};
pub use kb::KnowledgeBase;
pub use keyword::{Bm25Index, KeywordIndex};
pub use links::{LinkEnricher, LinkFollowingRetriever};
pub use observe::{ObservedEmbedder, ObservedRetriever, RagMetrics};
pub use ops::{CancelToken, MigrationReport, ReembedOptions, reembed, verify_embedder};
pub use rank::{LlmReranker, MmrReranker, Reranker, RerankingRetriever};
pub use retrieve::{
    Fusion, HybridRetriever, KeywordRetriever, ParentRetriever, Query, Retriever, VectorRetriever,
};
pub use route::{Collection, CollectionRouter, DocMatcher};
pub use security::{
    AccessContext, GuardAction, HeuristicGuard, InjectionGuard, PatternRedactor, Redactor,
    SecureRetriever,
};
pub use store::{InMemoryVectorStore, ScanPage, StoreInfo, VectorStore};
pub use temporal::{FixedClock, SystemClock, TemporalRetriever, Undated, parse_timestamp};
