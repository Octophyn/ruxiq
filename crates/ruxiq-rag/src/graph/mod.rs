//! Graph RAG: an entity-relation graph over the indexed chunks, retrieval by
//! walking the graph from the entities a question mentions, and community
//! summaries for questions about the whole corpus.
//!
//! The graph is built from chunk metadata written by
//! [`LlmEnricher`](crate::enrich::LlmEnricher) (`entities`, `entity_types`,
//! `relations`), so enable those options on the ingest pipeline.

mod community;
mod memory;
mod persist;

pub use community::{Community, CommunityReport, CommunityRetriever, CommunitySummarizer};
pub use memory::{GraphStats, InMemoryGraph, Triple};
#[cfg(feature = "sqlite")]
pub use persist::SqliteGraphStore;
pub use persist::{GraphStore, InMemoryGraphStore, PersistentGraph, has_graph_facts};

use std::sync::Arc;

use async_trait::async_trait;

use crate::error::Result;
use crate::model::{Chunk, Hit};
use crate::retrieve::{Query, Retriever};

/// Receives chunks during ingestion, like a [`KeywordIndex`](crate::KeywordIndex).
#[async_trait]
pub trait GraphIndex: Send + Sync {
    /// Replaces everything derived from `doc_id` with what `chunks` mention.
    async fn replace_document(&self, doc_id: &str, chunks: &[Chunk]) -> Result<()>;

    /// Forgets a document; returns how many chunks were dropped.
    async fn delete_document(&self, doc_id: &str) -> Result<usize>;
}

/// Retrieves by walking the graph outward from the entities named in the query.
///
/// Chunks that mention a reached entity, or that state a relation on the path,
/// are scored by how close they are to the question's entities, so answers
/// that need a chain of facts ("where is Alice's employer based?") surface
/// even when no single passage matches the question's wording. Questions that
/// name no known entity yield nothing, so combine it with a text retriever
/// (for example through [`HybridRetriever`](crate::HybridRetriever)).
pub struct GraphRetriever {
    graph: Arc<InMemoryGraph>,
    hops: usize,
}

impl GraphRetriever {
    /// Searches `graph`, one relation away from entities the query mentions.
    pub fn new(graph: Arc<InMemoryGraph>) -> Self {
        Self { graph, hops: 1 }
    }

    /// How many relations away from a mentioned entity to look (default 1).
    pub fn hops(mut self, hops: usize) -> Self {
        self.hops = hops.min(4);
        self
    }
}

#[async_trait]
impl Retriever for GraphRetriever {
    fn name(&self) -> &str {
        "graph"
    }

    async fn retrieve(&self, query: &Query) -> Result<Vec<Hit>> {
        let mut scored = self.graph.chunks_near(&query.text, self.hops);
        if let Some(filter) = &query.filter {
            scored.retain(|(chunk, _)| filter.matches(&chunk.metadata));
        }
        scored.retain(|(_, score)| query.min_score.is_none_or(|min| *score >= min));
        scored.truncate(query.top_k);
        Ok(scored
            .into_iter()
            .enumerate()
            .map(|(i, (chunk, score))| Hit {
                chunk,
                score,
                retriever: self.name().to_owned(),
                rank: i + 1,
            })
            .collect())
    }
}
