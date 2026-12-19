mod memory;
#[cfg(feature = "qdrant")]
mod qdrant;
#[cfg(feature = "sqlite")]
mod sqlite;

pub use memory::InMemoryVectorStore;
#[cfg(feature = "qdrant")]
pub use qdrant::{QdrantConfig, QdrantVectorStore};
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteVectorStore;

use async_trait::async_trait;

use crate::error::RagError;
use crate::error::Result;
use crate::filter::Filter;
use crate::model::{Chunk, EmbeddedChunk, Source};

/// What a store knows about one ingested document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredDocument {
    /// The document.
    pub doc_id: String,
    /// Its source.
    pub source: Source,
    /// Its chunks.
    pub chunks: usize,
}

/// What a store holds, for compatibility checks and migrations.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StoreInfo {
    /// The embedding model of the stored vectors; `None` while the store is empty.
    pub embedding_model: Option<String>,
    /// Vector length; `None` while the store is empty.
    pub dimensions: Option<usize>,
    /// Chunks stored.
    pub chunks: usize,
}

/// One page of a [`VectorStore::scan`].
#[derive(Debug, Clone, Default)]
pub struct ScanPage {
    /// The chunks.
    pub chunks: Vec<Chunk>,
    /// Opaque position to pass to the next call; `None` when the scan is complete.
    /// It can be stored to resume an interrupted scan.
    pub next: Option<String>,
}

/// A chunk with its search score.
#[derive(Debug, Clone)]
pub struct ScoredChunk {
    /// The chunk.
    pub chunk: Chunk,
    /// Similarity, higher is better. Cosine similarity for the built-in stores.
    pub score: f32,
}

/// Persistent (or in-memory) index of embedded chunks.
///
/// A store holds vectors from a single embedding model with a single
/// dimensionality; mixing them is an error.
///
/// Implementors must guarantee:
/// - `upsert` replaces chunks with the same id; every chunk field round-trips.
/// - `search` returns at most `top_k` hits, best first, and only chunks matching `filter`.
/// - `chunk_ids`, `delete_document` and `count` reflect writes immediately; deleting unknown ids or documents is
///   not an error (`delete_document` then returns 0).
/// - Calls may come concurrently (ingestion while serving queries).
///
/// `documents`, `info` and `scan` default to an error saying the store cannot do it; override them to support
/// [`Ingestor::sync`](crate::Ingestor::sync), model checks and re-embedding migrations.
///
/// Check an implementation with `ruxiq_testkit::conformance::vector_store`.
#[async_trait]
pub trait VectorStore: Send + Sync {
    /// Inserts or replaces chunks by id.
    async fn upsert(&self, items: Vec<EmbeddedChunk>) -> Result<()>;

    /// Nearest chunks to `query`, best first, restricted by `filter` when given.
    async fn search(
        &self,
        query: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredChunk>>;

    /// Ids of every chunk stored for a document.
    async fn chunk_ids(&self, doc_id: &str) -> Result<Vec<String>>;

    /// Deletes these chunks.
    async fn delete_chunks(&self, ids: &[String]) -> Result<()>;

    /// Removes a whole document; returns how many chunks were deleted.
    async fn delete_document(&self, doc_id: &str) -> Result<usize>;

    /// Chunks stored.
    async fn count(&self) -> Result<usize>;

    /// Every document in the store. Needed by [`Ingestor::sync`](crate::Ingestor::sync);
    /// stores that cannot enumerate documents keep the default error.
    async fn documents(&self) -> Result<Vec<StoredDocument>> {
        Err(RagError::Store(
            "this vector store cannot list documents".into(),
        ))
    }

    /// The embedding model and dimensions of what is stored.
    async fn info(&self) -> Result<StoreInfo> {
        Err(RagError::Store(
            "this vector store cannot report its contents".into(),
        ))
    }

    /// Reads chunks (without vectors) in a stable order, `limit` at a time,
    /// resuming from the `cursor` of a previous page. Used to migrate to a new
    /// embedding model without going back to the original sources.
    async fn scan(&self, _cursor: Option<&str>, _limit: usize) -> Result<ScanPage> {
        Err(RagError::Store(
            "this vector store cannot be scanned".into(),
        ))
    }
}
