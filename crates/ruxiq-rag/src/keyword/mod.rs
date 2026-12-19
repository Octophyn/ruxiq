mod bm25;
#[cfg(feature = "sqlite")]
mod sqlite;

pub use bm25::{Bm25Config, Bm25Index};
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteKeywordIndex;

use async_trait::async_trait;

use crate::error::Result;
use crate::filter::Filter;
use crate::model::Chunk;
use crate::store::ScoredChunk;

/// Lexical (term based) index over chunks, the counterpart of a [`VectorStore`](crate::VectorStore).
///
/// Indexing is per document and idempotent, so re-ingesting a document
/// rebuilds its entries; that makes it safe to reconstruct an in-memory index
/// from a persistent vector store without re-embedding anything.
///
/// Implementors must guarantee that `replace_document` leaves exactly `chunks` indexed for the document (an empty
/// slice removes it), `search` returns at most `top_k` hits, best first, matching `filter`, and `delete_document`
/// of an unknown document returns 0. No method has a default.
///
/// Check an implementation with `ruxiq_testkit::conformance::keyword_index`.
#[async_trait]
pub trait KeywordIndex: Send + Sync {
    /// Replaces everything indexed for `doc_id` with `chunks`.
    async fn replace_document(&self, doc_id: &str, chunks: &[Chunk]) -> Result<()>;

    /// Removes a document; returns how many chunks were dropped.
    async fn delete_document(&self, doc_id: &str) -> Result<usize>;

    /// The `top_k` best chunks for `query` that pass `filter`.
    async fn search(
        &self,
        query: &str,
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredChunk>>;

    /// Chunks indexed.
    async fn count(&self) -> Result<usize>;
}
