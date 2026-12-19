//! Behaviour suites for the retrieval traits of `ruxiq-rag` (feature `rag`).
//!
//! | Suite | Trait | Takes |
//! |---|---|---|
//! | [`vector_store`] | `VectorStore` | a factory returning a fresh, empty store |
//! | [`keyword_index`] | `KeywordIndex` | a factory returning a fresh, empty index |
//! | [`chunk_store`] | `ChunkStore` | a factory returning a fresh, empty store |
//! | [`graph_store`] | `GraphStore` | a factory returning a fresh, empty store |
//! | [`retriever`] | `Retriever` | a builder that indexes a fixed corpus of chunks and returns a retriever over it |
//! | [`reranker`] | `Reranker` | the reranker |
//! | [`chunker`] | `Chunker` | the chunker plus extra sample documents |
//! | [`parser`] | `Parser` | the parser plus valid sample files |
//! | [`loader`] | `Loader` | a loader pointed at a non-empty source |
//!
//! Every suite panics on the first broken promise, naming the scenario in brackets, e.g. `[upsert] replaces by id`.
//! Default trait methods that a component chooses not to implement (`VectorStore::documents`, `info`, `scan`) are
//! accepted when they return the documented `RagError::Store` error, and checked in full when they succeed.

mod ingest;
mod retrieval;
mod stores;

pub use ingest::{chunker, loader, parser};
pub use retrieval::{reranker, retriever};
pub use stores::{chunk_store, graph_store, keyword_index, vector_store};

use ruxiq_rag::model::{Chunk, Metadata, Source, SourceKind, Span};
use serde_json::Value;

/// A chunk of the suites' own corpora: memory source named after the document, metadata from a JSON object.
fn chunk(id: &str, doc: &str, text: &str, metadata: Value) -> Chunk {
    let metadata: Metadata = match metadata {
        Value::Object(m) => m,
        _ => Metadata::new(),
    };
    Chunk {
        id: id.into(),
        doc_id: doc.into(),
        source: Source::new(SourceKind::Memory, format!("conformance://{doc}")),
        text: text.into(),
        ordinal: 0,
        span: Span {
            start: 0,
            end: text.len(),
        },
        parent_id: None,
        metadata,
        content_hash: format!("hash-{id}"),
    }
}

fn ids<'a>(chunks: impl IntoIterator<Item = &'a Chunk>) -> Vec<String> {
    chunks.into_iter().map(|c| c.id.clone()).collect()
}

fn sorted(mut v: Vec<String>) -> Vec<String> {
    v.sort();
    v
}

/// Scores must be finite and never increase down the list.
fn assert_descending(scores: &[f32], scenario: &str) {
    assert!(
        scores.iter().all(|s| s.is_finite()),
        "[{scenario}] scores are finite numbers: {scores:?}"
    );
    assert!(
        scores.windows(2).all(|w| w[0] >= w[1]),
        "[{scenario}] results come best first: {scores:?}"
    );
}
