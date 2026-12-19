#[cfg(feature = "treesitter")]
mod code;
mod hierarchy;
mod markdown;
mod recursive;
mod semantic;
mod sentences;

#[cfg(feature = "treesitter")]
pub use code::CodeChunker;
pub use hierarchy::{ParentChildChunker, SentenceWindowChunker};
pub use markdown::MarkdownChunker;
pub use recursive::{FixedSizeChunker, RecursiveChunker};
pub use semantic::SemanticChunker;
pub use sentences::split_sentences;

use std::collections::HashMap;

use async_trait::async_trait;
use serde_json::json;

use crate::error::Result;
use crate::model::{Chunk, Document, Metadata, Span, sha256_hex};

/// Small chunks to search with, and the larger chunks they belong to.
#[derive(Debug, Clone, Default)]
pub struct Hierarchy {
    /// Chunks that are embedded and searched. Each may name its parent in `parent_id`.
    pub children: Vec<Chunk>,
    /// Larger context chunks, kept in a [`ChunkStore`](crate::ChunkStore) and not embedded.
    pub parents: Vec<Chunk>,
}

/// Splits a document into retrievable pieces.
///
/// Async so that chunkers needing a model (semantic chunking) fit the same trait.
///
/// Implementors must guarantee:
/// - Every chunk carries the document's id, and ids are unique within the document and deterministic: the same
///   text yields the same ids, so re-ingesting an unchanged document re-embeds nothing.
/// - `span` locates the chunk's text in the document, and `ordinal` follows document order.
/// - In a [`Hierarchy`], every child's `parent_id` names one of `parents`, and parent ids never equal child ids.
///
/// `chunk_hierarchy` defaults to the flat chunks of `chunk` with no parents.
///
/// Check an implementation with `ruxiq_testkit::conformance::chunker`.
#[async_trait]
pub trait Chunker: Send + Sync {
    /// Splits `doc`.
    async fn chunk(&self, doc: &Document) -> Result<Vec<Chunk>>;

    /// Chunks together with their parents. Flat chunkers have no parents.
    async fn chunk_hierarchy(&self, doc: &Document) -> Result<Hierarchy> {
        Ok(Hierarchy {
            children: self.chunk(doc).await?,
            parents: vec![],
        })
    }
}

/// Turns spans of a document into [`Chunk`]s: trims whitespace, drops empty
/// pieces, and assigns ordinals, metadata and stable ids.
pub(crate) fn assemble(doc: &Document, parts: Vec<(Span, Metadata)>) -> Vec<Chunk> {
    assemble_salted(doc, parts, "")
}

/// Like [`assemble`], with a namespace mixed into the ids so that two chunk
/// sets over the same text (parents and children) never share an id.
pub(crate) fn assemble_salted(
    doc: &Document,
    parts: Vec<(Span, Metadata)>,
    salt: &str,
) -> Vec<Chunk> {
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut chunks = Vec::new();
    for (span, extra) in parts {
        let Some(raw) = doc.content.get(span.start..span.end) else {
            continue;
        };
        let text = raw.trim();
        if text.is_empty() {
            continue;
        }
        let lead = raw.len() - raw.trim_start().len();
        let span = Span {
            start: span.start + lead,
            end: span.start + lead + text.len(),
        };

        let content_hash = sha256_hex(&[text.as_bytes()]);
        let occurrence = seen.entry(content_hash.clone()).or_insert(0);
        let occurrence_bytes = occurrence.to_le_bytes();
        let mut id_parts: Vec<&[u8]> = vec![
            doc.id.as_bytes(),
            content_hash.as_bytes(),
            &occurrence_bytes,
        ];
        if !salt.is_empty() {
            id_parts.push(salt.as_bytes());
        }
        let id = sha256_hex(&id_parts)[..32].to_owned();
        *occurrence += 1;

        let mut metadata = doc.metadata.clone();
        let page_offsets = metadata.remove(crate::parse::PAGE_OFFSETS_KEY);
        if let Some(offsets) = page_offsets.as_ref().and_then(|v| v.as_array()) {
            // the page a chunk starts on: the last page boundary at or before it
            let page = offsets
                .iter()
                .filter_map(|o| o.as_u64())
                .take_while(|o| *o as usize <= span.start)
                .count()
                .max(1);
            metadata.insert("page".into(), json!(page));
        }
        metadata.insert("doc_id".into(), json!(doc.id));
        metadata.insert("source_uri".into(), json!(doc.source.uri));
        metadata.insert("source_kind".into(), json!(doc.source.kind.as_str()));
        metadata.extend(extra);

        chunks.push(Chunk {
            id,
            doc_id: doc.id.clone(),
            source: doc.source.clone(),
            text: text.to_owned(),
            ordinal: chunks.len(),
            span,
            parent_id: None,
            metadata,
            content_hash,
        });
    }
    chunks
}
