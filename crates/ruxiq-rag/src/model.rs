//! Core data model. Every retrieved chunk can be traced back through its
//! document to the source it came from (Answer → Context → Chunk → Document → Source).

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Free-form metadata of a document or chunk.
pub type Metadata = serde_json::Map<String, Value>;

/// Hex SHA-256 of the concatenated parts, separated so `("ab","c")` != `("a","bc")`.
pub(crate) fn sha256_hex(parts: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// What kind of place a document came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    /// A local file.
    File,
    /// A web page.
    Url,
    /// A Git repository.
    Git,
    /// A database.
    Database,
    /// An API.
    Api,
    /// An email.
    Email,
    /// An object store bucket.
    Bucket,
    /// Text given directly.
    Memory,
}

impl SourceKind {
    /// The snake_case name.
    pub fn as_str(&self) -> &'static str {
        match self {
            SourceKind::File => "file",
            SourceKind::Url => "url",
            SourceKind::Git => "git",
            SourceKind::Database => "database",
            SourceKind::Api => "api",
            SourceKind::Email => "email",
            SourceKind::Bucket => "bucket",
            SourceKind::Memory => "memory",
        }
    }
}

/// Where a document came from.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Source {
    /// What kind of place.
    pub kind: SourceKind,
    /// Where exactly (a path, URL, …).
    pub uri: String,
}

impl Source {
    /// A source of `kind` at `uri`.
    pub fn new(kind: SourceKind, uri: impl Into<String>) -> Self {
        Self {
            kind,
            uri: uri.into(),
        }
    }

    /// Deterministic id: the same source always maps to the same document id.
    pub fn id(&self) -> String {
        sha256_hex(&[self.kind.as_str().as_bytes(), self.uri.as_bytes()])[..32].to_owned()
    }
}

/// A loaded document, before chunking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Document {
    /// Derived from the source, so reloading replaces it.
    pub id: String,
    /// Where it came from.
    pub source: Source,
    /// Its text.
    pub content: String,
    /// Its media type (default `text/plain`).
    pub mime: String,
    /// Its metadata.
    pub metadata: Metadata,
    /// SHA-256 of the content, to skip unchanged documents.
    pub content_hash: String,
}

impl Document {
    /// A plain-text document from `source`.
    pub fn new(source: Source, content: impl Into<String>) -> Self {
        let content = content.into();
        Self {
            id: source.id(),
            content_hash: sha256_hex(&[content.as_bytes()]),
            source,
            content,
            mime: "text/plain".into(),
            metadata: Metadata::new(),
        }
    }

    /// Sets the media type.
    pub fn mime(mut self, mime: impl Into<String>) -> Self {
        self.mime = mime.into();
        self
    }

    /// Adds metadata.
    pub fn metadata(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }
}

/// Byte range into the owning document's `content`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    /// First byte.
    pub start: usize,
    /// One past the last byte.
    pub end: usize,
}

/// A piece of a document, the unit that is indexed and retrieved.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Chunk {
    /// Stable under edits elsewhere in the document: derived from the document id,
    /// the chunk text and its occurrence count, not its position.
    pub id: String,
    /// The document it belongs to.
    pub doc_id: String,
    /// Where the document came from.
    pub source: Source,
    /// The text.
    pub text: String,
    /// Position among the document's chunks, from 0.
    pub ordinal: usize,
    /// Where it is in the document.
    pub span: Span,
    /// The larger chunk it belongs to, for hierarchical chunking.
    pub parent_id: Option<String>,
    /// Document metadata plus reserved keys `doc_id`, `source_uri`, `source_kind`
    /// and chunker specific keys such as `section_path`.
    pub metadata: Metadata,
    /// SHA-256 of the text.
    pub content_hash: String,
}

impl Chunk {
    /// Text used for embedding and keyword indexing: the chunk's `context`
    /// metadata (a short note situating it within its document, written by an
    /// enricher) followed by the text itself. Displayed and cited text stays
    /// [`text`](Self::text), so spans and quotes remain faithful to the source.
    pub fn indexed_text(&self) -> std::borrow::Cow<'_, str> {
        match self.metadata.get("context").and_then(|v| v.as_str()) {
            Some(context) if !context.trim().is_empty() => {
                std::borrow::Cow::Owned(format!("{}\n\n{}", context.trim(), self.text))
            }
            _ => std::borrow::Cow::Borrowed(&self.text),
        }
    }
}

/// A chunk with its embedding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddedChunk {
    /// The chunk.
    pub chunk: Chunk,
    /// Its vector.
    pub vector: Vec<f32>,
    /// The model that made the vector.
    pub embedding_model: String,
}

/// Where a hit came from, for citations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    /// The source.
    pub source: Source,
    /// The document.
    pub document_id: String,
    /// The chunk.
    pub chunk_id: String,
    /// Where the chunk is in the document.
    pub span: Span,
    /// The retriever that found it.
    pub retrieved_by: String,
}

/// A retrieved chunk with its relevance score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hit {
    /// The chunk.
    pub chunk: Chunk,
    /// Relevance; higher is better, on a scale that depends on the retriever.
    pub score: f32,
    /// Name of the retriever that produced the hit.
    pub retriever: String,
    /// 1-based position in the result list.
    pub rank: usize,
}

impl Hit {
    /// Where the hit came from.
    pub fn provenance(&self) -> Provenance {
        Provenance {
            source: self.chunk.source.clone(),
            document_id: self.chunk.doc_id.clone(),
            chunk_id: self.chunk.id.clone(),
            span: self.chunk.span,
            retrieved_by: self.retriever.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_deterministic_and_distinct() {
        let a = Source::new(SourceKind::File, "/a.md");
        assert_eq!(a.id(), Source::new(SourceKind::File, "/a.md").id());
        assert_ne!(a.id(), Source::new(SourceKind::Url, "/a.md").id());
        assert_eq!(a.id().len(), 32);
    }

    #[test]
    fn hash_parts_are_delimited() {
        assert_ne!(sha256_hex(&[b"ab", b"c"]), sha256_hex(&[b"a", b"bc"]));
    }

    #[test]
    fn document_hash_tracks_content() {
        let s = Source::new(SourceKind::Memory, "m");
        let a = Document::new(s.clone(), "one");
        let b = Document::new(s, "two");
        assert_eq!(a.id, b.id);
        assert_ne!(a.content_hash, b.content_hash);
    }
}
