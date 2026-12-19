use std::sync::Arc;

use async_trait::async_trait;
use serde_json::json;

use super::sentences::split_sentences;
use super::{Chunker, Hierarchy, RecursiveChunker, assemble, assemble_salted};
use crate::error::{RagError, Result};
use crate::model::{Chunk, Document, Metadata, Span};
use crate::tokenizer::Tokenizer;

fn meta(level: &str) -> Metadata {
    let mut m = Metadata::new();
    m.insert("level".into(), json!(level));
    m
}

/// Small chunks for precise matching, each pointing at the larger section it
/// came from. Search the children; hand the model the parents.
///
/// Parents are not embedded: they live in a [`ChunkStore`](crate::ChunkStore),
/// which the [`Ingestor`](crate::Ingestor) must be given with `parent_store`.
#[derive(Clone)]
pub struct ParentChildChunker {
    parent: RecursiveChunker,
    child: RecursiveChunker,
}

impl ParentChildChunker {
    /// Parents of `parent_tokens`, split into children of `child_tokens` overlapping by `child_overlap`.
    pub fn new(parent_tokens: usize, child_tokens: usize, child_overlap: usize) -> Result<Self> {
        if child_tokens >= parent_tokens {
            return Err(RagError::Config(
                "child chunks must be smaller than parent chunks".into(),
            ));
        }
        Ok(Self {
            parent: RecursiveChunker::new(parent_tokens, 0)?,
            child: RecursiveChunker::new(child_tokens, child_overlap)?,
        })
    }

    /// Counts tokens with `tokenizer`.
    pub fn with_tokenizer(self, tokenizer: Arc<dyn Tokenizer>) -> Self {
        Self {
            parent: self.parent.with_tokenizer(tokenizer.clone()),
            child: self.child.with_tokenizer(tokenizer),
        }
    }
}

#[async_trait]
impl Chunker for ParentChildChunker {
    async fn chunk(&self, doc: &Document) -> Result<Vec<Chunk>> {
        Ok(self.chunk_hierarchy(doc).await?.children)
    }

    async fn chunk_hierarchy(&self, doc: &Document) -> Result<Hierarchy> {
        let parent_spans = self.parent.split(&doc.content, 0);
        let child_parts = parent_spans
            .iter()
            .flat_map(|p| self.child.split(&doc.content[p.start..p.end], p.start))
            .map(|s| (s, meta("child")))
            .collect();
        let parents = assemble_salted(
            doc,
            parent_spans
                .into_iter()
                .map(|s| (s, meta("parent")))
                .collect(),
            "parent",
        );
        let mut children = assemble(doc, child_parts);
        for child in &mut children {
            child.parent_id = parents
                .iter()
                .find(|p| p.span.start <= child.span.start && child.span.end <= p.span.end)
                .map(|p| p.id.clone());
        }
        Ok(Hierarchy { children, parents })
    }
}

/// One chunk per sentence for precise matching, each linked to a window of
/// the surrounding sentences that is returned in its place.
///
/// Windows overlap, so the parent store holds roughly `2 * window + 1` times
/// the text; they are not embedded, so only storage is affected.
#[derive(Debug, Clone)]
pub struct SentenceWindowChunker {
    window: usize,
}

impl SentenceWindowChunker {
    /// `window` sentences on each side of the matched one are returned with it.
    pub fn new(window: usize) -> Self {
        Self { window }
    }
}

#[async_trait]
impl Chunker for SentenceWindowChunker {
    async fn chunk(&self, doc: &Document) -> Result<Vec<Chunk>> {
        Ok(self.chunk_hierarchy(doc).await?.children)
    }

    async fn chunk_hierarchy(&self, doc: &Document) -> Result<Hierarchy> {
        let sentences = split_sentences(&doc.content);
        let child_parts: Vec<(Span, Metadata)> =
            sentences.iter().map(|s| (*s, meta("child"))).collect();
        let window_parts: Vec<(Span, Metadata)> = (0..sentences.len())
            .map(|i| {
                let lo = i.saturating_sub(self.window);
                let hi = (i + self.window + 1).min(sentences.len());
                (
                    Span {
                        start: sentences[lo].start,
                        end: sentences[hi - 1].end,
                    },
                    meta("parent"),
                )
            })
            .collect();

        let mut children = assemble(doc, child_parts);
        let parents = assemble_salted(doc, window_parts, "parent");
        if children.len() != parents.len() {
            return Err(RagError::Parse(
                "sentence windows and sentences are out of step".into(),
            ));
        }
        for (child, parent) in children.iter_mut().zip(&parents) {
            child.parent_id = Some(parent.id.clone());
        }
        Ok(Hierarchy { children, parents })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Source, SourceKind};
    use crate::tokenizer::WhitespaceTokenizer;

    fn doc(text: &str) -> Document {
        Document::new(Source::new(SourceKind::Memory, "t"), text)
    }

    fn words(prefix: &str, n: usize) -> String {
        (0..n)
            .map(|i| format!("{prefix}{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[tokio::test]
    async fn every_child_belongs_to_a_parent_that_contains_it() {
        let text = format!(
            "{}\n\n{}\n\n{}",
            words("a", 30),
            words("b", 30),
            words("c", 30)
        );
        let chunker = ParentChildChunker::new(35, 10, 0)
            .unwrap()
            .with_tokenizer(Arc::new(WhitespaceTokenizer));
        let h = chunker.chunk_hierarchy(&doc(&text)).await.unwrap();

        assert_eq!(h.parents.len(), 3);
        assert!(h.children.len() >= 9);
        for child in &h.children {
            let parent = h
                .parents
                .iter()
                .find(|p| Some(&p.id) == child.parent_id.as_ref())
                .expect("parent exists");
            assert!(parent.text.contains(&child.text));
            assert_eq!(child.metadata["level"], "child");
            assert_eq!(parent.metadata["level"], "parent");
        }
        assert!(
            h.parents
                .iter()
                .all(|p| h.children.iter().all(|c| c.id != p.id)),
            "ids never collide across levels"
        );
    }

    #[tokio::test]
    async fn a_parent_that_fits_in_one_child_still_gets_distinct_ids() {
        let chunker = ParentChildChunker::new(100, 50, 0).unwrap();
        let h = chunker
            .chunk_hierarchy(&doc("a short document"))
            .await
            .unwrap();
        assert_eq!((h.children.len(), h.parents.len()), (1, 1));
        assert_eq!(h.children[0].text, h.parents[0].text);
        assert_ne!(h.children[0].id, h.parents[0].id);
    }

    #[tokio::test]
    async fn plain_chunk_returns_just_the_children_and_sizes_are_validated() {
        let chunker = ParentChildChunker::new(35, 10, 0)
            .unwrap()
            .with_tokenizer(Arc::new(WhitespaceTokenizer));
        let d = doc(&words("w", 70));
        assert_eq!(
            chunker.chunk(&d).await.unwrap().len(),
            chunker.chunk_hierarchy(&d).await.unwrap().children.len()
        );
        assert!(ParentChildChunker::new(10, 10, 0).is_err());
    }

    #[tokio::test]
    async fn sentence_windows_surround_each_sentence() {
        let d = doc("One is first. Two is second. Three is third. Four is fourth. Five is fifth.");
        let h = SentenceWindowChunker::new(1)
            .chunk_hierarchy(&d)
            .await
            .unwrap();
        assert_eq!(h.children.len(), 5);
        let window_of = |i: usize| {
            h.parents
                .iter()
                .find(|p| Some(&p.id) == h.children[i].parent_id.as_ref())
                .unwrap()
                .text
                .clone()
        };
        assert_eq!(h.children[2].text, "Three is third.");
        assert_eq!(
            window_of(2),
            "Two is second. Three is third. Four is fourth."
        );
        assert_eq!(
            window_of(0),
            "One is first. Two is second.",
            "windows are clipped at the document edges"
        );
        assert_eq!(window_of(4), "Four is fourth. Five is fifth.");
    }

    #[tokio::test]
    async fn spans_of_both_levels_point_into_the_document() {
        let d = doc("Alpha one. Beta two. Gamma three.");
        let h = SentenceWindowChunker::new(1)
            .chunk_hierarchy(&d)
            .await
            .unwrap();
        for c in h.children.iter().chain(&h.parents) {
            assert_eq!(&d.content[c.span.start..c.span.end], c.text);
        }
        assert!(
            SentenceWindowChunker::new(2)
                .chunk_hierarchy(&doc(""))
                .await
                .unwrap()
                .children
                .is_empty()
        );
    }
}
