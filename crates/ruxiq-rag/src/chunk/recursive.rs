use std::sync::Arc;

use async_trait::async_trait;

use super::{Chunker, assemble};
use crate::error::{RagError, Result};
use crate::model::{Chunk, Document, Metadata, Span};
use crate::tokenizer::{ApproxTokenizer, Tokenizer};

const DEFAULT_SEPARATORS: [&str; 5] = ["\n\n", "\n", ". ", " ", ""];

/// Splits on progressively finer separators (paragraphs, lines, sentences,
/// words, characters) until pieces fit, then merges neighbours back up to the
/// token budget with optional overlap.
#[derive(Clone)]
pub struct RecursiveChunker {
    max_tokens: usize,
    overlap_tokens: usize,
    separators: Vec<String>,
    tokenizer: Arc<dyn Tokenizer>,
}

impl RecursiveChunker {
    /// Chunks of at most `max_tokens`, overlapping by `overlap_tokens`; fails if `max_tokens` is 0 or the overlap is too large.
    pub fn new(max_tokens: usize, overlap_tokens: usize) -> Result<Self> {
        if max_tokens == 0 {
            return Err(RagError::Config(
                "chunk size must be greater than zero".into(),
            ));
        }
        if overlap_tokens >= max_tokens {
            return Err(RagError::Config(
                "chunk overlap must be smaller than the chunk size".into(),
            ));
        }
        Ok(Self {
            max_tokens,
            overlap_tokens,
            separators: DEFAULT_SEPARATORS.iter().map(|s| s.to_string()).collect(),
            tokenizer: Arc::new(ApproxTokenizer),
        })
    }

    /// Counts tokens with `tokenizer`.
    pub fn with_tokenizer(mut self, tokenizer: Arc<dyn Tokenizer>) -> Self {
        self.tokenizer = tokenizer;
        self
    }

    /// Separators from coarsest to finest; an empty string means "split by character".
    pub fn with_separators(mut self, separators: Vec<String>) -> Self {
        self.separators = separators;
        self
    }

    /// Chunk spans for `text`, which starts at byte `base` of the document.
    pub(crate) fn split(&self, text: &str, base: usize) -> Vec<Span> {
        let mut atoms = Vec::new();
        self.atoms(text, base, &self.separators, &mut atoms);
        self.merge(text, base, &atoms)
    }

    /// Contiguous pieces that each fit the budget (barring single unsplittable units).
    fn atoms(&self, text: &str, base: usize, seps: &[String], out: &mut Vec<Span>) {
        if text.is_empty() {
            return;
        }
        if self.tokenizer.count(text) <= self.max_tokens {
            out.push(Span {
                start: base,
                end: base + text.len(),
            });
            return;
        }
        let found = seps
            .iter()
            .enumerate()
            .find(|(_, s)| !s.is_empty() && text.contains(s.as_str()));
        match found {
            Some((i, sep)) => {
                let mut offset = base;
                for part in text.split_inclusive(sep.as_str()) {
                    self.atoms(part, offset, &seps[i + 1..], out);
                    offset += part.len();
                }
            }
            None => self.hard_split(text, base, out),
        }
    }

    /// Last resort: cut at the largest character boundary that fits.
    fn hard_split(&self, text: &str, base: usize, out: &mut Vec<Span>) {
        let mut start = 0;
        while start < text.len() {
            let bounds: Vec<usize> = text[start..]
                .char_indices()
                .map(|(i, _)| start + i)
                .skip(1)
                .chain(std::iter::once(text.len()))
                .collect();
            // largest end whose slice still fits; always at least one character
            let (mut lo, mut hi) = (0, bounds.len());
            while lo < hi {
                let mid = (lo + hi) / 2;
                if self.tokenizer.count(&text[start..bounds[mid]]) <= self.max_tokens {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let end = bounds[lo.saturating_sub(1).min(bounds.len() - 1)];
            out.push(Span {
                start: base + start,
                end: base + end,
            });
            start = end;
        }
    }

    fn merge(&self, text: &str, base: usize, atoms: &[Span]) -> Vec<Span> {
        let counts: Vec<usize> = atoms
            .iter()
            .map(|a| self.tokenizer.count(&text[a.start - base..a.end - base]))
            .collect();
        let mut chunks = Vec::new();
        let mut i = 0;
        while i < atoms.len() {
            let mut total = 0;
            let mut j = i;
            while j < atoms.len() && total + counts[j] <= self.max_tokens {
                total += counts[j];
                j += 1;
            }
            if j == i {
                j = i + 1;
            }
            chunks.push(Span {
                start: atoms[i].start,
                end: atoms[j - 1].end,
            });
            if j >= atoms.len() {
                break;
            }
            // step back over trailing atoms to form the overlap, always advancing
            let mut k = j;
            let mut overlap = 0;
            while k > i + 1 && overlap + counts[k - 1] <= self.overlap_tokens {
                k -= 1;
                overlap += counts[k];
            }
            i = k;
        }
        chunks
    }
}

#[async_trait]
impl Chunker for RecursiveChunker {
    async fn chunk(&self, doc: &Document) -> Result<Vec<Chunk>> {
        let parts = self
            .split(&doc.content, 0)
            .into_iter()
            .map(|s| (s, Metadata::new()))
            .collect();
        Ok(assemble(doc, parts))
    }
}

/// Fixed-size windows over words, ignoring document structure.
#[derive(Clone)]
pub struct FixedSizeChunker(RecursiveChunker);

impl FixedSizeChunker {
    /// Windows of `max_tokens`, overlapping by `overlap_tokens`.
    pub fn new(max_tokens: usize, overlap_tokens: usize) -> Result<Self> {
        Ok(Self(
            RecursiveChunker::new(max_tokens, overlap_tokens)?
                .with_separators(vec![" ".into(), String::new()]),
        ))
    }

    /// Counts tokens with `tokenizer`.
    pub fn with_tokenizer(self, tokenizer: Arc<dyn Tokenizer>) -> Self {
        Self(self.0.with_tokenizer(tokenizer))
    }
}

#[async_trait]
impl Chunker for FixedSizeChunker {
    async fn chunk(&self, doc: &Document) -> Result<Vec<Chunk>> {
        self.0.chunk(doc).await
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

    fn words(n: usize) -> String {
        (0..n)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn chunker(max: usize, overlap: usize) -> RecursiveChunker {
        RecursiveChunker::new(max, overlap)
            .unwrap()
            .with_tokenizer(Arc::new(WhitespaceTokenizer))
    }

    #[test]
    fn rejects_invalid_sizes() {
        assert!(RecursiveChunker::new(0, 0).is_err());
        assert!(RecursiveChunker::new(10, 10).is_err());
    }

    #[tokio::test]
    async fn small_document_is_one_chunk() {
        let chunks = chunker(100, 0).chunk(&doc("hello world")).await.unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, "hello world");
    }

    #[tokio::test]
    async fn chunks_respect_budget_and_cover_all_words() {
        let text = words(100);
        let chunks = chunker(10, 0).chunk(&doc(&text)).await.unwrap();
        assert!(
            chunks
                .iter()
                .all(|c| WhitespaceTokenizer.count(&c.text) <= 10)
        );
        let joined: Vec<&str> = chunks.iter().flat_map(|c| c.text.split(' ')).collect();
        assert_eq!(joined.len(), 100);
        assert_eq!(
            chunks.iter().map(|c| c.ordinal).collect::<Vec<_>>(),
            (0..chunks.len()).collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn overlap_repeats_trailing_words() {
        let chunks = chunker(10, 3).chunk(&doc(&words(30))).await.unwrap();
        assert!(chunks.len() > 3);
        for pair in chunks.windows(2) {
            let prev: Vec<&str> = pair[0].text.split(' ').collect();
            let next: Vec<&str> = pair[1].text.split(' ').collect();
            assert_eq!(prev[prev.len() - 3..], next[..3]);
        }
    }

    #[tokio::test]
    async fn prefers_paragraph_boundaries() {
        let text = format!("{}\n\n{}", words(8), words(8));
        let chunks = chunker(10, 0).chunk(&doc(&text)).await.unwrap();
        assert_eq!(chunks.len(), 2);
        assert!(chunks.iter().all(|c| !c.text.contains("\n\n")));
    }

    #[tokio::test]
    async fn spans_point_back_into_the_document() {
        let d = doc(&format!("  {}  \n\n  {}", words(8), words(8)));
        for c in chunker(10, 0).chunk(&d).await.unwrap() {
            assert_eq!(&d.content[c.span.start..c.span.end], c.text);
        }
    }

    #[tokio::test]
    async fn hard_splits_text_without_separators_on_char_boundaries() {
        let text = "é".repeat(200);
        let chunks = RecursiveChunker::new(10, 0)
            .unwrap()
            .chunk(&doc(&text))
            .await
            .unwrap();
        assert!(chunks.len() > 1);
        assert_eq!(
            chunks.iter().map(|c| c.text.chars().count()).sum::<usize>(),
            200
        );
    }

    #[tokio::test]
    async fn identical_chunks_get_distinct_stable_ids() {
        let text = "same text\n\nsame text\n\nsame text";
        let a = chunker(2, 0).chunk(&doc(text)).await.unwrap();
        assert_eq!(a.len(), 3);
        let ids: std::collections::HashSet<_> = a.iter().map(|c| &c.id).collect();
        assert_eq!(ids.len(), 3);

        // prepending a paragraph must not change the ids of the existing ones
        let b = chunker(2, 0)
            .chunk(&doc(&format!("brand new\n\n{text}")))
            .await
            .unwrap();
        assert!(a.iter().all(|c| b.iter().any(|d| d.id == c.id)));
    }

    #[tokio::test]
    async fn empty_and_blank_documents_yield_nothing() {
        assert!(chunker(10, 0).chunk(&doc("")).await.unwrap().is_empty());
        assert!(
            chunker(10, 0)
                .chunk(&doc("  \n\n "))
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn fixed_size_ignores_paragraphs() {
        let c = FixedSizeChunker::new(10, 0)
            .unwrap()
            .with_tokenizer(Arc::new(WhitespaceTokenizer));
        let text = format!("{}\n\n{}", words(6), words(6));
        let chunks = c.chunk(&doc(&text)).await.unwrap();
        assert!(chunks.iter().any(|c| c.text.contains("\n\n")));
    }
}
