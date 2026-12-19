use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_models::embedding::EmbeddingModel;
use serde_json::json;

use super::sentences::split_sentences;
use super::{Chunker, RecursiveChunker, assemble};
use crate::error::{RagError, Result};
use crate::model::{Chunk, Document, Metadata, Span};
use crate::tokenizer::{ApproxTokenizer, Tokenizer};

fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        1.0
    } else {
        1.0 - dot / (na * nb)
    }
}

/// Linear-interpolated percentile (`p` in 0..=100) of `values`.
fn percentile(values: &[f32], p: f32) -> f32 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    let pos = (p.clamp(0.0, 100.0) / 100.0) * (sorted.len() - 1) as f32;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f32)
}

/// Splits where the topic changes: sentences are embedded, and a boundary is
/// placed where the distance between neighbouring sentences is unusually large.
///
/// Cost: one embedding per sentence of every document (batched), so use it on
/// content where chunk coherence matters more than ingestion cost. Chunks are
/// kept within `max_tokens` (oversized topics are split further) and tiny ones
/// are merged into a neighbour.
#[derive(Clone)]
pub struct SemanticChunker {
    embedder: Arc<dyn EmbeddingModel>,
    max_tokens: usize,
    min_tokens: usize,
    /// Neighbouring sentences blended into each sentence's embedding (0 = the sentence alone).
    window: usize,
    percentile: f32,
    min_distance: Option<f32>,
    batch_size: usize,
    tokenizer: Arc<dyn Tokenizer>,
    fallback: RecursiveChunker,
}

impl SemanticChunker {
    /// Chunks of at most `max_tokens`, broken where `embedder` sees the topic change.
    pub fn new(embedder: Arc<dyn EmbeddingModel>, max_tokens: usize) -> Result<Self> {
        Ok(Self {
            embedder,
            max_tokens,
            min_tokens: (max_tokens / 8).max(1),
            window: 1,
            percentile: 90.0,
            min_distance: None,
            batch_size: 64,
            tokenizer: Arc::new(ApproxTokenizer),
            fallback: RecursiveChunker::new(max_tokens, 0)?,
        })
    }

    /// Counts tokens with `tokenizer`.
    pub fn with_tokenizer(mut self, tokenizer: Arc<dyn Tokenizer>) -> Self {
        self.fallback = self.fallback.with_tokenizer(tokenizer.clone());
        self.tokenizer = tokenizer;
        self
    }

    /// Break where the distance exceeds this percentile of all neighbour distances
    /// in the document (default 90: roughly the top tenth become boundaries).
    pub fn breakpoint_percentile(mut self, p: f32) -> Self {
        self.percentile = p.clamp(0.0, 100.0);
        self
    }

    /// Never break below this cosine distance, however high its percentile. Stops
    /// single-topic documents from being cut at arbitrary points.
    pub fn min_break_distance(mut self, d: f32) -> Self {
        self.min_distance = Some(d);
        self
    }

    /// Smallest chunk worth making (default an eighth of `max_tokens`).
    pub fn min_tokens(mut self, n: usize) -> Self {
        self.min_tokens = n;
        self
    }

    /// Sentences on each side compared when looking for a break (default 1).
    pub fn window(mut self, n: usize) -> Self {
        self.window = n;
        self
    }

    async fn embed_sentences(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for batch in texts.chunks(self.batch_size) {
            let vectors = self.embedder.batch_embed(batch).await?;
            if vectors.len() != batch.len() {
                return Err(RagError::Store(
                    "embedder returned the wrong number of vectors".into(),
                ));
            }
            out.extend(vectors);
        }
        Ok(out)
    }
}

#[async_trait]
impl Chunker for SemanticChunker {
    async fn chunk(&self, doc: &Document) -> Result<Vec<Chunk>> {
        let text = doc.content.as_str();
        let sentences = split_sentences(text);
        if sentences.is_empty() {
            return Ok(vec![]);
        }

        // sentence index ranges [start, end) forming each topic group
        let mut groups: Vec<(usize, usize)> = Vec::new();
        if sentences.len() <= 2 {
            groups.push((0, sentences.len()));
        } else {
            let windows: Vec<String> = (0..sentences.len())
                .map(|i| {
                    let lo = i.saturating_sub(self.window);
                    let hi = (i + self.window + 1).min(sentences.len());
                    text[sentences[lo].start..sentences[hi - 1].end].to_owned()
                })
                .collect();
            let vectors = self.embed_sentences(&windows).await?;
            let distances: Vec<f32> = vectors
                .windows(2)
                .map(|w| cosine_distance(&w[0], &w[1]))
                .collect();
            let threshold =
                percentile(&distances, self.percentile).max(self.min_distance.unwrap_or(f32::MIN));

            let mut start = 0;
            for (i, d) in distances.iter().enumerate() {
                if *d > threshold {
                    groups.push((start, i + 1));
                    start = i + 1;
                }
            }
            groups.push((start, sentences.len()));
        }

        let tokens_of = |g: &(usize, usize)| {
            self.tokenizer
                .count(&text[sentences[g.0].start..sentences[g.1 - 1].end])
        };

        // fold undersized groups into the previous one while the result still fits
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for g in groups {
            match merged.last_mut() {
                Some(prev)
                    if (tokens_of(&g) < self.min_tokens || tokens_of(prev) < self.min_tokens)
                        && tokens_of(&(prev.0, g.1)) <= self.max_tokens =>
                {
                    prev.1 = g.1;
                }
                _ => merged.push(g),
            }
        }

        let mut parts: Vec<(Span, Metadata)> = Vec::new();
        for g in merged {
            let span = Span {
                start: sentences[g.0].start,
                end: sentences[g.1 - 1].end,
            };
            let mut meta = Metadata::new();
            meta.insert("chunking".into(), json!("semantic"));
            if tokens_of(&g) <= self.max_tokens {
                parts.push((span, meta));
            } else {
                // one topic larger than the budget: split it on structure
                for piece in self.fallback.split(&text[span.start..span.end], span.start) {
                    parts.push((piece, meta.clone()));
                }
            }
        }
        Ok(assemble(doc, parts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Source, SourceKind};
    use crate::tokenizer::WhitespaceTokenizer;
    use ruxiq_testkit::HashEmbedder;

    fn doc(text: &str) -> Document {
        Document::new(Source::new(SourceKind::Memory, "t"), text)
    }

    fn chunker(max: usize) -> SemanticChunker {
        SemanticChunker::new(Arc::new(HashEmbedder::new(512)), max)
            .unwrap()
            .with_tokenizer(Arc::new(WhitespaceTokenizer))
            .window(0)
            .min_tokens(1)
    }

    const TWO_TOPICS: &str = "Rust ownership rules govern borrowing in Rust. Ownership in Rust prevents data races. Borrowing in Rust is checked at compile time. \
        Banana bread needs ripe bananas and flour. Bake the banana bread with butter and sugar. Cool the banana bread before slicing.";

    #[test]
    fn percentiles_interpolate() {
        let v = [0.0, 1.0, 2.0, 3.0, 4.0];
        assert_eq!(percentile(&v, 0.0), 0.0);
        assert_eq!(percentile(&v, 100.0), 4.0);
        assert_eq!(percentile(&v, 50.0), 2.0);
        assert!((percentile(&v, 90.0) - 3.6).abs() < 1e-6);
        assert_eq!(percentile(&[7.0], 90.0), 7.0);
    }

    #[tokio::test]
    async fn splits_at_the_topic_change() {
        let chunks = chunker(100).chunk(&doc(TWO_TOPICS)).await.unwrap();
        assert_eq!(
            chunks.len(),
            2,
            "{:#?}",
            chunks.iter().map(|c| &c.text).collect::<Vec<_>>()
        );
        assert!(chunks[0].text.contains("compile time") && !chunks[0].text.contains("Banana"));
        assert!(chunks[1].text.starts_with("Banana bread needs"));
        assert_eq!(chunks[0].metadata["chunking"], "semantic");
    }

    #[tokio::test]
    async fn spans_point_back_into_the_document() {
        let d = doc(TWO_TOPICS);
        for c in chunker(100).chunk(&d).await.unwrap() {
            assert_eq!(&d.content[c.span.start..c.span.end], c.text);
        }
    }

    #[tokio::test]
    async fn a_distance_floor_prevents_arbitrary_cuts_in_a_single_topic() {
        let one_topic = "Rust ownership is central. Rust ownership prevents leaks. Rust ownership enables safety. Rust ownership is checked early.";
        let arbitrary = chunker(100).chunk(&doc(one_topic)).await.unwrap();
        assert!(
            arbitrary.len() > 1,
            "without a floor the percentile always cuts somewhere"
        );
        let floored = chunker(100)
            .min_break_distance(0.9)
            .chunk(&doc(one_topic))
            .await
            .unwrap();
        assert_eq!(floored.len(), 1);
    }

    #[tokio::test]
    async fn oversized_topics_are_split_and_tiny_groups_merged() {
        let long_topic = (0..12)
            .map(|i| format!("Rust sentence number {i} about ownership."))
            .collect::<Vec<_>>()
            .join(" ");
        let text = format!("{long_topic} Banana bread. Cooking tips here.");
        let chunks = chunker(15)
            .min_break_distance(0.8)
            .chunk(&doc(&text))
            .await
            .unwrap();
        assert!(
            chunks
                .iter()
                .all(|c| WhitespaceTokenizer.count(&c.text) <= 15),
            "{:?}",
            chunks.iter().map(|c| c.text.clone()).collect::<Vec<_>>()
        );
        assert!(chunks.len() >= 4);
    }

    #[tokio::test]
    async fn short_and_empty_documents_need_no_embedding() {
        let e = Arc::new(HashEmbedder::default());
        let c = SemanticChunker::new(e.clone(), 100).unwrap();
        assert!(c.chunk(&doc("")).await.unwrap().is_empty());
        assert_eq!(c.chunk(&doc("Just one. Or two.")).await.unwrap().len(), 1);
        assert_eq!(e.calls(), 0);
    }

    #[tokio::test]
    async fn sentences_are_embedded_in_batches() {
        let e = Arc::new(HashEmbedder::default());
        let c = SemanticChunker::new(e.clone(), 100).unwrap().window(0);
        let c = SemanticChunker { batch_size: 2, ..c };
        c.chunk(&doc(TWO_TOPICS)).await.unwrap();
        assert_eq!(e.texts_embedded(), 6);
        assert_eq!(e.calls(), 3);
    }
}
