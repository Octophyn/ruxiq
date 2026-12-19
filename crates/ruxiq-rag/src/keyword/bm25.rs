use std::collections::{HashMap, HashSet};
use std::sync::RwLock;

use async_trait::async_trait;

use super::KeywordIndex;
use crate::error::{RagError, Result};
use crate::filter::Filter;
use crate::model::Chunk;
use crate::store::ScoredChunk;

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he", "in", "is", "it",
    "its", "of", "on", "or", "that", "the", "to", "was", "were", "will", "with",
];

/// BM25 settings.
#[derive(Debug, Clone)]
pub struct Bm25Config {
    /// Term frequency saturation (typical 1.2 to 2.0).
    pub k1: f32,
    /// Length normalisation (0 = none, 1 = full).
    pub b: f32,
    /// Drop common English stopwords from queries. Documents are always indexed
    /// in full (IDF already discounts common words), so a query made only of
    /// stopwords can still be answered.
    pub stopwords: bool,
}

impl Default for Bm25Config {
    fn default() -> Self {
        Self {
            k1: 1.2,
            b: 0.75,
            stopwords: true,
        }
    }
}

struct Entry {
    chunk: Chunk,
    tf: HashMap<String, u32>,
    len: usize,
}

#[derive(Default)]
struct Inner {
    entries: HashMap<String, Entry>,
    postings: HashMap<String, HashSet<String>>,
    by_doc: HashMap<String, HashSet<String>>,
    total_len: usize,
}

impl Inner {
    fn remove_doc(&mut self, doc_id: &str) -> usize {
        let ids = self.by_doc.remove(doc_id).unwrap_or_default();
        for id in &ids {
            if let Some(entry) = self.entries.remove(id) {
                self.total_len -= entry.len;
                for term in entry.tf.keys() {
                    if let Some(set) = self.postings.get_mut(term) {
                        set.remove(id);
                        if set.is_empty() {
                            self.postings.remove(term);
                        }
                    }
                }
            }
        }
        ids.len()
    }
}

/// In-memory inverted index scored with Okapi BM25.
///
/// Tokenisation is lowercase alphanumeric words, so languages written without
/// spaces (Chinese, Japanese) are not segmented.
pub struct Bm25Index {
    config: Bm25Config,
    inner: RwLock<Inner>,
}

impl Default for Bm25Index {
    fn default() -> Self {
        Self::new(Bm25Config::default())
    }
}

impl Bm25Index {
    /// An empty index.
    pub fn new(config: Bm25Config) -> Self {
        Self {
            config,
            inner: RwLock::new(Inner::default()),
        }
    }

    fn tokens(&self, text: &str, drop_stopwords: bool) -> Vec<String> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .filter(|t| !(drop_stopwords && STOPWORDS.contains(t)))
            .map(str::to_owned)
            .collect()
    }

    fn lock_err<T>(_: T) -> RagError {
        RagError::Store("index lock poisoned".into())
    }
}

#[async_trait]
impl KeywordIndex for Bm25Index {
    async fn replace_document(&self, doc_id: &str, chunks: &[Chunk]) -> Result<()> {
        // tokenise outside the lock
        let prepared: Vec<(&Chunk, HashMap<String, u32>, usize)> = chunks
            .iter()
            .map(|c| {
                let tokens = self.tokens(&c.indexed_text(), false);
                let len = tokens.len();
                let mut tf = HashMap::new();
                for t in tokens {
                    *tf.entry(t).or_insert(0u32) += 1;
                }
                (c, tf, len)
            })
            .collect();

        let mut inner = self.inner.write().map_err(Self::lock_err)?;
        inner.remove_doc(doc_id);
        for (chunk, tf, len) in prepared {
            for term in tf.keys() {
                inner
                    .postings
                    .entry(term.clone())
                    .or_default()
                    .insert(chunk.id.clone());
            }
            inner
                .by_doc
                .entry(doc_id.to_owned())
                .or_default()
                .insert(chunk.id.clone());
            inner.total_len += len;
            inner.entries.insert(
                chunk.id.clone(),
                Entry {
                    chunk: chunk.clone(),
                    tf,
                    len,
                },
            );
        }
        Ok(())
    }

    async fn delete_document(&self, doc_id: &str) -> Result<usize> {
        Ok(self
            .inner
            .write()
            .map_err(Self::lock_err)?
            .remove_doc(doc_id))
    }

    async fn search(
        &self,
        query: &str,
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredChunk>> {
        let mut terms = self.tokens(query, self.config.stopwords);
        if terms.is_empty() {
            // a query made only of stopwords ("to be or not to be") still deserves an answer
            terms = self.tokens(query, false);
        }
        terms.sort();
        terms.dedup();

        let inner = self.inner.read().map_err(Self::lock_err)?;
        let n = inner.entries.len();
        if top_k == 0 || n == 0 || terms.is_empty() {
            return Ok(vec![]);
        }
        let avg_len = (inner.total_len as f32 / n as f32).max(1.0);
        let (k1, b) = (self.config.k1, self.config.b);

        let mut scores: HashMap<&str, f32> = HashMap::new();
        for term in &terms {
            let Some(ids) = inner.postings.get(term) else {
                continue;
            };
            let df = ids.len() as f32;
            let idf = (1.0 + (n as f32 - df + 0.5) / (df + 0.5)).ln();
            for id in ids {
                let entry = &inner.entries[id];
                if filter.is_some_and(|f| !f.matches(&entry.chunk.metadata)) {
                    continue;
                }
                let tf = entry.tf[term] as f32;
                let norm = 1.0 - b + b * entry.len as f32 / avg_len;
                *scores.entry(id.as_str()).or_insert(0.0) +=
                    idf * tf * (k1 + 1.0) / (tf + k1 * norm);
            }
        }

        let mut ranked: Vec<(&str, f32)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        ranked.truncate(top_k);
        Ok(ranked
            .into_iter()
            .map(|(id, score)| ScoredChunk {
                chunk: inner.entries[id].chunk.clone(),
                score,
            })
            .collect())
    }

    async fn count(&self) -> Result<usize> {
        Ok(self.inner.read().map_err(Self::lock_err)?.entries.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Metadata, Source, SourceKind, Span};
    use serde_json::json;

    fn chunk(id: &str, doc: &str, text: &str, lang: &str) -> Chunk {
        let mut metadata = Metadata::new();
        metadata.insert("lang".into(), json!(lang));
        Chunk {
            id: id.into(),
            doc_id: doc.into(),
            source: Source::new(SourceKind::Memory, doc),
            text: text.into(),
            ordinal: 0,
            span: Span { start: 0, end: 0 },
            parent_id: None,
            metadata,
            content_hash: id.into(),
        }
    }

    async fn index(chunks: Vec<Chunk>) -> Bm25Index {
        let idx = Bm25Index::default();
        for c in chunks {
            let doc = c.doc_id.clone();
            idx.replace_document(&doc, &[c]).await.unwrap();
        }
        idx
    }

    fn ids(hits: &[ScoredChunk]) -> Vec<&str> {
        hits.iter().map(|h| h.chunk.id.as_str()).collect()
    }

    #[tokio::test]
    async fn rare_terms_outweigh_common_ones() {
        let idx = index(vec![
            chunk("a", "d1", "error handling in rust", "en"),
            chunk("b", "d2", "error codes list", "en"),
            chunk("c", "d3", "error recovery error messages", "en"),
            chunk("d", "d4", "serde deserialization guide", "en"),
        ])
        .await;
        // "serde" is rare, "error" is common
        let hits = idx.search("error serde", 4, None).await.unwrap();
        assert_eq!(hits[0].chunk.id, "d");
    }

    #[tokio::test]
    async fn term_frequency_saturates_and_length_is_normalised() {
        let idx = index(vec![
            chunk("short", "d1", "tokio runtime", "en"),
            chunk(
                "long",
                "d2",
                &format!("tokio runtime {}", "filler ".repeat(100)),
                "en",
            ),
        ])
        .await;
        let hits = idx.search("tokio", 2, None).await.unwrap();
        assert_eq!(ids(&hits), ["short", "long"]);
    }

    #[tokio::test]
    async fn only_matching_chunks_are_returned() {
        let idx = index(vec![
            chunk("a", "d1", "apples", "en"),
            chunk("b", "d2", "oranges", "en"),
        ])
        .await;
        assert_eq!(
            ids(&idx.search("apples pears", 5, None).await.unwrap()),
            ["a"]
        );
        assert!(idx.search("kiwi", 5, None).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn stopword_only_queries_fall_back_to_raw_terms() {
        let idx = index(vec![chunk("a", "d1", "to be or not to be", "en")]).await;
        assert_eq!(ids(&idx.search("to be", 5, None).await.unwrap()), ["a"]);
    }

    #[tokio::test]
    async fn filters_apply() {
        let idx = index(vec![
            chunk("en", "d1", "hello world", "en"),
            chunk("fr", "d2", "hello monde", "fr"),
        ])
        .await;
        let hits = idx
            .search("hello", 5, Some(&Filter::eq("lang", "fr")))
            .await
            .unwrap();
        assert_eq!(ids(&hits), ["fr"]);
    }

    #[tokio::test]
    async fn replace_document_swaps_content_and_cleans_postings() {
        let idx = Bm25Index::default();
        idx.replace_document("d", &[chunk("old", "d", "legacy parser", "en")])
            .await
            .unwrap();
        idx.replace_document("d", &[chunk("new", "d", "modern lexer", "en")])
            .await
            .unwrap();
        assert!(idx.search("legacy", 5, None).await.unwrap().is_empty());
        assert_eq!(ids(&idx.search("modern", 5, None).await.unwrap()), ["new"]);
        assert_eq!(idx.count().await.unwrap(), 1);
        assert_eq!(idx.delete_document("d").await.unwrap(), 1);
        assert_eq!(idx.count().await.unwrap(), 0);
        let inner = idx.inner.read().unwrap_or_else(|e| e.into_inner());
        assert!(inner.postings.is_empty() && inner.total_len == 0);
    }

    #[tokio::test]
    async fn punctuation_case_and_unicode_are_handled() {
        let idx = index(vec![chunk("a", "d", "Café-au-lait, naïve!", "en")]).await;
        assert_eq!(ids(&idx.search("CAFÉ", 5, None).await.unwrap()), ["a"]);
        assert_eq!(ids(&idx.search("naïve", 5, None).await.unwrap()), ["a"]);
    }

    #[tokio::test]
    async fn empty_inputs_are_safe() {
        let idx = Bm25Index::default();
        assert!(idx.search("anything", 5, None).await.unwrap().is_empty());
        idx.replace_document("d", &[]).await.unwrap();
        assert!(idx.search("", 5, None).await.unwrap().is_empty());
        assert_eq!(idx.delete_document("missing").await.unwrap(), 0);
    }
}
