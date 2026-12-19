use std::collections::{HashMap, HashSet};
use std::sync::RwLock;

use async_trait::async_trait;

use super::{ScanPage, ScoredChunk, StoreInfo, StoredDocument, VectorStore};
use crate::error::{RagError, Result};
use crate::filter::Filter;
use crate::model::{Chunk, EmbeddedChunk};

struct Entry {
    chunk: Chunk,
    vector: Vec<f32>,
    norm: f32,
}

#[derive(Default)]
struct Inner {
    entries: HashMap<String, Entry>,
    by_doc: HashMap<String, HashSet<String>>,
    model: Option<String>,
    dims: Option<usize>,
}

/// Brute-force cosine search held in memory. Intended for tests, prototypes
/// and small corpora (up to roughly tens of thousands of chunks).
#[derive(Default)]
pub struct InMemoryVectorStore {
    inner: RwLock<Inner>,
}

impl InMemoryVectorStore {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock_err<T>(_: T) -> RagError {
        RagError::Store("store lock poisoned".into())
    }
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

#[async_trait]
impl VectorStore for InMemoryVectorStore {
    async fn upsert(&self, items: Vec<EmbeddedChunk>) -> Result<()> {
        let mut inner = self.inner.write().map_err(Self::lock_err)?;

        // validate the whole batch first so a bad item cannot leave a partial write
        let mut dims = inner.dims;
        let mut model = inner.model.clone();
        for item in &items {
            let d = *dims.get_or_insert(item.vector.len());
            if item.vector.len() != d {
                return Err(RagError::DimensionMismatch {
                    expected: d,
                    actual: item.vector.len(),
                });
            }
            if d == 0 {
                return Err(RagError::InvalidInput("empty embedding vector".into()));
            }
            let m = model.get_or_insert_with(|| item.embedding_model.clone());
            if *m != item.embedding_model {
                return Err(RagError::ModelMismatch {
                    expected: m.clone(),
                    actual: item.embedding_model.clone(),
                });
            }
        }
        inner.dims = dims;
        inner.model = model;

        for item in items {
            let id = item.chunk.id.clone();
            inner
                .by_doc
                .entry(item.chunk.doc_id.clone())
                .or_default()
                .insert(id.clone());
            let norm = norm(&item.vector);
            inner.entries.insert(
                id,
                Entry {
                    chunk: item.chunk,
                    vector: item.vector,
                    norm,
                },
            );
        }
        Ok(())
    }

    async fn search(
        &self,
        query: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredChunk>> {
        let inner = self.inner.read().map_err(Self::lock_err)?;
        if top_k == 0 || inner.entries.is_empty() {
            return Ok(vec![]);
        }
        if let Some(d) = inner.dims
            && query.len() != d
        {
            return Err(RagError::DimensionMismatch {
                expected: d,
                actual: query.len(),
            });
        }
        let query_norm = norm(query);
        if query_norm == 0.0 {
            return Err(RagError::InvalidInput(
                "query vector has zero length".into(),
            ));
        }

        let mut scored: Vec<(f32, &Entry)> = inner
            .entries
            .values()
            .filter(|e| filter.is_none_or(|f| f.matches(&e.chunk.metadata)))
            .map(|e| {
                let dot: f32 = e.vector.iter().zip(query).map(|(a, b)| a * b).sum();
                let denom = e.norm * query_norm;
                (if denom == 0.0 { 0.0 } else { dot / denom }, e)
            })
            .collect();
        // best first; ties broken by id so results are deterministic
        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.chunk.id.cmp(&b.1.chunk.id))
        });
        scored.truncate(top_k);
        Ok(scored
            .into_iter()
            .map(|(score, e)| ScoredChunk {
                chunk: e.chunk.clone(),
                score,
            })
            .collect())
    }

    async fn chunk_ids(&self, doc_id: &str) -> Result<Vec<String>> {
        let inner = self.inner.read().map_err(Self::lock_err)?;
        Ok(inner
            .by_doc
            .get(doc_id)
            .map(|ids| ids.iter().cloned().collect())
            .unwrap_or_default())
    }

    async fn delete_chunks(&self, ids: &[String]) -> Result<()> {
        let mut inner = self.inner.write().map_err(Self::lock_err)?;
        for id in ids {
            if let Some(entry) = inner.entries.remove(id)
                && let Some(set) = inner.by_doc.get_mut(&entry.chunk.doc_id)
            {
                set.remove(id);
                if set.is_empty() {
                    inner.by_doc.remove(&entry.chunk.doc_id);
                }
            }
        }
        Ok(())
    }

    async fn delete_document(&self, doc_id: &str) -> Result<usize> {
        let mut inner = self.inner.write().map_err(Self::lock_err)?;
        let ids = inner.by_doc.remove(doc_id).unwrap_or_default();
        for id in &ids {
            inner.entries.remove(id);
        }
        Ok(ids.len())
    }

    async fn count(&self) -> Result<usize> {
        Ok(self.inner.read().map_err(Self::lock_err)?.entries.len())
    }

    async fn info(&self) -> Result<StoreInfo> {
        let inner = self.inner.read().map_err(Self::lock_err)?;
        Ok(StoreInfo {
            embedding_model: inner.model.clone(),
            dimensions: inner.dims,
            chunks: inner.entries.len(),
        })
    }

    async fn scan(&self, cursor: Option<&str>, limit: usize) -> Result<ScanPage> {
        let inner = self.inner.read().map_err(Self::lock_err)?;
        let mut ids: Vec<&String> = inner
            .entries
            .keys()
            .filter(|id| cursor.is_none_or(|c| id.as_str() > c))
            .collect();
        ids.sort();
        let more = ids.len() > limit;
        ids.truncate(limit);
        let chunks: Vec<Chunk> = ids
            .iter()
            .map(|id| inner.entries[*id].chunk.clone())
            .collect();
        let next = (more && !chunks.is_empty()).then(|| chunks[chunks.len() - 1].id.clone());
        Ok(ScanPage { chunks, next })
    }

    async fn documents(&self) -> Result<Vec<StoredDocument>> {
        let inner = self.inner.read().map_err(Self::lock_err)?;
        let mut docs: HashMap<&str, StoredDocument> = HashMap::new();
        for entry in inner.entries.values() {
            docs.entry(&entry.chunk.doc_id)
                .and_modify(|d| d.chunks += 1)
                .or_insert_with(|| StoredDocument {
                    doc_id: entry.chunk.doc_id.clone(),
                    source: entry.chunk.source.clone(),
                    chunks: 1,
                });
        }
        let mut out: Vec<_> = docs.into_values().collect();
        out.sort_by(|a, b| a.doc_id.cmp(&b.doc_id));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Metadata, Source, SourceKind, Span};
    use serde_json::json;

    fn item(id: &str, doc: &str, v: Vec<f32>, model: &str, lang: &str) -> EmbeddedChunk {
        let mut metadata = Metadata::new();
        metadata.insert("lang".into(), json!(lang));
        EmbeddedChunk {
            chunk: Chunk {
                id: id.into(),
                doc_id: doc.into(),
                source: Source::new(SourceKind::Memory, doc),
                text: id.into(),
                ordinal: 0,
                span: Span { start: 0, end: 0 },
                parent_id: None,
                metadata,
                content_hash: id.into(),
            },
            vector: v,
            embedding_model: model.into(),
        }
    }

    #[tokio::test]
    async fn ranks_by_cosine_similarity() {
        let s = InMemoryVectorStore::new();
        s.upsert(vec![
            item("x", "d", vec![1.0, 0.0], "m", "en"),
            item("y", "d", vec![0.7, 0.7], "m", "en"),
            item("z", "d", vec![0.0, 1.0], "m", "en"),
        ])
        .await
        .unwrap();
        let hits = s.search(&[1.0, 0.1], 2, None).await.unwrap();
        assert_eq!(
            hits.iter().map(|h| h.chunk.id.as_str()).collect::<Vec<_>>(),
            ["x", "y"]
        );
        assert!(hits[0].score > hits[1].score);
        assert!(hits[0].score <= 1.0 + 1e-6);
    }

    #[tokio::test]
    async fn filters_apply_before_ranking() {
        let s = InMemoryVectorStore::new();
        s.upsert(vec![
            item("en", "d", vec![1.0, 0.0], "m", "en"),
            item("fr", "d", vec![0.9, 0.1], "m", "fr"),
        ])
        .await
        .unwrap();
        let hits = s
            .search(&[1.0, 0.0], 5, Some(&Filter::eq("lang", "fr")))
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].chunk.id, "fr");
    }

    #[tokio::test]
    async fn upsert_replaces_by_id() {
        let s = InMemoryVectorStore::new();
        s.upsert(vec![item("a", "d", vec![1.0, 0.0], "m", "en")])
            .await
            .unwrap();
        s.upsert(vec![item("a", "d", vec![0.0, 1.0], "m", "en")])
            .await
            .unwrap();
        assert_eq!(s.count().await.unwrap(), 1);
        let hits = s.search(&[0.0, 1.0], 1, None).await.unwrap();
        assert!(hits[0].score > 0.99);
    }

    #[tokio::test]
    async fn rejects_dimension_and_model_mismatch_atomically() {
        let s = InMemoryVectorStore::new();
        s.upsert(vec![item("a", "d", vec![1.0, 0.0], "m", "en")])
            .await
            .unwrap();
        let bad_dims = s
            .upsert(vec![
                item("b", "d", vec![1.0, 0.0], "m", "en"),
                item("c", "d", vec![1.0], "m", "en"),
            ])
            .await;
        assert!(matches!(
            bad_dims,
            Err(RagError::DimensionMismatch {
                expected: 2,
                actual: 1
            })
        ));
        assert_eq!(
            s.count().await.unwrap(),
            1,
            "failed batch must not be partially applied"
        );

        let bad_model = s
            .upsert(vec![item("d", "d", vec![1.0, 0.0], "other", "en")])
            .await;
        assert!(matches!(bad_model, Err(RagError::ModelMismatch { .. })));
        assert!(matches!(
            s.search(&[1.0, 0.0, 0.0], 1, None).await,
            Err(RagError::DimensionMismatch { .. })
        ));
    }

    #[tokio::test]
    async fn deletes_by_chunk_and_document() {
        let s = InMemoryVectorStore::new();
        s.upsert(vec![
            item("a", "d1", vec![1.0, 0.0], "m", "en"),
            item("b", "d1", vec![1.0, 0.1], "m", "en"),
            item("c", "d2", vec![1.0, 0.2], "m", "en"),
        ])
        .await
        .unwrap();
        s.delete_chunks(&["a".into(), "missing".into()])
            .await
            .unwrap();
        assert_eq!(s.chunk_ids("d1").await.unwrap(), vec!["b".to_string()]);
        assert_eq!(s.delete_document("d1").await.unwrap(), 1);
        assert_eq!(s.delete_document("d1").await.unwrap(), 0);
        assert_eq!(s.count().await.unwrap(), 1);
    }

    #[tokio::test]
    async fn empty_store_and_zero_k_return_nothing() {
        let s = InMemoryVectorStore::new();
        assert!(s.search(&[1.0], 3, None).await.unwrap().is_empty());
        s.upsert(vec![item("a", "d", vec![1.0], "m", "en")])
            .await
            .unwrap();
        assert!(s.search(&[1.0], 0, None).await.unwrap().is_empty());
        assert!(s.search(&[0.0], 1, None).await.is_err());
    }
}
