//! A deterministic embedder, so retrieval code can be tested without a real model.

use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use ruxiq_models::embedding::EmbeddingModel;
use ruxiq_models::error::ModelError;

/// Deterministic bag-of-words embedder: words are hashed into a fixed number
/// of buckets and the vector is L2 normalised. Texts sharing words get similar
/// vectors, which is enough to exercise retrieval logic. It has no semantic
/// understanding and must not be used outside tests.
pub struct HashEmbedder {
    dims: usize,
    calls: AtomicUsize,
    texts: AtomicUsize,
}

impl HashEmbedder {
    /// An embedder of `dims` dimensions (at least 1).
    pub fn new(dims: usize) -> Self {
        Self {
            dims: dims.max(1),
            calls: AtomicUsize::new(0),
            texts: AtomicUsize::new(0),
        }
    }

    /// Number of `batch_embed` calls so far.
    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    /// Total number of texts embedded so far.
    pub fn texts_embedded(&self) -> usize {
        self.texts.load(Ordering::SeqCst)
    }

    fn embed_one(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0f32; self.dims];
        for word in text
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
        {
            // FNV-1a
            let mut h: u64 = 0xcbf29ce484222325;
            for b in word.bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
            }
            v[(h % self.dims as u64) as usize] += 1.0;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm == 0.0 {
            v[0] = 1.0; // keep every vector non-zero so cosine is defined
        } else {
            v.iter_mut().for_each(|x| *x /= norm);
        }
        v
    }
}

impl Default for HashEmbedder {
    fn default() -> Self {
        Self::new(256)
    }
}

#[async_trait]
impl EmbeddingModel for HashEmbedder {
    fn model(&self) -> &str {
        "hash-embedder"
    }

    async fn batch_embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, ModelError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.texts.fetch_add(texts.len(), Ordering::SeqCst);
        Ok(texts.iter().map(|t| self.embed_one(t)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cos(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[tokio::test]
    async fn similar_texts_score_higher_and_counts_are_tracked() {
        let e = HashEmbedder::default();
        let v = e
            .batch_embed(&[
                "rust async runtime".into(),
                "async rust tokio".into(),
                "banana bread recipe".into(),
            ])
            .await
            .unwrap();
        assert!(cos(&v[0], &v[1]) > cos(&v[0], &v[2]));
        assert_eq!((e.calls(), e.texts_embedded()), (1, 3));
        assert!((cos(&v[0], &v[0]) - 1.0).abs() < 1e-5);
    }

    #[tokio::test]
    async fn empty_text_still_yields_a_usable_vector() {
        let v = HashEmbedder::new(8).embed("   ").await.unwrap();
        assert!((v.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-5);
    }
}
