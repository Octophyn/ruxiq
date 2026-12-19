use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_models::embedding::EmbeddingModel;

use super::{Reranker, finalize};
use crate::error::{RagError, Result};
use crate::model::Hit;

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

/// Maximal marginal relevance: greedily picks hits that are relevant to the
/// query yet different from what was already picked, so near-duplicate chunks
/// do not crowd out other useful ones.
///
/// Works from fresh embeddings of the candidates (one batch call), so it adds
/// one embedding request per rerank.
pub struct MmrReranker {
    embedder: Arc<dyn EmbeddingModel>,
    lambda: f32,
}

impl MmrReranker {
    /// `lambda` in [0, 1]: 1 is pure relevance, 0 is pure diversity.
    pub fn new(embedder: Arc<dyn EmbeddingModel>, lambda: f32) -> Self {
        Self {
            embedder,
            lambda: lambda.clamp(0.0, 1.0),
        }
    }
}

#[async_trait]
impl Reranker for MmrReranker {
    fn name(&self) -> &str {
        "mmr"
    }

    async fn rerank(&self, query: &str, hits: Vec<Hit>) -> Result<Vec<Hit>> {
        if hits.len() < 2 {
            return Ok(finalize(hits, self.name()));
        }
        let mut texts = vec![query.to_owned()];
        texts.extend(hits.iter().map(|h| h.chunk.text.clone()));
        let mut vectors = self.embedder.batch_embed(&texts).await?;
        if vectors.len() != texts.len() {
            return Err(RagError::Rerank(
                "embedder returned the wrong number of vectors".into(),
            ));
        }
        let query_vec = vectors.remove(0);
        let relevance: Vec<f32> = vectors.iter().map(|v| cosine(&query_vec, v)).collect();

        let mut remaining: Vec<usize> = (0..hits.len()).collect();
        let mut selected: Vec<(usize, f32)> = Vec::with_capacity(hits.len());
        while !remaining.is_empty() {
            let (pos, score) = remaining
                .iter()
                .enumerate()
                .map(|(pos, &i)| {
                    let redundancy = selected
                        .iter()
                        .map(|&(j, _)| cosine(&vectors[i], &vectors[j]))
                        .fold(0.0f32, f32::max);
                    (
                        pos,
                        self.lambda * relevance[i] - (1.0 - self.lambda) * redundancy,
                    )
                })
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .expect("remaining is non-empty");
            selected.push((remaining.remove(pos), score));
        }

        // MMR scores shrink as redundancy grows; keep them strictly ordered by pick order
        let mut slots: Vec<Option<Hit>> = hits.into_iter().map(Some).collect();
        let n = selected.len();
        let out = selected
            .into_iter()
            .enumerate()
            .map(|(order, (i, mmr))| {
                let mut hit = slots[i].take().expect("each hit is selected once");
                hit.score = mmr + (n - order) as f32 * 1e-6;
                hit
            })
            .collect();
        Ok(finalize(out, self.name()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::tests_support::hit_with_score;
    use ruxiq_testkit::HashEmbedder;

    fn hit(id: &str, text: &str) -> Hit {
        let mut h = hit_with_score(id, 1.0);
        h.chunk.text = text.into();
        h
    }

    fn corpus() -> Vec<Hit> {
        vec![
            hit("dup1", "rust ownership borrowing lifetimes"),
            hit("dup2", "rust ownership borrowing lifetimes explained"),
            hit("other", "rust cargo workspace features"),
        ]
    }

    fn ids(hits: &[Hit]) -> Vec<&str> {
        hits.iter().map(|h| h.chunk.id.as_str()).collect()
    }

    #[tokio::test]
    async fn pure_relevance_keeps_near_duplicates_adjacent() {
        let r = MmrReranker::new(Arc::new(HashEmbedder::default()), 1.0);
        let out = r
            .rerank("rust ownership borrowing", corpus())
            .await
            .unwrap();
        assert_eq!(ids(&out)[2], "other");
    }

    #[tokio::test]
    async fn diversity_pushes_the_near_duplicate_down() {
        let r = MmrReranker::new(Arc::new(HashEmbedder::default()), 0.3);
        let out = r
            .rerank("rust ownership borrowing", corpus())
            .await
            .unwrap();
        let order = ids(&out);
        let dup_gap = order.iter().position(|i| i.starts_with("dup")).unwrap();
        assert_eq!(dup_gap, 0, "the most relevant still leads");
        assert_eq!(order[1], "other", "the distinct chunk beats the duplicate");
        assert_eq!(out.iter().map(|h| h.rank).collect::<Vec<_>>(), [1, 2, 3]);
    }

    #[tokio::test]
    async fn trivial_inputs_pass_through_without_embedding() {
        let e = Arc::new(HashEmbedder::default());
        let r = MmrReranker::new(e.clone(), 0.5);
        assert!(r.rerank("q", vec![]).await.unwrap().is_empty());
        assert_eq!(r.rerank("q", vec![hit("a", "x")]).await.unwrap().len(), 1);
        assert_eq!(e.calls(), 0);
    }
}
