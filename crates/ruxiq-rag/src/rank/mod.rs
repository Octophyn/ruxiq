#[cfg(feature = "rerank-http")]
mod http;
mod llm;
mod mmr;

#[cfg(feature = "rerank-http")]
pub use http::{HttpReranker, HttpRerankerConfig};
pub use llm::LlmReranker;
pub use mmr::MmrReranker;

use std::sync::Arc;

use async_trait::async_trait;

use crate::error::Result;
use crate::model::Hit;
use crate::retrieve::{Query, Retriever};

/// Reorders (and may drop) retrieved hits using a more expensive relevance
/// signal than the first-stage retriever had.
///
/// Implementors must return a subset of the given hits (never new ones, chunks unchanged), best first, with
/// `rank` renumbered from 1. No method has a default.
///
/// Check an implementation with `ruxiq_testkit::conformance::reranker`.
#[async_trait]
pub trait Reranker: Send + Sync {
    /// Names the reranker in hits.
    fn name(&self) -> &str;

    /// Returns hits best first with updated scores. Implementations must not
    /// invent hits; they may return fewer than they were given.
    async fn rerank(&self, query: &str, hits: Vec<Hit>) -> Result<Vec<Hit>>;
}

/// Sorts by descending score, then re-ranks and labels the hits.
pub(crate) fn finalize(mut hits: Vec<Hit>, reranker: &str) -> Vec<Hit> {
    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.chunk.id.cmp(&b.chunk.id))
    });
    for (i, hit) in hits.iter_mut().enumerate() {
        hit.rank = i + 1;
        if !hit.retriever.ends_with(reranker) {
            hit.retriever = format!("{}>{}", hit.retriever, reranker);
        }
    }
    hits
}

/// Two-stage retrieval: fetch generously from `inner`, rerank, keep the best `top_k`.
pub struct RerankingRetriever {
    inner: Arc<dyn Retriever>,
    reranker: Arc<dyn Reranker>,
    candidate_multiplier: usize,
    /// `inner>reranker`, the label every hit carries.
    name: String,
}

impl RerankingRetriever {
    /// Reranks the hits of `inner` with `reranker`.
    pub fn new(inner: Arc<dyn Retriever>, reranker: Arc<dyn Reranker>) -> Self {
        let name = format!("{}>{}", inner.name(), reranker.name());
        Self {
            inner,
            reranker,
            candidate_multiplier: 4,
            name,
        }
    }

    /// First stage fetches `top_k * n` candidates.
    pub fn candidate_multiplier(mut self, n: usize) -> Self {
        self.candidate_multiplier = n.max(1);
        self
    }
}

#[async_trait]
impl Retriever for RerankingRetriever {
    fn name(&self) -> &str {
        &self.name
    }

    async fn retrieve(&self, query: &Query) -> Result<Vec<Hit>> {
        let mut first_stage = query.clone();
        first_stage.top_k = query.top_k.saturating_mul(self.candidate_multiplier);
        // first-stage scores are not comparable with reranker scores
        first_stage.min_score = None;

        let candidates = self.inner.retrieve(&first_stage).await?;
        if candidates.is_empty() {
            return Ok(candidates);
        }
        let mut hits = self.reranker.rerank(&query.text, candidates).await?;
        if let Some(min) = query.min_score {
            hits.retain(|h| h.score >= min);
        }
        hits.truncate(query.top_k);
        for (i, hit) in hits.iter_mut().enumerate() {
            hit.rank = i + 1;
            // including candidates a reranker passed through without grading
            hit.retriever.clone_from(&self.name);
        }
        Ok(hits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::RagError;
    use crate::eval::tests_support::hit_with_score;

    struct Fixed(Vec<Hit>);

    #[async_trait]
    impl Retriever for Fixed {
        fn name(&self) -> &str {
            "fixed"
        }
        async fn retrieve(&self, q: &Query) -> Result<Vec<Hit>> {
            Ok(self.0.iter().take(q.top_k).cloned().collect())
        }
    }

    /// Scores by reversing the incoming order, so reranking is observable.
    struct Reverse;

    #[async_trait]
    impl Reranker for Reverse {
        fn name(&self) -> &str {
            "reverse"
        }
        async fn rerank(&self, _: &str, hits: Vec<Hit>) -> Result<Vec<Hit>> {
            let n = hits.len();
            let hits = hits
                .into_iter()
                .enumerate()
                .map(|(i, mut h)| {
                    h.score = i as f32 / n as f32;
                    h
                })
                .collect();
            Ok(finalize(hits, self.name()))
        }
    }

    fn corpus() -> Arc<dyn Retriever> {
        Arc::new(Fixed(
            ["a", "b", "c", "d", "e", "f"]
                .iter()
                .map(|i| hit_with_score(i, 1.0))
                .collect(),
        ))
    }

    #[tokio::test]
    async fn fetches_extra_candidates_then_truncates() {
        let r = RerankingRetriever::new(corpus(), Arc::new(Reverse)).candidate_multiplier(3);
        let hits = r.retrieve(&Query::new("q").top_k(2)).await.unwrap();
        // 2*3 = 6 candidates were reranked in reverse, best two kept
        let ids: Vec<_> = hits.iter().map(|h| h.chunk.id.as_str()).collect();
        assert_eq!(ids, ["f", "e"]);
        assert_eq!(hits.iter().map(|h| h.rank).collect::<Vec<_>>(), [1, 2]);
        assert!(hits[0].retriever.ends_with(">reverse"));
    }

    #[tokio::test]
    async fn min_score_applies_to_reranker_scores() {
        let r = RerankingRetriever::new(corpus(), Arc::new(Reverse));
        let hits = r
            .retrieve(&Query::new("q").top_k(6).min_score(0.7))
            .await
            .unwrap();
        assert!(!hits.is_empty() && hits.iter().all(|h| h.score >= 0.7));
    }

    #[tokio::test]
    async fn empty_first_stage_skips_the_reranker() {
        struct Boom;
        #[async_trait]
        impl Reranker for Boom {
            fn name(&self) -> &str {
                "boom"
            }
            async fn rerank(&self, _: &str, _: Vec<Hit>) -> Result<Vec<Hit>> {
                Err(RagError::Rerank("must not be called".into()))
            }
        }
        let r = RerankingRetriever::new(Arc::new(Fixed(vec![])), Arc::new(Boom));
        assert!(r.retrieve(&Query::new("q")).await.unwrap().is_empty());
    }

    #[test]
    fn finalize_is_idempotent_about_labels() {
        let once = finalize(vec![hit_with_score("a", 1.0)], "x");
        let twice = finalize(once, "x");
        assert_eq!(twice[0].retriever, "t>x");
    }
}
