use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use futures_util::future::join_all;

use super::{Query, Retriever};
use crate::error::{RagError, Result};
use crate::model::Hit;

/// How ranked lists from several retrievers are merged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fusion {
    /// Reciprocal rank fusion: `sum(weight / (k + rank))`. Needs no score
    /// calibration between retrievers, which is why it is the default.
    Rrf {
        /// Damping constant; 60 is usual.
        k: f32,
    },
    /// Min-max normalise each list's scores to [0, 1], then take the weighted sum.
    WeightedScore,
}

impl Default for Fusion {
    fn default() -> Self {
        Fusion::Rrf { k: 60.0 }
    }
}

/// Merges the results of several retrievers (typically vector + keyword).
pub struct HybridRetriever {
    members: Vec<(Arc<dyn Retriever>, f32)>,
    fusion: Fusion,
    /// Each member is asked for `top_k * candidate_multiplier` hits before fusion.
    candidate_multiplier: usize,
    allow_partial: bool,
}

impl HybridRetriever {
    /// No retrievers yet.
    pub fn new(fusion: Fusion) -> Self {
        Self {
            members: vec![],
            fusion,
            candidate_multiplier: 3,
            allow_partial: false,
        }
    }

    /// Vector + keyword with equal weight and RRF.
    pub fn rrf(retrievers: Vec<Arc<dyn Retriever>>) -> Self {
        retrievers
            .into_iter()
            .fold(Self::new(Fusion::default()), |h, r| h.with(r, 1.0))
    }

    /// Adds a retriever with this weight.
    pub fn with(mut self, retriever: Arc<dyn Retriever>, weight: f32) -> Self {
        self.members.push((retriever, weight));
        self
    }

    /// Each retriever is asked for `top_k * n` hits before fusion (default 3).
    pub fn candidate_multiplier(mut self, n: usize) -> Self {
        self.candidate_multiplier = n.max(1);
        self
    }

    /// Keep going when some members fail as long as at least one succeeds.
    /// Off by default so a broken index is not silently masked.
    pub fn allow_partial(mut self, allow: bool) -> Self {
        self.allow_partial = allow;
        self
    }
}

pub(crate) fn fuse(fusion: Fusion, lists: &[(Vec<Hit>, f32)]) -> Vec<(Hit, f32)> {
    let mut merged: HashMap<String, (Hit, f32)> = HashMap::new();
    for (hits, weight) in lists {
        let (lo, hi) = hits.iter().fold((f32::MAX, f32::MIN), |(lo, hi), h| {
            (lo.min(h.score), hi.max(h.score))
        });
        for (i, hit) in hits.iter().enumerate() {
            let contribution = match fusion {
                Fusion::Rrf { k } => weight / (k + (i + 1) as f32),
                Fusion::WeightedScore if hi > lo => weight * (hit.score - lo) / (hi - lo),
                Fusion::WeightedScore => *weight,
            };
            merged
                .entry(hit.chunk.id.clone())
                .and_modify(|(_, s)| *s += contribution)
                .or_insert_with(|| (hit.clone(), contribution));
        }
    }
    let mut out: Vec<(Hit, f32)> = merged.into_values().collect();
    out.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.chunk.id.cmp(&b.0.chunk.id))
    });
    out
}

#[async_trait]
impl Retriever for HybridRetriever {
    fn name(&self) -> &str {
        "hybrid"
    }

    async fn retrieve(&self, query: &Query) -> Result<Vec<Hit>> {
        if self.members.is_empty() {
            return Err(RagError::Config("hybrid retriever has no members".into()));
        }
        let mut member_query = query.clone();
        member_query.top_k = query.top_k.saturating_mul(self.candidate_multiplier);
        member_query.min_score = None; // scores from different retrievers are not comparable

        let results = join_all(self.members.iter().map(|(r, _)| r.retrieve(&member_query))).await;

        let mut lists = Vec::new();
        let mut first_error = None;
        for (result, (_, weight)) in results.into_iter().zip(&self.members) {
            match result {
                Ok(hits) => lists.push((hits, *weight)),
                Err(e) if self.allow_partial => first_error = first_error.or(Some(e)),
                Err(e) => return Err(e),
            }
        }
        if lists.is_empty() {
            return Err(first_error.unwrap_or(RagError::Config("no retriever succeeded".into())));
        }

        Ok(fuse(self.fusion, &lists)
            .into_iter()
            .filter(|(_, score)| query.min_score.is_none_or(|min| *score >= min))
            .take(query.top_k)
            .enumerate()
            .map(|(i, (mut hit, score))| {
                hit.score = score;
                hit.retriever = self.name().to_owned();
                hit.rank = i + 1;
                hit
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::tests_support::hit_with_score;

    fn list(ids: &[(&str, f32)]) -> Vec<Hit> {
        ids.iter().map(|(id, s)| hit_with_score(id, *s)).collect()
    }

    fn order(fused: &[(Hit, f32)]) -> Vec<&str> {
        fused.iter().map(|(h, _)| h.chunk.id.as_str()).collect()
    }

    #[test]
    fn rrf_rewards_agreement_between_lists() {
        // "b" is second in both lists; "a" and "c" each lead one list
        let lists = vec![
            (list(&[("a", 9.0), ("b", 8.0), ("x", 1.0)]), 1.0),
            (list(&[("c", 0.9), ("b", 0.8), ("y", 0.1)]), 1.0),
        ];
        let fused = fuse(Fusion::Rrf { k: 60.0 }, &lists);
        assert_eq!(order(&fused)[0], "b");
        let expected = 2.0 / 62.0;
        assert!((fused[0].1 - expected).abs() < 1e-6);
    }

    #[test]
    fn rrf_weights_shift_the_winner() {
        let lists = vec![(list(&[("a", 1.0)]), 1.0), (list(&[("b", 1.0)]), 3.0)];
        assert_eq!(order(&fuse(Fusion::default(), &lists)), ["b", "a"]);
    }

    #[test]
    fn weighted_score_normalises_each_list() {
        // raw scales differ by 100x but normalised contributions are comparable
        let lists = vec![
            (list(&[("a", 100.0), ("b", 0.0)]), 1.0),
            (list(&[("b", 1.0), ("a", 0.0)]), 1.0),
        ];
        let fused = fuse(Fusion::WeightedScore, &lists);
        assert!((fused[0].1 - 1.0).abs() < 1e-6 && (fused[1].1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn weighted_score_handles_constant_and_single_entry_lists() {
        let lists = vec![(list(&[("a", 5.0)]), 2.0)];
        let fused = fuse(Fusion::WeightedScore, &lists);
        assert_eq!(fused[0].1, 2.0);
    }

    struct Stub(std::result::Result<Vec<Hit>, ()>);

    #[async_trait]
    impl Retriever for Stub {
        fn name(&self) -> &str {
            "stub"
        }
        async fn retrieve(&self, _: &Query) -> Result<Vec<Hit>> {
            self.0.clone().map_err(|_| RagError::Store("down".into()))
        }
    }

    #[tokio::test]
    async fn fails_fast_unless_partial_results_are_allowed() {
        let ok: Arc<dyn Retriever> = Arc::new(Stub(Ok(list(&[("a", 1.0)]))));
        let bad: Arc<dyn Retriever> = Arc::new(Stub(Err(())));
        let q = Query::new("x").top_k(3);

        let strict = HybridRetriever::rrf(vec![ok.clone(), bad.clone()]);
        assert!(strict.retrieve(&q).await.is_err());

        let lenient = HybridRetriever::rrf(vec![ok, bad.clone()]).allow_partial(true);
        assert_eq!(lenient.retrieve(&q).await.unwrap().len(), 1);

        let all_bad = HybridRetriever::rrf(vec![bad]).allow_partial(true);
        assert!(all_bad.retrieve(&q).await.is_err());
    }

    #[tokio::test]
    async fn output_is_truncated_ranked_and_labelled() {
        let a: Arc<dyn Retriever> = Arc::new(Stub(Ok(list(&[("a", 3.0), ("b", 2.0), ("c", 1.0)]))));
        let hits = HybridRetriever::rrf(vec![a])
            .retrieve(&Query::new("x").top_k(2))
            .await
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits.iter().map(|h| h.rank).collect::<Vec<_>>(), [1, 2]);
        assert!(hits.iter().all(|h| h.retriever == "hybrid"));
        assert!(hits[0].score > hits[1].score);
    }

    #[tokio::test]
    async fn empty_hybrid_is_a_config_error() {
        let h = HybridRetriever::new(Fusion::default());
        assert!(matches!(
            h.retrieve(&Query::new("x")).await,
            Err(RagError::Config(_))
        ));
    }
}
