//! Comparing two retrieval configurations on the same questions.

use crate::error::{RagError, Result};
use crate::eval::{EvalReport, Metrics};

/// How configuration B did against configuration A on one metric.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricComparison {
    /// The metric's name (`recall`, `mrr`, …).
    pub name: &'static str,
    /// A's mean.
    pub mean_a: f64,
    /// B's mean.
    pub mean_b: f64,
    /// `mean_b - mean_a`; positive means B is better.
    pub delta: f64,
    /// Queries where B scored higher / lower / the same.
    pub wins: usize,
    /// Queries where B scored lower.
    pub losses: usize,
    /// Queries where both scored the same.
    pub ties: usize,
    /// Two-sided paired sign-flip permutation test: the probability of a mean
    /// difference at least this large if A and B were interchangeable.
    pub p_value: f64,
}

impl MetricComparison {
    /// Whether B differs from A at the given significance level (e.g. 0.05).
    pub fn significant(&self, alpha: f64) -> bool {
        self.p_value < alpha
    }
}

/// Two retrieval configurations compared on the same gold set.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    /// Hits considered per query.
    pub k: usize,
    /// Number of queries.
    pub queries: usize,
    /// Each metric compared.
    pub metrics: Vec<MetricComparison>,
}

impl Comparison {
    /// The comparison of metric `name`.
    pub fn metric(&self, name: &str) -> Option<&MetricComparison> {
        self.metrics.iter().find(|m| m.name == name)
    }
}

/// Exact test up to this many non-zero differences, sampled beyond it.
const EXACT_LIMIT: usize = 16;
const SAMPLES: u32 = 20_000;

fn permutation_p_value(diffs: &[f64]) -> f64 {
    let nonzero: Vec<f64> = diffs.iter().copied().filter(|d| d.abs() > 1e-12).collect();
    if nonzero.is_empty() {
        return 1.0;
    }
    let observed: f64 = nonzero.iter().sum::<f64>().abs();
    let at_least = |sum: f64| sum.abs() >= observed - 1e-9;
    let n = nonzero.len();
    if n <= EXACT_LIMIT {
        let total = 1u32 << n;
        let extreme = (0..total)
            .filter(|mask| {
                let sum: f64 = nonzero
                    .iter()
                    .enumerate()
                    .map(|(i, d)| if mask >> i & 1 == 1 { *d } else { -*d })
                    .sum();
                at_least(sum)
            })
            .count();
        extreme as f64 / f64::from(total)
    } else {
        // deterministic xorshift so the same inputs always give the same answer
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let extreme = (0..SAMPLES)
            .filter(|_| {
                let sum: f64 = nonzero
                    .iter()
                    .map(|d| if next() & 1 == 1 { *d } else { -*d })
                    .sum();
                at_least(sum)
            })
            .count();
        // add-one smoothing: a sampled p-value is never reported as exactly zero
        (extreme as f64 + 1.0) / (f64::from(SAMPLES) + 1.0)
    }
}

fn compare_metric(
    name: &'static str,
    a: &EvalReport,
    b: &EvalReport,
    pick: fn(&Metrics) -> f64,
) -> MetricComparison {
    let diffs: Vec<f64> = a
        .queries
        .iter()
        .zip(&b.queries)
        .map(|(x, y)| pick(&y.metrics) - pick(&x.metrics))
        .collect();
    let n = diffs.len().max(1) as f64;
    let (mean_a, mean_b) = (
        a.queries.iter().map(|q| pick(&q.metrics)).sum::<f64>() / n,
        b.queries.iter().map(|q| pick(&q.metrics)).sum::<f64>() / n,
    );
    MetricComparison {
        name,
        mean_a,
        mean_b,
        delta: mean_b - mean_a,
        wins: diffs.iter().filter(|d| **d > 1e-12).count(),
        losses: diffs.iter().filter(|d| **d < -1e-12).count(),
        ties: diffs.iter().filter(|d| d.abs() <= 1e-12).count(),
        p_value: permutation_p_value(&diffs),
    }
}

/// Compares two evaluation runs of the same gold set, metric by metric.
///
/// Both reports must cover the same questions in the same order (run
/// [`evaluate`](crate::eval::evaluate) on the same [`GoldSet`](crate::eval::GoldSet)).
/// With few questions the test has little power: a "not significant" result on
/// ten questions means "unproven", not "no difference".
pub fn compare(a: &EvalReport, b: &EvalReport) -> Result<Comparison> {
    if a.queries.len() != b.queries.len()
        || a.queries
            .iter()
            .zip(&b.queries)
            .any(|(x, y)| x.query != y.query)
    {
        return Err(RagError::InvalidInput(
            "the two reports must cover the same queries in the same order".into(),
        ));
    }
    if a.k != b.k {
        return Err(RagError::InvalidInput(format!(
            "reports were evaluated at different depths (k={} vs k={})",
            a.k, b.k
        )));
    }
    Ok(Comparison {
        k: a.k,
        queries: a.queries.len(),
        metrics: vec![
            compare_metric("recall", a, b, |m| m.recall),
            compare_metric("precision", a, b, |m| m.precision),
            compare_metric("mrr", a, b, |m| m.mrr),
            compare_metric("ndcg", a, b, |m| m.ndcg),
            compare_metric("hit_rate", a, b, |m| m.hit_rate),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::QueryResult;

    fn report(k: usize, mrrs: &[f64]) -> EvalReport {
        let queries: Vec<QueryResult> = mrrs
            .iter()
            .enumerate()
            .map(|(i, m)| QueryResult {
                query: format!("q{i}"),
                metrics: Metrics {
                    mrr: *m,
                    recall: *m,
                    ..Default::default()
                },
            })
            .collect();
        EvalReport {
            k,
            queries,
            mean: Metrics::default(),
        }
    }

    #[test]
    fn identical_runs_are_not_different() {
        let r = report(5, &[1.0, 0.5, 0.0]);
        let c = compare(&r, &r).unwrap();
        let m = c.metric("mrr").unwrap();
        assert_eq!(
            (m.delta, m.wins, m.losses, m.ties, m.p_value),
            (0.0, 0, 0, 3, 1.0)
        );
        assert!(!m.significant(0.05));
    }

    #[test]
    fn exact_p_values_match_hand_calculation() {
        // ten of ten queries improve: only the all-plus and all-minus sign patterns are as extreme
        let a = report(5, &[0.0; 10]);
        let b = report(5, &[1.0; 10]);
        let m = compare(&a, &b).unwrap();
        let mrr = m.metric("mrr").unwrap();
        assert!((mrr.p_value - 2.0 / 1024.0).abs() < 1e-12);
        assert_eq!((mrr.wins, mrr.losses, mrr.delta), (10, 0, 1.0));
        assert!(mrr.significant(0.01));

        // four of four: 2/16
        let four = compare(&report(5, &[0.0; 4]), &report(5, &[1.0; 4])).unwrap();
        assert!((four.metric("mrr").unwrap().p_value - 0.125).abs() < 1e-12);
        assert!(
            !four.metric("mrr").unwrap().significant(0.05),
            "four queries can never reach p < 0.125"
        );

        // two wins and a loss of equal size: every sign pattern is at least as extreme
        let mixed = compare(&report(5, &[0.0, 0.0, 1.0]), &report(5, &[1.0, 1.0, 0.0])).unwrap();
        assert_eq!(mixed.metric("mrr").unwrap().p_value, 1.0);
    }

    #[test]
    fn a_regression_is_reported_with_a_negative_delta() {
        let c = compare(
            &report(5, &[1.0, 1.0, 1.0, 1.0, 1.0]),
            &report(5, &[0.5, 0.0, 1.0, 0.5, 0.0]),
        )
        .unwrap();
        let m = c.metric("mrr").unwrap();
        assert!(m.delta < 0.0);
        assert_eq!((m.wins, m.losses, m.ties), (0, 4, 1));
        assert!((m.mean_a - 1.0).abs() < 1e-12 && (m.mean_b - 0.4).abs() < 1e-12);
    }

    #[test]
    fn large_comparisons_use_a_deterministic_sampled_test() {
        let a = report(5, &vec![0.0; 40]);
        let b = report(5, &vec![0.25; 40]);
        let p1 = compare(&a, &b).unwrap().metric("mrr").unwrap().p_value;
        let p2 = compare(&a, &b).unwrap().metric("mrr").unwrap().p_value;
        assert_eq!(p1, p2, "same inputs, same answer");
        assert!(p1 < 0.001 && p1 > 0.0, "{p1}");

        let noisy: Vec<f64> = (0..40)
            .map(|i| if i % 2 == 0 { 0.3 } else { 0.1 })
            .collect();
        let near = compare(
            &report(5, &noisy),
            &report(5, &noisy.iter().rev().copied().collect::<Vec<_>>()),
        )
        .unwrap();
        assert!(
            near.metric("mrr").unwrap().p_value > 0.3,
            "shuffling the same scores is no improvement"
        );
    }

    #[test]
    fn mismatched_reports_are_rejected() {
        assert!(compare(&report(5, &[1.0]), &report(5, &[1.0, 1.0])).is_err());
        assert!(compare(&report(5, &[1.0]), &report(3, &[1.0])).is_err());
        let mut other = report(5, &[1.0]);
        other.queries[0].query = "different".into();
        assert!(compare(&report(5, &[1.0]), &other).is_err());
    }
}
