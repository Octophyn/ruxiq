//! Retrieval evaluation: run a gold set of queries against any [`Retriever`]
//! and score the result, so changes to chunking, retrieval or reranking can
//! be compared with numbers instead of impressions.

use serde::{Deserialize, Serialize};

use crate::error::{RagError, Result};
use crate::model::Hit;
use crate::retrieve::{Query, Retriever};

/// Something a good answer set must contain. A hit is relevant when it
/// satisfies at least one judgment; recall counts judgments covered.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Judgment {
    /// Chunk comes from this source uri.
    Source(String),
    /// Chunk text contains this string (case-insensitive).
    TextContains(String),
    /// Exactly this chunk.
    Chunk(String),
}

impl Judgment {
    fn matches(&self, hit: &Hit) -> bool {
        match self {
            Judgment::Source(uri) => hit.chunk.source.uri == *uri,
            Judgment::TextContains(s) => hit.chunk.text.to_lowercase().contains(&s.to_lowercase()),
            Judgment::Chunk(id) => hit.chunk.id == *id,
        }
    }
}

/// A test query and what counts as a relevant result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoldQuery {
    /// The query.
    pub query: String,
    /// Results that count as relevant.
    pub relevant: Vec<Judgment>,
}

impl GoldQuery {
    /// A gold query.
    pub fn new(query: impl Into<String>, relevant: Vec<Judgment>) -> Self {
        Self {
            query: query.into(),
            relevant,
        }
    }
}

/// Retrieval quality of one query, or the mean over several; each 0 to 1.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Metrics {
    /// Fraction of judgments covered by the top-k hits.
    pub recall: f64,
    /// Relevant hits / hits returned (up to k).
    pub precision: f64,
    /// 1 / rank of the first relevant hit, 0 if none.
    pub mrr: f64,
    /// Normalised discounted cumulative gain with binary relevance.
    pub ndcg: f64,
    /// 1 if any relevant hit was returned.
    pub hit_rate: f64,
}

/// One query's results.
#[derive(Debug, Clone)]
pub struct QueryResult {
    /// The query.
    pub query: String,
    /// How well it was answered.
    pub metrics: Metrics,
}

/// The result of evaluating a retriever on a gold set.
#[derive(Debug, Clone)]
pub struct EvalReport {
    /// How many hits were considered per query.
    pub k: usize,
    /// Each query's results.
    pub queries: Vec<QueryResult>,
    /// Arithmetic mean over queries.
    pub mean: Metrics,
}

/// Scores one ranked list against its judgments.
pub fn score(hits: &[Hit], relevant: &[Judgment], k: usize) -> Metrics {
    let hits = &hits[..hits.len().min(k)];
    if relevant.is_empty() {
        return Metrics::default();
    }
    let flags: Vec<bool> = hits
        .iter()
        .map(|h| relevant.iter().any(|j| j.matches(h)))
        .collect();
    let covered = relevant
        .iter()
        .filter(|j| hits.iter().any(|h| j.matches(h)))
        .count();
    let relevant_hits = flags.iter().filter(|f| **f).count();

    let dcg: f64 = flags
        .iter()
        .enumerate()
        .filter(|(_, f)| **f)
        .map(|(i, _)| 1.0 / ((i + 2) as f64).log2())
        .sum();
    let ideal: f64 = (0..relevant.len().min(k))
        .map(|i| 1.0 / ((i + 2) as f64).log2())
        .sum();

    Metrics {
        recall: covered as f64 / relevant.len() as f64,
        precision: if hits.is_empty() {
            0.0
        } else {
            relevant_hits as f64 / hits.len() as f64
        },
        mrr: flags
            .iter()
            .position(|f| *f)
            .map_or(0.0, |i| 1.0 / (i + 1) as f64),
        ndcg: if ideal == 0.0 { 0.0 } else { dcg / ideal },
        hit_rate: f64::from(relevant_hits > 0),
    }
}

/// A named collection of questions with their expected passages, kept in a JSON
/// file next to the code so retrieval changes can be measured against the same
/// questions over time.
///
/// ```json
/// { "name": "support-kb", "queries": [
///   { "query": "how do I reset my password",
///     "relevant": [ { "source": "kb/passwords.md" }, { "text_contains": "reset link" } ] } ] }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoldSet {
    /// A name for reports.
    #[serde(default)]
    pub name: Option<String>,
    /// The queries.
    pub queries: Vec<GoldQuery>,
}

impl GoldSet {
    /// A set of `queries`.
    pub fn new(queries: Vec<GoldQuery>) -> Self {
        Self {
            name: None,
            queries,
        }
    }

    /// Parses a set; every query needs text and at least one judgment.
    pub fn from_json(json: &str) -> Result<Self> {
        let set: GoldSet = serde_json::from_str(json)
            .map_err(|e| RagError::Parse(format!("invalid gold set: {e}")))?;
        if let Some(bad) = set
            .queries
            .iter()
            .find(|q| q.query.trim().is_empty() || q.relevant.is_empty())
        {
            return Err(RagError::InvalidInput(format!(
                "gold query `{}` needs a non-empty question and at least one relevant judgment",
                bad.query
            )));
        }
        Ok(set)
    }

    /// The set as pretty JSON.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self).map_err(|e| RagError::Parse(e.to_string()))
    }

    /// Reads a set from a JSON file.
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| RagError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json(&text)
    }

    /// Writes the set to a JSON file.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let path = path.as_ref();
        std::fs::write(path, self.to_json()?).map_err(|source| RagError::Io {
            path: path.display().to_string(),
            source,
        })
    }
}

/// Runs every gold query through `retriever` at depth `k`.
pub async fn evaluate(
    retriever: &dyn Retriever,
    gold: &[GoldQuery],
    k: usize,
) -> Result<EvalReport> {
    let mut queries = Vec::with_capacity(gold.len());
    for g in gold {
        let hits = retriever.retrieve(&Query::new(&g.query).top_k(k)).await?;
        queries.push(QueryResult {
            query: g.query.clone(),
            metrics: score(&hits, &g.relevant, k),
        });
    }
    let n = queries.len().max(1) as f64;
    let sum = |f: fn(&Metrics) -> f64| queries.iter().map(|q| f(&q.metrics)).sum::<f64>() / n;
    let mean = Metrics {
        recall: sum(|m| m.recall),
        precision: sum(|m| m.precision),
        mrr: sum(|m| m.mrr),
        ndcg: sum(|m| m.ndcg),
        hit_rate: sum(|m| m.hit_rate),
    };
    Ok(EvalReport { k, queries, mean })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::model::{Chunk, Metadata, Source, SourceKind, Span};

    pub(crate) fn hit(id: &str, uri: &str, text: &str) -> Hit {
        Hit {
            chunk: Chunk {
                id: id.into(),
                doc_id: uri.into(),
                source: Source::new(SourceKind::Memory, uri),
                text: text.into(),
                ordinal: 0,
                span: Span { start: 0, end: 0 },
                parent_id: None,
                metadata: Metadata::new(),
                content_hash: id.into(),
            },
            score: 1.0,
            retriever: "t".into(),
            rank: 1,
        }
    }

    fn src(u: &str) -> Judgment {
        Judgment::Source(u.into())
    }

    #[test]
    fn perfect_ranking() {
        let hits = vec![hit("1", "a", ""), hit("2", "b", "")];
        let m = score(&hits, &[src("a"), src("b")], 2);
        assert_eq!(m.recall, 1.0);
        assert_eq!(m.precision, 1.0);
        assert_eq!(m.mrr, 1.0);
        assert!((m.ndcg - 1.0).abs() < 1e-9);
    }

    #[test]
    fn relevant_hit_at_rank_three() {
        let hits = vec![hit("1", "x", ""), hit("2", "y", ""), hit("3", "a", "")];
        let m = score(&hits, &[src("a")], 3);
        assert!((m.mrr - 1.0 / 3.0).abs() < 1e-9);
        assert!((m.precision - 1.0 / 3.0).abs() < 1e-9);
        assert_eq!(m.recall, 1.0);
        // dcg = 1/log2(4) = 0.5, ideal = 1/log2(2) = 1
        assert!((m.ndcg - 0.5).abs() < 1e-9);
    }

    #[test]
    fn cutoff_excludes_deeper_hits() {
        let hits = vec![hit("1", "x", ""), hit("2", "a", "")];
        let m = score(&hits, &[src("a")], 1);
        assert_eq!((m.recall, m.mrr, m.hit_rate), (0.0, 0.0, 0.0));
    }

    #[test]
    fn recall_counts_judgments_not_hits() {
        // two chunks of the same doc cover one judgment; the second judgment is missed
        let hits = vec![hit("1", "a", ""), hit("2", "a", "")];
        let m = score(&hits, &[src("a"), src("b")], 5);
        assert_eq!(m.recall, 0.5);
        assert_eq!(m.precision, 1.0);
    }

    #[test]
    fn text_and_chunk_judgments() {
        let hits = vec![hit("c1", "a", "The Quick Fox")];
        assert_eq!(
            score(&hits, &[Judgment::TextContains("quick fox".into())], 1).recall,
            1.0
        );
        assert_eq!(score(&hits, &[Judgment::Chunk("c1".into())], 1).recall, 1.0);
        assert_eq!(score(&hits, &[Judgment::Chunk("zz".into())], 1).recall, 0.0);
    }

    #[test]
    fn no_hits_or_no_judgments_score_zero() {
        assert_eq!(score(&[], &[src("a")], 3), Metrics::default());
        assert_eq!(score(&[hit("1", "a", "")], &[], 3), Metrics::default());
    }
}

/// Hit constructors for unit tests in other modules.
#[cfg(test)]
pub(crate) mod tests_support {
    use super::*;

    pub(crate) fn hit_with_score(id: &str, score: f32) -> Hit {
        let mut h = tests::hit(id, id, id);
        h.score = score;
        h
    }
}
