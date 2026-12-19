//! Metrics and tracing for retrieval, embedding, ingestion and answering.
//!
//! Metrics are plain atomic counters you can read at any time or export as
//! Prometheus text, with no tracing subscriber required. Spans and events go
//! through the `tracing` crate, so any subscriber (console, OpenTelemetry, ...)
//! can pick them up. Query text is never logged: only its length.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use ruxiq_models::embedding::EmbeddingModel;
use ruxiq_models::error::ModelError;
use serde::Serialize;
use tracing::Instrument;

use crate::answer::Answer;
use crate::error::Result;
use crate::ingest::IngestReport;
use crate::model::Hit;
use crate::retrieve::{Query, Retriever};

/// Upper bounds of the latency buckets, in milliseconds (plus an implicit +Inf).
const BOUNDS_MS: [u64; 13] = [1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10_000];

/// A fixed-bucket latency histogram.
#[derive(Debug)]
pub struct Histogram {
    buckets: Vec<AtomicU64>,
    count: AtomicU64,
    sum_ms: AtomicU64,
    max_ms: AtomicU64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            buckets: (0..=BOUNDS_MS.len()).map(|_| AtomicU64::new(0)).collect(),
            count: AtomicU64::new(0),
            sum_ms: AtomicU64::new(0),
            max_ms: AtomicU64::new(0),
        }
    }
}

/// A point-in-time copy of a [`Histogram`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HistogramSnapshot {
    /// Observations.
    pub count: u64,
    /// Their total, in milliseconds.
    pub sum_ms: u64,
    /// The longest, in milliseconds.
    pub max_ms: u64,
    /// Observations at or below each of the fixed latency bounds (milliseconds), cumulative, plus the total last.
    pub cumulative: Vec<u64>,
}

impl Histogram {
    /// Records one duration.
    pub fn observe(&self, elapsed: Duration) {
        let ms = elapsed.as_millis().min(u128::from(u64::MAX)) as u64;
        let slot = BOUNDS_MS
            .iter()
            .position(|b| ms <= *b)
            .unwrap_or(BOUNDS_MS.len());
        self.buckets[slot].fetch_add(1, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_ms.fetch_add(ms, Ordering::Relaxed);
        self.max_ms.fetch_max(ms, Ordering::Relaxed);
    }

    /// A copy of the current counts.
    pub fn snapshot(&self) -> HistogramSnapshot {
        let mut running = 0;
        let cumulative = self
            .buckets
            .iter()
            .map(|b| {
                running += b.load(Ordering::Relaxed);
                running
            })
            .collect();
        HistogramSnapshot {
            count: self.count.load(Ordering::Relaxed),
            sum_ms: self.sum_ms.load(Ordering::Relaxed),
            max_ms: self.max_ms.load(Ordering::Relaxed),
            cumulative,
        }
    }
}

impl HistogramSnapshot {
    /// The mean, in milliseconds; `None` when empty.
    pub fn mean_ms(&self) -> Option<f64> {
        (self.count > 0).then(|| self.sum_ms as f64 / self.count as f64)
    }

    /// The upper bound (ms) of the bucket holding the `q`-quantile: a coarse upper
    /// estimate. `None` when empty or when it falls beyond the largest bucket.
    pub fn quantile_ms(&self, q: f64) -> Option<u64> {
        if self.count == 0 {
            return None;
        }
        let target = (q.clamp(0.0, 1.0) * self.count as f64).ceil().max(1.0) as u64;
        self.cumulative
            .iter()
            .position(|c| *c >= target)
            .and_then(|i| BOUNDS_MS.get(i).copied())
    }
}

/// Process-wide counters for a knowledge base. Share one `Arc<RagMetrics>`
/// between every wrapper that should report into it.
#[derive(Debug, Default)]
pub struct RagMetrics {
    retrievals: AtomicU64,
    retrieval_errors: AtomicU64,
    empty_retrievals: AtomicU64,
    hits_returned: AtomicU64,
    retrieval_latency: Histogram,
    embed_calls: AtomicU64,
    embed_texts: AtomicU64,
    embed_errors: AtomicU64,
    embed_latency: Histogram,
    ingest_documents: AtomicU64,
    ingest_chunks_added: AtomicU64,
    ingest_chunks_unchanged: AtomicU64,
    ingest_chunks_removed: AtomicU64,
    ingest_failures: AtomicU64,
    ingest_duplicates: AtomicU64,
    ingest_redactions: AtomicU64,
    ingest_checkpoint_skips: AtomicU64,
    answers: AtomicU64,
    ungrounded_answers: AtomicU64,
    invalid_citations: AtomicU64,
}

/// A copy of every counter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MetricsSnapshot {
    /// Searches made.
    pub retrievals: u64,
    /// Searches that failed.
    pub retrieval_errors: u64,
    /// Searches that found nothing.
    pub empty_retrievals: u64,
    /// Hits returned, over all searches.
    pub hits_returned: u64,
    /// How long searches took.
    pub retrieval_latency: HistogramSnapshot,
    /// Embedding requests.
    pub embed_calls: u64,
    /// Texts embedded.
    pub embed_texts: u64,
    /// Embedding requests that failed.
    pub embed_errors: u64,
    /// How long embedding took.
    pub embed_latency: HistogramSnapshot,
    /// Documents ingested.
    pub ingest_documents: u64,
    /// Chunks added.
    pub ingest_chunks_added: u64,
    /// Chunks left as they were.
    pub ingest_chunks_unchanged: u64,
    /// Chunks removed.
    pub ingest_chunks_removed: u64,
    /// Documents that failed.
    pub ingest_failures: u64,
    /// Documents skipped as duplicates.
    pub ingest_duplicates: u64,
    /// Redactions made while ingesting.
    pub ingest_redactions: u64,
    /// Documents skipped by a checkpoint.
    pub ingest_checkpoint_skips: u64,
    /// Answers recorded.
    pub answers: u64,
    /// Answers without support in the context.
    pub ungrounded_answers: u64,
    /// Citations that point to nothing.
    pub invalid_citations: u64,
}

fn add(counter: &AtomicU64, n: usize) {
    counter.fetch_add(n as u64, Ordering::Relaxed);
}

impl RagMetrics {
    /// Counters at zero.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Adds the outcome of an ingestion run.
    pub fn record_ingest(&self, report: &IngestReport) {
        add(&self.ingest_documents, report.documents);
        add(&self.ingest_chunks_added, report.chunks_added);
        add(&self.ingest_chunks_unchanged, report.chunks_unchanged);
        add(&self.ingest_chunks_removed, report.chunks_removed);
        add(&self.ingest_failures, report.failures.len());
        add(&self.ingest_duplicates, report.duplicates.len());
        add(&self.ingest_redactions, report.redactions);
        add(
            &self.ingest_checkpoint_skips,
            report.documents_skipped_checkpoint,
        );
    }

    /// Adds an answer's outcome.
    pub fn record_answer(&self, answer: &Answer) {
        add(&self.answers, 1);
        if !answer.grounded {
            add(&self.ungrounded_answers, 1);
        }
        add(&self.invalid_citations, answer.invalid_citations.len());
    }

    /// A copy of every counter.
    pub fn snapshot(&self) -> MetricsSnapshot {
        let get = |c: &AtomicU64| c.load(Ordering::Relaxed);
        MetricsSnapshot {
            retrievals: get(&self.retrievals),
            retrieval_errors: get(&self.retrieval_errors),
            empty_retrievals: get(&self.empty_retrievals),
            hits_returned: get(&self.hits_returned),
            retrieval_latency: self.retrieval_latency.snapshot(),
            embed_calls: get(&self.embed_calls),
            embed_texts: get(&self.embed_texts),
            embed_errors: get(&self.embed_errors),
            embed_latency: self.embed_latency.snapshot(),
            ingest_documents: get(&self.ingest_documents),
            ingest_chunks_added: get(&self.ingest_chunks_added),
            ingest_chunks_unchanged: get(&self.ingest_chunks_unchanged),
            ingest_chunks_removed: get(&self.ingest_chunks_removed),
            ingest_failures: get(&self.ingest_failures),
            ingest_duplicates: get(&self.ingest_duplicates),
            ingest_redactions: get(&self.ingest_redactions),
            ingest_checkpoint_skips: get(&self.ingest_checkpoint_skips),
            answers: get(&self.answers),
            ungrounded_answers: get(&self.ungrounded_answers),
            invalid_citations: get(&self.invalid_citations),
        }
    }
}

impl MetricsSnapshot {
    /// Prometheus text exposition format; `prefix` namespaces every metric (e.g. `ruxiq_rag`).
    pub fn to_prometheus(&self, prefix: &str) -> String {
        let mut out = String::new();
        let counters: [(&str, &str, u64); 18] = [
            ("retrievals_total", "Retrieval requests", self.retrievals),
            (
                "retrieval_errors_total",
                "Retrieval requests that failed",
                self.retrieval_errors,
            ),
            (
                "empty_retrievals_total",
                "Retrievals that returned nothing",
                self.empty_retrievals,
            ),
            (
                "hits_returned_total",
                "Passages returned by retrieval",
                self.hits_returned,
            ),
            ("embed_calls_total", "Embedding requests", self.embed_calls),
            ("embed_texts_total", "Texts embedded", self.embed_texts),
            (
                "embed_errors_total",
                "Embedding requests that failed",
                self.embed_errors,
            ),
            (
                "ingest_documents_total",
                "Documents ingested",
                self.ingest_documents,
            ),
            (
                "ingest_chunks_added_total",
                "Chunks embedded and stored",
                self.ingest_chunks_added,
            ),
            (
                "ingest_chunks_unchanged_total",
                "Chunks already up to date",
                self.ingest_chunks_unchanged,
            ),
            (
                "ingest_chunks_removed_total",
                "Stale chunks removed",
                self.ingest_chunks_removed,
            ),
            (
                "ingest_failures_total",
                "Documents that failed to ingest",
                self.ingest_failures,
            ),
            (
                "ingest_duplicates_total",
                "Duplicate documents skipped",
                self.ingest_duplicates,
            ),
            (
                "ingest_redactions_total",
                "Sensitive spans redacted",
                self.ingest_redactions,
            ),
            (
                "ingest_checkpoint_skips_total",
                "Documents skipped by the checkpoint",
                self.ingest_checkpoint_skips,
            ),
            ("answers_total", "Answers produced", self.answers),
            (
                "ungrounded_answers_total",
                "Answers given without retrieved context",
                self.ungrounded_answers,
            ),
            (
                "invalid_citations_total",
                "Citations that matched no passage",
                self.invalid_citations,
            ),
        ];
        for (name, help, value) in counters {
            out.push_str(&format!("# HELP {prefix}_{name} {help}\n# TYPE {prefix}_{name} counter\n{prefix}_{name} {value}\n"));
        }
        for (name, help, h) in [
            (
                "retrieval_latency_seconds",
                "Retrieval latency",
                &self.retrieval_latency,
            ),
            (
                "embed_latency_seconds",
                "Embedding latency",
                &self.embed_latency,
            ),
        ] {
            out.push_str(&format!(
                "# HELP {prefix}_{name} {help}\n# TYPE {prefix}_{name} histogram\n"
            ));
            for (i, cumulative) in h.cumulative.iter().enumerate() {
                let le = BOUNDS_MS
                    .get(i)
                    .map_or_else(|| "+Inf".to_owned(), |b| format!("{}", *b as f64 / 1000.0));
                out.push_str(&format!(
                    "{prefix}_{name}_bucket{{le=\"{le}\"}} {cumulative}\n"
                ));
            }
            out.push_str(&format!(
                "{prefix}_{name}_sum {}\n{prefix}_{name}_count {}\n",
                h.sum_ms as f64 / 1000.0,
                h.count
            ));
        }
        out
    }
}

/// Records every retrieval's latency, result count and failures, and emits a
/// `rag.retrieve` span with `rag_started` / `rag_completed` events.
pub struct ObservedRetriever {
    inner: Arc<dyn Retriever>,
    metrics: Arc<RagMetrics>,
}

impl ObservedRetriever {
    /// Counts the searches of `inner` in `metrics`.
    pub fn new(inner: Arc<dyn Retriever>, metrics: Arc<RagMetrics>) -> Self {
        Self { inner, metrics }
    }
}

#[async_trait]
impl Retriever for ObservedRetriever {
    fn name(&self) -> &str {
        self.inner.name()
    }

    async fn retrieve(&self, query: &Query) -> Result<Vec<Hit>> {
        let span = tracing::info_span!(
            "rag.retrieve",
            retriever = self.inner.name(),
            top_k = query.top_k,
            query_chars = query.text.chars().count(),
            filtered = query.filter.is_some(),
            has_access = query.access.is_some(),
        );
        async {
            tracing::debug!(event = "rag_started");
            let started = Instant::now();
            let result = self.inner.retrieve(query).await;
            let elapsed = started.elapsed();
            let m = &self.metrics;
            add(&m.retrievals, 1);
            m.retrieval_latency.observe(elapsed);
            match &result {
                Ok(hits) => {
                    add(&m.hits_returned, hits.len());
                    if hits.is_empty() {
                        add(&m.empty_retrievals, 1);
                    }
                    tracing::info!(event = "rag_completed", hits = hits.len(), latency_ms = elapsed.as_millis() as u64);
                }
                Err(e) => {
                    add(&m.retrieval_errors, 1);
                    tracing::warn!(event = "rag_failed", error = %e, latency_ms = elapsed.as_millis() as u64);
                }
            }
            result
        }
        .instrument(span)
        .await
    }
}

/// Counts embedding requests, texts, failures and latency.
pub struct ObservedEmbedder {
    inner: Arc<dyn EmbeddingModel>,
    metrics: Arc<RagMetrics>,
}

impl ObservedEmbedder {
    /// Counts the requests of `inner` in `metrics`.
    pub fn new(inner: Arc<dyn EmbeddingModel>, metrics: Arc<RagMetrics>) -> Self {
        Self { inner, metrics }
    }
}

#[async_trait]
impl EmbeddingModel for ObservedEmbedder {
    fn model(&self) -> &str {
        self.inner.model()
    }

    async fn batch_embed(
        &self,
        texts: &[String],
    ) -> std::result::Result<Vec<Vec<f32>>, ModelError> {
        let started = Instant::now();
        let result = self.inner.batch_embed(texts).await;
        let m = &self.metrics;
        add(&m.embed_calls, 1);
        add(&m.embed_texts, texts.len());
        m.embed_latency.observe(started.elapsed());
        if result.is_err() {
            add(&m.embed_errors, 1);
        }
        result
    }

    async fn embed_query(&self, text: &str) -> std::result::Result<Vec<f32>, ModelError> {
        let started = Instant::now();
        let result = self.inner.embed_query(text).await;
        let m = &self.metrics;
        add(&m.embed_calls, 1);
        add(&m.embed_texts, 1);
        m.embed_latency.observe(started.elapsed());
        if result.is_err() {
            add(&m.embed_errors, 1);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_buckets_are_cumulative_and_quantiles_are_upper_bounds() {
        let h = Histogram::default();
        for ms in [0, 3, 3, 40, 40, 40, 700, 20_000] {
            h.observe(Duration::from_millis(ms));
        }
        let s = h.snapshot();
        assert_eq!((s.count, s.sum_ms, s.max_ms), (8, 20_826, 20_000));
        assert_eq!(s.cumulative[0], 1, "<= 1ms");
        assert_eq!(s.cumulative[3], 3, "<= 10ms");
        assert_eq!(s.cumulative[5], 6, "<= 50ms");
        assert_eq!(
            *s.cumulative.last().unwrap(),
            8,
            "the +Inf bucket holds everything"
        );
        assert!(s.cumulative.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(s.quantile_ms(0.5), Some(50));
        assert_eq!(s.quantile_ms(0.0), Some(1));
        assert_eq!(s.quantile_ms(1.0), None, "beyond the largest bucket");
        assert!((s.mean_ms().unwrap() - 2603.25).abs() < 1e-9);
        assert_eq!(Histogram::default().snapshot().quantile_ms(0.5), None);
    }
}
