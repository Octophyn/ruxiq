mod common;

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use common::FnLlm;
use ruxiq_models::embedding::EmbeddingModel;
use ruxiq_models::error::ModelError;
use ruxiq_rag::answer::RagAnswerer;
use ruxiq_rag::model::{Chunk, Document, Hit, Metadata, Source, SourceKind, Span};
use ruxiq_rag::{
    InMemoryVectorStore, Ingestor, ObservedEmbedder, ObservedRetriever, Query, RagError,
    RagMetrics, Result, Retriever,
};
use ruxiq_testkit::HashEmbedder;
use serde_json::json;
use tracing::field::{Field, Visit};
use tracing::span::Attributes;
use tracing::{Event, Id, Subscriber};
use tracing_subscriber::Layer;
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::registry::LookupSpan;

// ------------------------------------------------------------ capturing tracing

#[derive(Debug, Clone)]
struct Captured {
    /// Names of the spans the event happened inside, outermost first.
    spans: Vec<String>,
    fields: BTreeMap<String, String>,
}

#[derive(Default)]
struct Store {
    events: Vec<Captured>,
    /// (span name, fields) for every span created.
    spans: Vec<(String, BTreeMap<String, String>)>,
}

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Store>>);

struct Fields<'a>(&'a mut BTreeMap<String, String>);

impl Visit for Fields<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        self.0.insert(
            field.name().to_owned(),
            format!("{value:?}").trim_matches('"').to_owned(),
        );
    }
}

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Capture {
    fn on_new_span(&self, attrs: &Attributes<'_>, _: &Id, _: Context<'_, S>) {
        let mut fields = BTreeMap::new();
        attrs.record(&mut Fields(&mut fields));
        self.0
            .lock()
            .unwrap()
            .spans
            .push((attrs.metadata().name().to_owned(), fields));
    }

    fn on_event(&self, event: &Event<'_>, ctx: Context<'_, S>) {
        let mut fields = BTreeMap::new();
        event.record(&mut Fields(&mut fields));
        let spans = ctx
            .event_scope(event)
            .map(|scope| scope.from_root().map(|s| s.name().to_owned()).collect())
            .unwrap_or_default();
        self.0
            .lock()
            .unwrap()
            .events
            .push(Captured { spans, fields });
    }
}

/// Installs a capturing subscriber for the current thread (tests run on a single-threaded runtime).
fn capture() -> (Capture, tracing::subscriber::DefaultGuard) {
    let capture = Capture::default();
    let guard =
        tracing::subscriber::set_default(tracing_subscriber::registry().with(capture.clone()));
    (capture, guard)
}

impl Capture {
    fn events_named(&self, event: &str) -> Vec<Captured> {
        self.0
            .lock()
            .unwrap()
            .events
            .iter()
            .filter(|e| e.fields.get("event").is_some_and(|n| n == event))
            .cloned()
            .collect()
    }

    fn everything_logged(&self) -> String {
        let s = self.0.lock().unwrap();
        let events = s.events.iter().flat_map(|e| e.fields.values().cloned());
        let spans = s.spans.iter().flat_map(|(_, f)| f.values().cloned());
        events.chain(spans).collect::<Vec<_>>().join("\n")
    }
}

// --------------------------------------------------------------------- doubles

fn hit(id: &str) -> Hit {
    Hit {
        chunk: Chunk {
            id: id.into(),
            doc_id: id.into(),
            source: Source::new(SourceKind::Memory, id),
            text: format!("passage {id}"),
            ordinal: 0,
            span: Span { start: 0, end: 0 },
            parent_id: None,
            metadata: Metadata::new(),
            content_hash: id.into(),
        },
        score: 1.0,
        retriever: "stub".into(),
        rank: 1,
    }
}

/// Finds two passages for ordinary queries, nothing for "empty ...", and fails on "broken ...".
struct Stub;

#[async_trait]
impl Retriever for Stub {
    fn name(&self) -> &str {
        "stub"
    }
    async fn retrieve(&self, q: &Query) -> Result<Vec<Hit>> {
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        if q.text.starts_with("broken") {
            Err(RagError::Store("index offline".into()))
        } else if q.text.starts_with("empty") {
            Ok(vec![])
        } else {
            Ok(vec![hit("a"), hit("b")])
        }
    }
}

const SECRET_QUERY: &str = "what is the secret salary of the CEO";

// ---------------------------------------------------------------------- tests

#[tokio::test]
async fn retrievals_are_counted_timed_and_traced_without_leaking_the_query() {
    let (capture, _guard) = capture();
    let metrics = RagMetrics::new();
    let r = ObservedRetriever::new(Arc::new(Stub), metrics.clone());

    r.retrieve(&Query::new(SECRET_QUERY).top_k(5))
        .await
        .unwrap();
    r.retrieve(&Query::new("another normal question"))
        .await
        .unwrap();
    r.retrieve(&Query::new("empty result please"))
        .await
        .unwrap();
    assert!(r.retrieve(&Query::new("broken request")).await.is_err());

    let m = metrics.snapshot();
    assert_eq!(
        (
            m.retrievals,
            m.retrieval_errors,
            m.empty_retrievals,
            m.hits_returned
        ),
        (4, 1, 1, 4)
    );
    assert_eq!(m.retrieval_latency.count, 4);
    assert!(
        m.retrieval_latency.sum_ms >= 8,
        "four calls of at least 2ms each"
    );
    assert!(m.retrieval_latency.quantile_ms(0.5).is_some());

    let done = capture.events_named("rag_completed");
    assert_eq!(done.len(), 3);
    assert!(
        done.iter().all(|e| e.spans == ["rag.retrieve"]),
        "events carry their span"
    );
    assert_eq!(done[0].fields["hits"], "2");
    assert!(done[0].fields.contains_key("latency_ms"));
    let failed = capture.events_named("rag_failed");
    assert_eq!(failed.len(), 1);
    assert!(failed[0].fields["error"].contains("index offline"));
    assert_eq!(capture.events_named("rag_started").len(), 4);

    let spans = capture.0.lock().unwrap().spans.clone();
    let first = &spans.iter().find(|(n, _)| n == "rag.retrieve").unwrap().1;
    assert_eq!(first["retriever"], "stub");
    assert_eq!(first["top_k"], "5");
    assert_eq!(
        first["query_chars"],
        SECRET_QUERY.chars().count().to_string()
    );
    assert!(
        !capture.everything_logged().contains("secret salary"),
        "only the query's length is ever logged"
    );
}

struct Flaky;

#[async_trait]
impl EmbeddingModel for Flaky {
    fn model(&self) -> &str {
        "flaky"
    }
    async fn batch_embed(&self, t: &[String]) -> std::result::Result<Vec<Vec<f32>>, ModelError> {
        if t.iter().any(|x| x == "boom") {
            Err(ModelError::Network("down".into()))
        } else {
            Ok(t.iter().map(|_| vec![1.0]).collect())
        }
    }
}

#[tokio::test]
async fn embedding_calls_texts_and_failures_are_counted() {
    let metrics = RagMetrics::new();
    let e = ObservedEmbedder::new(Arc::new(Flaky), metrics.clone());
    assert_eq!(e.model(), "flaky");
    e.batch_embed(&["a".into(), "b".into(), "c".into()])
        .await
        .unwrap();
    e.embed("d").await.unwrap();
    assert!(e.embed("boom").await.is_err());
    let m = metrics.snapshot();
    assert_eq!(
        (
            m.embed_calls,
            m.embed_texts,
            m.embed_errors,
            m.embed_latency.count
        ),
        (3, 5, 1, 3)
    );
}

#[tokio::test]
async fn each_ingested_document_gets_a_span_and_its_outcome_is_recorded() {
    let (capture, _guard) = capture();
    let metrics = RagMetrics::new();
    let ingestor = Ingestor::with_defaults(
        Arc::new(HashEmbedder::default()),
        Arc::new(InMemoryVectorStore::new()),
    )
    .unwrap();
    let docs = vec![
        Document::new(
            Source::new(SourceKind::Memory, "notes/a"),
            "alpha content that is long enough to chunk",
        ),
        Document::new(
            Source::new(SourceKind::Memory, "notes/b"),
            "beta content that is also quite different",
        ),
    ];
    let report = ingestor.ingest_documents(docs.clone()).await;
    metrics.record_ingest(&report);
    let again = ingestor.ingest_documents(docs).await;
    metrics.record_ingest(&again);

    let ingested = capture.events_named("rag_ingested");
    assert_eq!(ingested.len(), 4);
    assert!(ingested.iter().all(|e| e.spans == ["rag.ingest_document"]));
    assert_eq!(
        ingested
            .iter()
            .filter(|e| e.fields["chunks_added"] == "1")
            .count(),
        2
    );
    assert_eq!(
        ingested
            .iter()
            .filter(|e| e.fields["chunks_unchanged"] == "1")
            .count(),
        2
    );
    let uris: Vec<String> = capture
        .0
        .lock()
        .unwrap()
        .spans
        .iter()
        .filter(|(n, _)| n == "rag.ingest_document")
        .map(|(_, f)| f["uri"].clone())
        .collect();
    assert_eq!(uris.iter().filter(|u| *u == "notes/a").count(), 2);

    let m = metrics.snapshot();
    assert_eq!(
        (
            m.ingest_documents,
            m.ingest_chunks_added,
            m.ingest_chunks_unchanged,
            m.ingest_failures
        ),
        (4, 2, 2, 0)
    );
}

#[tokio::test]
async fn answers_emit_started_and_completed_events_and_feed_the_counters() {
    let (capture, _guard) = capture();
    let metrics = RagMetrics::new();
    let llm = FnLlm::fixed(json!("Passage a says so [1]. See also [7]."));
    let answerer = RagAnswerer::new(llm, Arc::new(Stub));

    let grounded = answerer.answer(SECRET_QUERY, &[]).await.unwrap();
    metrics.record_answer(&grounded);
    let nothing = RagAnswerer::new(FnLlm::fixed(json!("x")), Arc::new(Stub))
        .answer("empty question", &[])
        .await
        .unwrap();
    metrics.record_answer(&nothing);

    let done = capture
        .events_named("rag_completed")
        .into_iter()
        .filter(|e| e.spans.contains(&"rag.answer".to_owned()))
        .collect::<Vec<_>>();
    assert_eq!(done.len(), 2);
    assert_eq!(done[0].fields["grounded"], "true");
    assert_eq!(done[0].fields["passages"], "2");
    assert_eq!(done[0].fields["cited"], "1");
    assert_eq!(done[0].fields["invalid_citations"], "1");
    assert_eq!(done[1].fields["grounded"], "false");
    assert!(!capture.everything_logged().contains("secret salary"));

    let m = metrics.snapshot();
    assert_eq!(
        (m.answers, m.ungrounded_answers, m.invalid_citations),
        (2, 1, 1)
    );
}

#[tokio::test]
async fn prometheus_output_is_well_formed_and_cumulative() {
    let metrics = RagMetrics::new();
    let r = ObservedRetriever::new(Arc::new(Stub), metrics.clone());
    for q in ["one", "two", "empty three"] {
        r.retrieve(&Query::new(q)).await.unwrap();
    }
    let text = metrics.snapshot().to_prometheus("ruxiq_rag");

    assert!(
        text.contains("# TYPE ruxiq_rag_retrievals_total counter\nruxiq_rag_retrievals_total 3\n")
    );
    assert!(text.contains("ruxiq_rag_empty_retrievals_total 1\n"));
    assert!(text.contains("# TYPE ruxiq_rag_retrieval_latency_seconds histogram"));
    let buckets: Vec<u64> = text
        .lines()
        .filter(|l| l.starts_with("ruxiq_rag_retrieval_latency_seconds_bucket"))
        .map(|l| l.rsplit(' ').next().unwrap().parse().unwrap())
        .collect();
    assert_eq!(buckets.len(), 14, "13 bounds and +Inf");
    assert!(
        buckets.windows(2).all(|w| w[0] <= w[1]),
        "bucket counts only grow"
    );
    assert_eq!(*buckets.last().unwrap(), 3);
    assert!(text.contains("ruxiq_rag_retrieval_latency_seconds_bucket{le=\"+Inf\"} 3\n"));
    assert!(text.contains("ruxiq_rag_retrieval_latency_seconds_count 3\n"));
    // every sample line is "name value" or "name{labels} value"
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        assert!(
            line.starts_with("ruxiq_rag_")
                && line.rsplit(' ').next().unwrap().parse::<f64>().is_ok(),
            "{line}"
        );
    }
    assert!(
        serde_json::to_string(&metrics.snapshot())
            .unwrap()
            .contains("\"retrievals\":3")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn counters_stay_exact_under_concurrent_use() {
    let metrics = RagMetrics::new();
    let r = Arc::new(ObservedRetriever::new(Arc::new(Stub), metrics.clone()));
    let tasks: Vec<_> = (0..40)
        .map(|_| {
            let r = r.clone();
            tokio::spawn(async move {
                for _ in 0..10 {
                    r.retrieve(&Query::new("query")).await.unwrap();
                }
            })
        })
        .collect();
    for t in tasks {
        t.await.unwrap();
    }
    let m = metrics.snapshot();
    assert_eq!(
        (m.retrievals, m.hits_returned, m.retrieval_latency.count),
        (400, 800, 400)
    );
}
