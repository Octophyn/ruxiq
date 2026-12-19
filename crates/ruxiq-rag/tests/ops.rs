mod common;

use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use common::FnLlm;
use futures_util::stream::{self, BoxStream};
use ruxiq_models::embedding::EmbeddingModel;
use ruxiq_models::error::ModelError;
use ruxiq_rag::enrich::{EnrichOptions, EnrichmentPipeline, LlmEnricher};
use ruxiq_rag::loader::{Loader, MemoryLoader, SourceScope};
use ruxiq_rag::model::{Chunk, Document, Hit, Metadata, Source, SourceKind, Span};
use ruxiq_rag::temporal::Clock;
use ruxiq_rag::{
    AccessContext, Bm25Index, CachedRetriever, CancelToken, FileCheckpoint, Filter,
    InMemoryVectorStore, IngestCheckpoint, Ingestor, MemoryCheckpoint, Query, RagError,
    ReembedOptions, Result, Retriever, SecureRetriever, VectorRetriever, VectorStore, reembed,
    verify_embedder,
};
use ruxiq_testkit::HashEmbedder;
use serde_json::json;

fn doc(uri: &str, text: &str) -> Document {
    Document::new(Source::new(SourceKind::Memory, uri), text)
}

fn corpus(n: usize) -> Vec<Document> {
    (0..n)
        .map(|i| {
            doc(
                &format!("d{i:02}"),
                &format!("document number {i} discusses subject{i} in some detail"),
            )
        })
        .collect()
}

/// Embeds like HashEmbedder under another model name, recording every text.
struct Recording {
    inner: HashEmbedder,
    name: &'static str,
    seen: Mutex<Vec<String>>,
}

impl Recording {
    fn new(name: &'static str, dims: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: HashEmbedder::new(dims),
            name,
            seen: Mutex::new(vec![]),
        })
    }
}

#[async_trait]
impl EmbeddingModel for Recording {
    fn model(&self) -> &str {
        self.name
    }
    async fn batch_embed(
        &self,
        texts: &[String],
    ) -> std::result::Result<Vec<Vec<f32>>, ModelError> {
        self.seen.lock().unwrap().extend(texts.iter().cloned());
        self.inner.batch_embed(texts).await
    }
}

async fn populated(embedder: Arc<dyn EmbeddingModel>, n: usize) -> Arc<InMemoryVectorStore> {
    let store = Arc::new(InMemoryVectorStore::new());
    let ingestor = Ingestor::with_defaults(embedder, store.clone()).unwrap();
    assert!(ingestor.ingest_documents(corpus(n)).await.is_success());
    store
}

// ------------------------------------------------------------------- migration

#[tokio::test]
async fn moving_to_a_new_embedding_model_needs_no_original_documents() {
    let old = Recording::new("old-model", 64);
    let source = populated(old.clone(), 10).await;
    let new = Recording::new("new-model", 128);
    let target = Arc::new(InMemoryVectorStore::new());

    let mut batches = 0;
    let report = reembed(
        &*source,
        &*target,
        &*new,
        ReembedOptions::new().batch_size(4),
        |_| batches += 1,
    )
    .await
    .unwrap();
    assert!(report.completed && !report.cancelled);
    assert_eq!(
        (report.chunks, report.batches, report.cursor.clone()),
        (10, 3, None)
    );
    assert_eq!(batches, 3);

    let (info_old, info_new) = (source.info().await.unwrap(), target.info().await.unwrap());
    assert_eq!(
        (info_old.embedding_model.as_deref(), info_old.dimensions),
        (Some("old-model"), Some(64))
    );
    assert_eq!(
        (
            info_new.embedding_model.as_deref(),
            info_new.dimensions,
            info_new.chunks
        ),
        (Some("new-model"), Some(128), 10)
    );
    assert_eq!(
        source.count().await.unwrap(),
        10,
        "the source is left untouched"
    );

    let hits = VectorRetriever::new(new.clone(), target.clone())
        .retrieve(&Query::new("subject7 detail").top_k(1))
        .await
        .unwrap();
    assert_eq!(
        hits[0].chunk.text,
        "document number 7 discusses subject7 in some detail"
    );
    assert_eq!(
        new.seen.lock().unwrap().len(),
        10 + 1,
        "ten chunks and the query"
    );
}

#[tokio::test]
async fn chunk_metadata_enrichment_context_and_tenancy_survive_the_move() {
    let llm = FnLlm::fixed(json!({"context": "From the ACME handbook"}));
    let enrich = EnrichmentPipeline::new().with(Arc::new(LlmEnricher::new(llm, {
        let mut v = EnrichOptions::default();
        v.context = true;
        v
    })));
    let old_embedder = Arc::new(HashEmbedder::new(64));
    let source = Arc::new(InMemoryVectorStore::new());
    Ingestor::with_defaults(old_embedder, source.clone())
        .unwrap()
        .tenant("acme")
        .enrich(enrich)
        .ingest_documents(vec![
            doc("handbook", "vacation policy details").metadata("acl", json!(["hr"])),
        ])
        .await;

    let new = Recording::new("new-model", 128);
    let target = Arc::new(InMemoryVectorStore::new());
    reembed(&*source, &*target, &*new, ReembedOptions::new(), |_| {})
        .await
        .unwrap();

    assert_eq!(
        new.seen.lock().unwrap()[0],
        "From the ACME handbook\n\nvacation policy details",
        "the enrichment context is embedded, as in ingestion"
    );
    let secure = SecureRetriever::new(Arc::new(VectorRetriever::new(new, target)));
    let hr = secure
        .retrieve(&Query::new("vacation").access(AccessContext::new("acme").principal("hr")))
        .await
        .unwrap();
    assert_eq!(hr.len(), 1);
    assert_eq!(hr[0].chunk.metadata["context"], "From the ACME handbook");
    assert!(
        secure
            .retrieve(&Query::new("vacation").access(AccessContext::new("acme")))
            .await
            .unwrap()
            .is_empty(),
        "the ACL came along"
    );
}

#[tokio::test]
async fn an_interrupted_migration_resumes_from_its_cursor_without_gaps_or_repeats() {
    let source = populated(Recording::new("old", 64), 10).await;
    let new = Recording::new("new", 128);
    let target = Arc::new(InMemoryVectorStore::new());

    let token = CancelToken::new();
    let saved = Mutex::new(None::<String>);
    let first = reembed(
        &*source,
        &*target,
        &*new,
        ReembedOptions::new()
            .batch_size(3)
            .cancel_with(token.clone()),
        |p| {
            *saved.lock().unwrap() = p.cursor.clone();
            if p.chunks >= 6 {
                token.cancel(); // stop after the second batch
            }
        },
    )
    .await
    .unwrap();
    assert!(first.cancelled && !first.completed);
    assert_eq!((first.chunks, target.count().await.unwrap()), (6, 6));
    let cursor = saved
        .lock()
        .unwrap()
        .clone()
        .expect("a cursor was reported");
    assert_eq!(first.cursor.as_deref(), Some(cursor.as_str()));

    let embedded_before = new.seen.lock().unwrap().len();
    let second = reembed(
        &*source,
        &*target,
        &*new,
        ReembedOptions::new().batch_size(3).resume_from(cursor),
        |_| {},
    )
    .await
    .unwrap();
    assert!(second.completed);
    assert_eq!(second.chunks, 4, "only the remainder was processed");
    assert_eq!(new.seen.lock().unwrap().len() - embedded_before, 4);
    assert_eq!(target.count().await.unwrap(), 10);
    assert_eq!(target.documents().await.unwrap().len(), 10);
}

#[tokio::test]
async fn a_target_built_with_another_model_is_refused_before_any_work() {
    let source = populated(Recording::new("old", 64), 5).await;
    let target = populated(Recording::new("other", 64), 1).await;
    let new = Recording::new("new", 64);
    let err = reembed(&*source, &*target, &*new, ReembedOptions::new(), |_| {})
        .await
        .unwrap_err();
    assert!(
        matches!(err, RagError::ModelMismatch { expected, actual } if expected == "other" && actual == "new")
    );
    assert!(new.seen.lock().unwrap().is_empty());
    assert_eq!(target.count().await.unwrap(), 1);
}

#[tokio::test]
async fn scanning_pages_through_every_chunk_exactly_once() {
    let store = populated(Recording::new("m", 64), 6).await;
    for limit in [1, 2, 3, 6, 100] {
        let (mut cursor, mut ids) = (None::<String>, Vec::new());
        loop {
            let page = store.scan(cursor.as_deref(), limit).await.unwrap();
            assert!(page.chunks.len() <= limit);
            ids.extend(page.chunks.iter().map(|c| c.id.clone()));
            cursor = page.next;
            if cursor.is_none() {
                break;
            }
        }
        assert_eq!(ids.len(), 6, "limit {limit}");
        let mut sorted = ids.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted, ids, "limit {limit}: no repeats and a stable order");
    }
    assert!(
        InMemoryVectorStore::new()
            .scan(None, 10)
            .await
            .unwrap()
            .chunks
            .is_empty()
    );
}

#[tokio::test]
async fn startup_verification_catches_a_changed_embedding_configuration() {
    let store = populated(Recording::new("model-a", 64), 3).await;
    verify_embedder(&*store, &*Recording::new("model-a", 64))
        .await
        .unwrap();
    assert!(matches!(
        verify_embedder(&*store, &*Recording::new("model-b", 64)).await,
        Err(RagError::ModelMismatch { .. })
    ));

    // same name, different output size: a silently reconfigured model
    assert!(matches!(
        verify_embedder(&*store, &*Recording::new("model-a", 96)).await,
        Err(RagError::DimensionMismatch {
            expected: 64,
            actual: 96
        })
    ));
    verify_embedder(&InMemoryVectorStore::new(), &*Recording::new("anything", 8))
        .await
        .unwrap();
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn sqlite_stores_migrate_and_report_what_they_hold() {
    use ruxiq_rag::store::SqliteVectorStore;
    let dir = tempfile::tempdir().unwrap();
    let source = Arc::new(SqliteVectorStore::open(dir.path().join("old.db")).unwrap());
    Ingestor::with_defaults(Recording::new("old", 64), source.clone())
        .unwrap()
        .ingest_documents(corpus(7))
        .await;
    let target = SqliteVectorStore::open(dir.path().join("new.db")).unwrap();
    let new = Recording::new("new", 32);
    let report = reembed(
        &*source,
        &target,
        &*new,
        ReembedOptions::new().batch_size(3),
        |_| {},
    )
    .await
    .unwrap();
    assert_eq!((report.chunks, report.batches), (7, 3));
    let info = target.info().await.unwrap();
    assert_eq!(
        (
            info.embedding_model.as_deref(),
            info.dimensions,
            info.chunks
        ),
        (Some("new"), Some(32), 7)
    );
    drop(target);
    assert_eq!(
        SqliteVectorStore::open(dir.path().join("new.db"))
            .unwrap()
            .info()
            .await
            .unwrap()
            .chunks,
        7,
        "persisted"
    );
}

// ------------------------------------------------------------------ result cache

struct TestClock(AtomicI64);
impl Clock for TestClock {
    fn now(&self) -> i64 {
        self.0.load(Ordering::SeqCst)
    }
}

struct Counting {
    calls: AtomicUsize,
    empty: bool,
    fail: bool,
}

impl Counting {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            calls: AtomicUsize::new(0),
            empty: false,
            fail: false,
        })
    }
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl Retriever for Counting {
    fn name(&self) -> &str {
        "counting"
    }
    async fn retrieve(&self, q: &Query) -> Result<Vec<Hit>> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        if self.fail {
            return Err(RagError::Store("down".into()));
        }
        if self.empty {
            return Ok(vec![]);
        }
        let tenant = q
            .access
            .as_ref()
            .map(|a| a.tenant.clone())
            .unwrap_or_default();
        let id = format!("{tenant}-{}-{n}", q.text);
        Ok(vec![Hit {
            chunk: Chunk {
                id: id.clone(),
                doc_id: id.clone(),
                source: Source::new(SourceKind::Memory, id.clone()),
                text: id.clone(),
                ordinal: 0,
                span: Span { start: 0, end: 0 },
                parent_id: None,
                metadata: Metadata::new(),
                content_hash: id,
            },
            score: 1.0,
            retriever: "counting".into(),
            rank: 1,
        }])
    }
}

fn cache(inner: Arc<Counting>, clock: Arc<TestClock>) -> CachedRetriever {
    CachedRetriever::new(inner, Duration::from_secs(60), 100).clock(clock)
}

#[tokio::test]
async fn repeated_queries_are_served_from_the_cache_until_they_expire() {
    let (inner, clock) = (Counting::new(), Arc::new(TestClock(AtomicI64::new(1000))));
    let c = cache(inner.clone(), clock.clone());
    let q = Query::new("refund policy").top_k(3);

    let first = c.retrieve(&q).await.unwrap();
    let second = c.retrieve(&q).await.unwrap();
    assert_eq!(inner.calls(), 1);
    assert_eq!(first[0].chunk.id, second[0].chunk.id);
    assert_eq!((c.stats().hits, c.stats().misses), (1, 1));
    assert!((c.stats().hit_rate() - 0.5).abs() < 1e-9);

    clock.0.store(1059, Ordering::SeqCst);
    c.retrieve(&q).await.unwrap();
    assert_eq!(inner.calls(), 1, "still fresh at 59s");
    clock.0.store(1060, Ordering::SeqCst);
    c.retrieve(&q).await.unwrap();
    assert_eq!(inner.calls(), 2, "expired at the ttl");

    c.invalidate();
    assert!(c.is_empty());
    c.retrieve(&q).await.unwrap();
    assert_eq!(inner.calls(), 3);
}

#[tokio::test]
async fn anything_that_can_change_the_answer_is_part_of_the_key() {
    let (inner, clock) = (Counting::new(), Arc::new(TestClock(AtomicI64::new(0))));
    let c = cache(inner.clone(), clock);
    let base = || Query::new("question").top_k(3);
    let variants = vec![
        base(),
        base().top_k(4),
        base().min_score(0.5),
        base().filter(Filter::eq("team", "a")),
        base().filter(Filter::eq("team", "b")),
        base().history(vec![ruxiq_models::prompt::Message::user("earlier turn")]),
        Query::new("other question").top_k(3),
        base().access(AccessContext::new("acme")),
        base().access(AccessContext::new("acme").principal("alice")),
        base().access(AccessContext::new("globex")),
    ];
    for q in &variants {
        c.retrieve(q).await.unwrap();
    }
    assert_eq!(
        inner.calls(),
        variants.len(),
        "every variant is a separate entry"
    );
    for q in &variants {
        c.retrieve(q).await.unwrap();
    }
    assert_eq!(
        inner.calls(),
        variants.len(),
        "and each is then served from the cache"
    );
}

#[tokio::test]
async fn one_users_cached_results_are_never_served_to_another() {
    let (inner, clock) = (Counting::new(), Arc::new(TestClock(AtomicI64::new(0))));
    let secure = SecureRetriever::new(Arc::new(cache(inner.clone(), clock)));
    // a cache below the access check still keys on who is asking
    let q = |t: &str| Query::new("salary bands").access(AccessContext::new(t));
    let _ = secure.retrieve(&q("acme")).await;
    let _ = secure.retrieve(&q("globex")).await;
    assert_eq!(inner.calls(), 2);
    assert!(
        secure.retrieve(&Query::new("salary bands")).await.is_err(),
        "no context, no answer, and nothing cached for it"
    );
    assert_eq!(inner.calls(), 2);
}

#[tokio::test]
async fn failures_and_empty_results_are_not_remembered_by_default() {
    let clock = Arc::new(TestClock(AtomicI64::new(0)));
    let failing = Arc::new(Counting {
        calls: AtomicUsize::new(0),
        empty: false,
        fail: true,
    });
    let c = cache(failing.clone(), clock.clone());
    assert!(
        c.retrieve(&Query::new("q")).await.is_err() && c.retrieve(&Query::new("q")).await.is_err()
    );
    assert_eq!(failing.calls(), 2);

    let empty = Arc::new(Counting {
        calls: AtomicUsize::new(0),
        empty: true,
        fail: false,
    });
    let c = cache(empty.clone(), clock.clone());
    c.retrieve(&Query::new("q")).await.unwrap();
    c.retrieve(&Query::new("q")).await.unwrap();
    assert_eq!(empty.calls(), 2, "new documents may be about to arrive");
    let negative = cache(empty.clone(), clock).cache_empty_results(true);
    negative.retrieve(&Query::new("q")).await.unwrap();
    negative.retrieve(&Query::new("q")).await.unwrap();
    assert_eq!(empty.calls(), 3);
}

#[tokio::test]
async fn the_least_recently_used_entry_is_evicted_at_capacity() {
    let (inner, clock) = (Counting::new(), Arc::new(TestClock(AtomicI64::new(0))));
    let c = CachedRetriever::new(inner.clone(), Duration::from_secs(60), 2).clock(clock);
    for q in ["a", "b"] {
        c.retrieve(&Query::new(q)).await.unwrap();
    }
    c.retrieve(&Query::new("a")).await.unwrap(); // touch a, so b is the oldest
    c.retrieve(&Query::new("c")).await.unwrap(); // evicts b
    assert_eq!(c.len(), 2);
    let calls = inner.calls();
    c.retrieve(&Query::new("a")).await.unwrap();
    assert_eq!(inner.calls(), calls, "a survived");
    c.retrieve(&Query::new("b")).await.unwrap();
    assert_eq!(inner.calls(), calls + 1, "b was evicted");
}

// ----------------------------------------------------------- cancellation

/// Yields `docs`, cancelling the token as it produces the `cancel_at`-th one.
struct CancellingLoader {
    docs: Vec<Document>,
    token: CancelToken,
    cancel_at: usize,
    scope: SourceScope,
}

impl Loader for CancellingLoader {
    fn load(&self) -> BoxStream<'_, Result<Document>> {
        Box::pin(stream::iter(self.docs.iter().enumerate().map(|(i, d)| {
            if i == self.cancel_at {
                self.token.cancel();
            }
            Ok(d.clone())
        })))
    }
    fn scope(&self) -> Option<SourceScope> {
        Some(self.scope.clone())
    }
}

#[tokio::test]
async fn cancelling_stops_new_documents_and_a_rerun_finishes_the_job() {
    let store = Arc::new(InMemoryVectorStore::new());
    let token = CancelToken::new();
    let ingestor = Ingestor::with_defaults(Arc::new(HashEmbedder::default()), store.clone())
        .unwrap()
        .concurrency(1)
        .cancel_token(token.clone());
    let loader = CancellingLoader {
        docs: corpus(8),
        token: token.clone(),
        cancel_at: 3,
        scope: SourceScope::prefix(SourceKind::Memory, "d"),
    };

    let first = ingestor.ingest(&loader).await;
    assert!(first.cancelled);
    assert_eq!(
        first.documents, 3,
        "documents already started finished; the rest were never begun"
    );
    assert_eq!(store.documents().await.unwrap().len(), 3);

    let again = Ingestor::with_defaults(Arc::new(HashEmbedder::default()), store.clone())
        .unwrap()
        .ingest(&MemoryLoader::new(corpus(8)))
        .await;
    assert!(!again.cancelled);
    assert_eq!((again.chunks_unchanged, again.chunks_added), (3, 5));
    assert_eq!(store.documents().await.unwrap().len(), 8);
}

#[tokio::test]
async fn a_cancelled_sync_never_deletes_anything() {
    let store = Arc::new(InMemoryVectorStore::new());
    let plain = Ingestor::with_defaults(Arc::new(HashEmbedder::default()), store.clone()).unwrap();
    plain.ingest_documents(corpus(8)).await;

    let token = CancelToken::new();
    let ingestor = Ingestor::with_defaults(Arc::new(HashEmbedder::default()), store.clone())
        .unwrap()
        .concurrency(1)
        .cancel_token(token.clone());
    // the source still has all 8, but the run is stopped after 3, so 5 look "missing"
    let loader = CancellingLoader {
        docs: corpus(8),
        token,
        cancel_at: 3,
        scope: SourceScope::prefix(SourceKind::Memory, "d"),
    };
    let report = ingestor.sync(&loader).await.unwrap();
    assert!(report.ingest.cancelled);
    assert!(report.removed.is_empty());
    assert!(
        report
            .removals_skipped
            .as_deref()
            .unwrap()
            .contains("cancelled")
    );
    assert_eq!(store.documents().await.unwrap().len(), 8);
}

// ------------------------------------------------------------- checkpoints

#[tokio::test]
async fn finished_documents_are_skipped_on_a_rerun_and_changed_ones_are_not() {
    let embedder = Arc::new(HashEmbedder::default());
    let store = Arc::new(InMemoryVectorStore::new());
    let llm = FnLlm::fixed(json!({"entities": []}));
    let build = |store: Arc<InMemoryVectorStore>, cp: Arc<MemoryCheckpoint>| {
        let enrich = EnrichmentPipeline::new().with(Arc::new(LlmEnricher::new(llm.clone(), {
            let mut v = EnrichOptions::default();
            v.entities = true;
            v
        })));
        Ingestor::with_defaults(embedder.clone(), store)
            .unwrap()
            .enrich(enrich)
            .checkpoint(cp)
    };
    let cp = Arc::new(MemoryCheckpoint::new());
    let ingestor = build(store.clone(), cp.clone());

    let first = ingestor.ingest_documents(corpus(5)).await;
    assert_eq!(
        (first.documents, first.documents_skipped_checkpoint),
        (5, 0)
    );
    assert_eq!(cp.len(), 5);
    let (embedded, llm_calls) = (embedder.texts_embedded(), llm.calls());

    let second = ingestor.ingest_documents(corpus(5)).await;
    assert_eq!(
        (second.documents, second.documents_skipped_checkpoint),
        (0, 5)
    );
    assert_eq!(
        (embedder.texts_embedded(), llm.calls()),
        (embedded, llm_calls),
        "no embedding, no enrichment, no chunking"
    );

    let mut changed = corpus(5);
    changed[2] = doc("d02", "completely rewritten text about something else");
    let third = ingestor.ingest_documents(changed).await;
    assert_eq!(
        (third.documents, third.documents_skipped_checkpoint),
        (1, 4)
    );

    // the checkpoint survived but the store did not: nothing may be skipped
    let fresh = Arc::new(InMemoryVectorStore::new());
    let lost = build(fresh.clone(), cp).ingest_documents(corpus(5)).await;
    assert_eq!((lost.documents, lost.documents_skipped_checkpoint), (5, 0));
    assert_eq!(fresh.count().await.unwrap(), 5);
}

#[tokio::test]
async fn the_checkpoint_steps_aside_when_in_memory_indexes_need_rebuilding_or_when_forced() {
    let store = Arc::new(InMemoryVectorStore::new());
    let cp = Arc::new(MemoryCheckpoint::new());
    let with_index = || {
        Ingestor::with_defaults(Arc::new(HashEmbedder::default()), store.clone())
            .unwrap()
            .keyword_index(Arc::new(Bm25Index::default()))
            .checkpoint(cp.clone())
    };
    with_index().ingest_documents(corpus(3)).await;
    let again = with_index().ingest_documents(corpus(3)).await;
    assert_eq!(
        (again.documents, again.documents_skipped_checkpoint),
        (3, 0),
        "the keyword index is rebuilt by processing, so nothing is skipped"
    );

    let forced = Ingestor::with_defaults(Arc::new(HashEmbedder::default()), store.clone())
        .unwrap()
        .checkpoint(cp.clone())
        .force(true);
    assert_eq!(
        forced
            .ingest_documents(corpus(3))
            .await
            .documents_skipped_checkpoint,
        0
    );
}

#[tokio::test]
async fn documents_with_tolerated_failures_are_retried_and_removal_forgets() {
    let store = Arc::new(InMemoryVectorStore::new());
    let cp = Arc::new(MemoryCheckpoint::new());
    let flaky = FnLlm::new(|_, _| Err(ModelError::Network("down".into())));
    let tolerant = EnrichmentPipeline::new()
        .with(Arc::new(LlmEnricher::new(flaky, {
            let mut v = EnrichOptions::default();
            v.entities = true;
            v
        })))
        .tolerate_failures(true);
    let ingestor = Ingestor::with_defaults(Arc::new(HashEmbedder::default()), store.clone())
        .unwrap()
        .enrich(tolerant)
        .checkpoint(cp.clone());
    let report = ingestor.ingest_documents(corpus(2)).await;
    assert!(report.is_success() && !report.enrichment_failures.is_empty());
    assert!(
        cp.is_empty(),
        "an incompletely enriched document is not 'done'"
    );

    let healthy = Ingestor::with_defaults(Arc::new(HashEmbedder::default()), store.clone())
        .unwrap()
        .checkpoint(cp.clone());
    healthy.ingest_documents(corpus(2)).await;
    assert_eq!(cp.len(), 2);
    let d = corpus(2).remove(0);
    healthy.remove_document(&d.id).await.unwrap();
    assert_eq!(cp.len(), 1, "removing a document forgets it");
    assert!(!cp.is_done(&d.id, &d.content_hash).await.unwrap());
}

#[tokio::test]
async fn the_file_checkpoint_survives_restarts_and_torn_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ingest.checkpoint");
    {
        let cp = FileCheckpoint::open(&path).unwrap();
        cp.mark_done("a", "h1").await.unwrap();
        cp.mark_done("b", "h2").await.unwrap();
        cp.mark_done("a", "h3").await.unwrap();
        cp.forget("b").await.unwrap();
    }
    // simulate a crash in the middle of writing the next record
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all_compat(b"{\"id\":\"c\",\"ha");

    let cp = FileCheckpoint::open(&path).unwrap();
    assert_eq!(cp.len(), 1);
    assert!(cp.is_done("a", "h3").await.unwrap());
    assert!(
        !cp.is_done("a", "h1").await.unwrap(),
        "a changed hash is not done"
    );
    assert!(
        !cp.is_done("b", "h2").await.unwrap(),
        "forgotten stays forgotten"
    );
    assert!(
        !cp.is_done("c", "x").await.unwrap(),
        "the torn record is ignored"
    );
    cp.mark_done("d", "h4").await.unwrap();
    assert!(
        FileCheckpoint::open(&path)
            .unwrap()
            .is_done("d", "h4")
            .await
            .unwrap()
    );
}

trait WriteCompat {
    fn write_all_compat(self, bytes: &[u8]);
}
impl WriteCompat for std::fs::File {
    fn write_all_compat(mut self, bytes: &[u8]) {
        use std::io::Write;
        self.write_all(bytes).unwrap();
    }
}

/// The same vectors under another model's name: what a changed embedding configuration of the same size looks like.
struct Renamed(HashEmbedder, &'static str);

#[async_trait]
impl EmbeddingModel for Renamed {
    fn model(&self) -> &str {
        self.1
    }
    async fn batch_embed(
        &self,
        texts: &[String],
    ) -> std::result::Result<Vec<Vec<f32>>, ModelError> {
        self.0.batch_embed(texts).await
    }
}

#[tokio::test]
async fn searching_with_another_model_of_the_same_size_is_refused() {
    let store = Arc::new(InMemoryVectorStore::new());
    // empty store: nothing to compare against yet, searching is fine
    let early = VectorRetriever::new(
        Arc::new(Renamed(HashEmbedder::new(32), "other")),
        store.clone(),
    );
    assert!(
        early
            .retrieve(&Query::new("tides"))
            .await
            .unwrap()
            .is_empty()
    );

    let ingestor = Ingestor::new(
        Arc::new(HashEmbedder::new(32)),
        store.clone(),
        Arc::new(ruxiq_rag::chunk::RecursiveChunker::new(50, 0).unwrap()),
    );
    ingestor
        .ingest_documents(vec![doc("a", "tidal barrages")])
        .await;

    let err = early.retrieve(&Query::new("tides")).await.unwrap_err();
    assert!(
        matches!(&err, RagError::ModelMismatch { expected, actual } if expected == "hash-embedder" && actual == "other"),
        "{err:?}"
    );
    let right = VectorRetriever::new(Arc::new(HashEmbedder::new(32)), store);
    assert_eq!(
        right
            .retrieve(&Query::new("tidal barrages"))
            .await
            .unwrap()
            .len(),
        1
    );
}
