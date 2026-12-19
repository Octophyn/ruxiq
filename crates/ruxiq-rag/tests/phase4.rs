//! Semantic chunking, enrichment, deduplication, embedding caches and
//! collection routing, exercised through the real ingestion pipeline.
//!
//! The "LLM" used for enrichment is a deterministic stand-in that derives its
//! answers from the prompt, so these tests prove the plumbing and the effect of
//! enrichment on retrieval; they say nothing about how a real model performs.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use ruxiq_models::error::ModelError;
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::Prompt;
use ruxiq_models::response::{ChatResponse, ChatStream};
use ruxiq_rag::chunk::{RecursiveChunker, SemanticChunker};
use ruxiq_rag::dedup::MinHashDedup;
use ruxiq_rag::embed::{CachedEmbedder, EmbeddingCache, MemoryEmbeddingCache};
use ruxiq_rag::enrich::{
    EnrichOptions, EnrichmentCache, EnrichmentPipeline, LlmEnricher, MemoryEnrichmentCache,
};
use ruxiq_rag::eval::{GoldQuery, Judgment, evaluate};
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_rag::tokenizer::WhitespaceTokenizer;
use ruxiq_rag::{
    Bm25Index, Collection, CollectionRouter, DocMatcher, Filter, HybridRetriever,
    InMemoryVectorStore, Ingestor, KeywordIndex, KeywordRetriever, Query, RagError, Retriever,
    VectorRetriever, VectorStore,
};
use ruxiq_testkit::HashEmbedder;
use serde_json::{Value, json};

// ---------------------------------------------------------------- test doubles

/// Answers enrichment prompts deterministically from their content.
struct ScriptedLlm {
    calls: AtomicUsize,
    /// Chunk texts containing this make the call fail.
    poison: Option<&'static str>,
    seen_schemas: Mutex<Vec<Value>>,
}

impl ScriptedLlm {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            calls: AtomicUsize::new(0),
            poison: None,
            seen_schemas: Mutex::new(vec![]),
        })
    }

    fn poisoned(word: &'static str) -> Arc<Self> {
        Arc::new(Self {
            calls: AtomicUsize::new(0),
            poison: Some(word),
            seen_schemas: Mutex::new(vec![]),
        })
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl LLM for ScriptedLlm {
    fn provider(&self) -> &str {
        "scripted"
    }
    fn model(&self) -> &str {
        "scripted-1"
    }
    async fn run(&self, _: Prompt) -> Result<ChatResponse, ModelError> {
        unreachable!()
    }
    async fn stream(&self, _: Prompt) -> Result<ChatStream, ModelError> {
        unreachable!()
    }
    async fn run_json(&self, prompt: Prompt, schema: Value) -> Result<ChatResponse, ModelError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen_schemas.lock().unwrap().push(schema.clone());
        let text = &prompt.text;
        let between = |open: &str, close: &str| {
            text.split_once(open)
                .and_then(|(_, rest)| rest.split_once(close))
                .map(|(inner, _)| inner.trim().to_owned())
        };
        let chunk = between("<chunk>", "</chunk>").unwrap_or_default();
        if self.poison.is_some_and(|p| chunk.contains(p)) {
            return Err(ModelError::Network("model unavailable".into()));
        }
        let props = schema["properties"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        let mut out = serde_json::Map::new();
        if props.contains_key("context") {
            // "situate the chunk": quote the first line of the document, which names the subject
            let title = between("<document>", "</document>")
                .and_then(|d| d.lines().next().map(str::to_owned))
                .unwrap_or_default();
            out.insert("context".into(), json!(format!("Excerpt from: {title}")));
        }
        if props.contains_key("entities") {
            let names: Vec<Value> = chunk
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| w.chars().next().is_some_and(char::is_uppercase) && w.len() > 2)
                .map(|w| json!({"name": w, "type": "thing"}))
                .collect();
            out.insert("entities".into(), json!(names));
        }
        if props.contains_key("title") {
            out.insert("title".into(), json!("A report"));
            out.insert("summary".into(), json!("About a company."));
        }
        Ok(ChatResponse::new(Value::Object(out).to_string(), ""))
    }
}

fn doc(uri: &str, text: &str) -> Document {
    Document::new(Source::new(SourceKind::Memory, uri), text)
}

fn small_chunker(max: usize) -> Arc<RecursiveChunker> {
    Arc::new(
        RecursiveChunker::new(max, 0)
            .unwrap()
            .with_tokenizer(Arc::new(WhitespaceTokenizer)),
    )
}

fn report(company: &str, growth: u32) -> Document {
    doc(
        &format!("reports/{}", company.to_lowercase()),
        &format!(
            "{company} Corp 2023 Q2 earnings report\n\nRevenue grew {growth}% compared to the previous quarter.\n\nThe outlook for next year remains stable."
        ),
    )
}

// ------------------------------------------------------------ semantic chunking

#[tokio::test]
async fn semantic_chunks_make_topics_retrievable_as_units() {
    let text = "Rust ownership rules govern borrowing in Rust. Ownership in Rust prevents data races. Borrowing in Rust is checked at compile time. \
        Banana bread needs ripe bananas and flour. Bake the banana bread with butter and sugar. Cool the banana bread before slicing.";
    let embedder = Arc::new(HashEmbedder::new(512));
    let store = Arc::new(InMemoryVectorStore::new());
    let chunker = Arc::new(
        SemanticChunker::new(embedder.clone(), 100)
            .unwrap()
            .with_tokenizer(Arc::new(WhitespaceTokenizer))
            .window(0)
            .min_tokens(1),
    );
    let ingestor = Ingestor::new(embedder.clone(), store.clone(), chunker);
    let report = ingestor.ingest_documents(vec![doc("mixed", text)]).await;
    assert!(report.is_success());
    assert_eq!(report.chunks_added, 2);

    let hits = VectorRetriever::new(embedder, store)
        .retrieve(&Query::new("how long to bake banana bread").top_k(1))
        .await
        .unwrap();
    assert!(hits[0].chunk.text.starts_with("Banana bread needs"));
    assert!(
        !hits[0].chunk.text.contains("Rust"),
        "the cooking chunk contains no rust sentences"
    );
}

// -------------------------------------------------------------- embedding cache

#[tokio::test]
async fn rebuilding_an_index_from_an_embedding_cache_costs_no_model_calls() {
    let model = Arc::new(HashEmbedder::default());
    let cache: Arc<dyn EmbeddingCache> = Arc::new(MemoryEmbeddingCache::new(1000));
    let cached = Arc::new(CachedEmbedder::new(model.clone(), cache));
    let docs: Vec<_> = (0..10)
        .map(|i| {
            doc(
                &format!("d{i}"),
                &format!("document {i} discusses topic{i} in detail"),
            )
        })
        .collect();

    let first =
        Ingestor::with_defaults(cached.clone(), Arc::new(InMemoryVectorStore::new())).unwrap();
    first.ingest_documents(docs.clone()).await;
    let after_first = model.texts_embedded();
    assert_eq!(after_first, 10);

    // a brand new store, as after data loss or a migration: every chunk must be embedded again
    let fresh = Arc::new(InMemoryVectorStore::new());
    let rebuild = Ingestor::with_defaults(cached.clone(), fresh.clone()).unwrap();
    let report = rebuild.ingest_documents(docs).await;
    assert_eq!(report.chunks_added, 10);
    assert_eq!(
        model.texts_embedded(),
        after_first,
        "all vectors came from the cache"
    );
    assert_eq!(cached.stats().hits, 10);
    assert_eq!(fresh.count().await.unwrap(), 10);
}

// ---------------------------------------------------------------- deduplication

fn long_article(topic: &str) -> String {
    (0..30)
        .map(|i| format!("In section {i} the {topic} system handles request number {i} using strategy {} and cache layer {}.", i * 7 % 5, i * 3 % 4))
        .collect::<Vec<_>>()
        .join(" ")
}

#[tokio::test]
async fn duplicates_are_skipped_and_reported() {
    let store = Arc::new(InMemoryVectorStore::new());
    let ingestor = Ingestor::with_defaults(Arc::new(HashEmbedder::default()), store.clone())
        .unwrap()
        .dedup(Arc::new(MinHashDedup::new(0.8)));
    let original = long_article("billing");
    let docs = vec![
        doc("a", &original),
        doc("b-copy", &original),
        doc(
            "c-near",
            &original.replacen("request number 3", "request number 3000", 1),
        ),
        doc("d-other", &long_article("shipping")),
    ];
    // ingest sequentially so "first wins" is deterministic
    let mut all = ruxiq_rag::IngestReport::default();
    for d in docs {
        let r = ingestor.ingest_document(&d).await.unwrap();
        all.documents += r.documents;
        all.duplicates.extend(r.duplicates);
    }

    assert_eq!(all.documents, 2);
    assert_eq!(all.duplicates.len(), 2);
    let b = all.duplicates.iter().find(|d| d.uri == "b-copy").unwrap();
    assert_eq!((b.duplicate_of.as_str(), b.similarity), ("a", 1.0));
    let c = all.duplicates.iter().find(|d| d.uri == "c-near").unwrap();
    assert!(c.duplicate_of == "a" && c.similarity >= 0.8 && c.similarity < 1.0);

    let mut uris: Vec<_> = store
        .documents()
        .await
        .unwrap()
        .into_iter()
        .map(|d| d.source.uri)
        .collect();
    uris.sort();
    assert_eq!(uris, ["a", "d-other"]);
}

#[tokio::test]
async fn a_document_edited_into_a_duplicate_is_dropped_and_removal_frees_the_original() {
    let store = Arc::new(InMemoryVectorStore::new());
    let ingestor = Ingestor::with_defaults(Arc::new(HashEmbedder::default()), store.clone())
        .unwrap()
        .dedup(Arc::new(MinHashDedup::new(0.9)));
    let a = doc("a", &long_article("billing"));
    ingestor.ingest_document(&a).await.unwrap();
    ingestor
        .ingest_document(&doc("e", &long_article("support")))
        .await
        .unwrap();
    assert_eq!(store.documents().await.unwrap().len(), 2);

    // `e` is rewritten to repeat `a`
    let report = ingestor
        .ingest_document(&doc("e", &long_article("billing")))
        .await
        .unwrap();
    assert_eq!(report.duplicates.len(), 1);
    let left: Vec<_> = store
        .documents()
        .await
        .unwrap()
        .into_iter()
        .map(|d| d.source.uri)
        .collect();
    assert_eq!(left, ["a"], "the stale version of `e` must not linger");

    ingestor.remove_document(&a.id).await.unwrap();
    let again = ingestor
        .ingest_document(&doc("e", &long_article("billing")))
        .await
        .unwrap();
    assert!(
        again.duplicates.is_empty() && again.documents == 1,
        "with the original gone, the copy is accepted"
    );
}

// ------------------------------------------------------------------- enrichment

fn context_gold() -> Vec<GoldQuery> {
    vec![
        GoldQuery::new(
            "ACME revenue growth",
            vec![Judgment::TextContains("grew 3%".into())],
        ),
        GoldQuery::new(
            "Globex revenue growth",
            vec![Judgment::TextContains("grew 7%".into())],
        ),
        GoldQuery::new(
            "Initech revenue growth",
            vec![Judgment::TextContains("grew 12%".into())],
        ),
    ]
}

async fn build_reports(with_context: bool) -> (Arc<dyn Retriever>, Arc<ScriptedLlm>) {
    let embedder = Arc::new(HashEmbedder::new(128));
    let store = Arc::new(InMemoryVectorStore::new());
    let index = Arc::new(Bm25Index::default());
    let llm = ScriptedLlm::new();
    let mut ingestor = Ingestor::new(embedder.clone(), store.clone(), small_chunker(12))
        .keyword_index(index.clone());
    if with_context {
        let enricher = LlmEnricher::new(llm.clone(), {
            let mut v = EnrichOptions::default();
            v.context = true;
            v
        });
        ingestor = ingestor.enrich(EnrichmentPipeline::new().with(Arc::new(enricher)));
    }
    let docs = vec![
        report("ACME", 3),
        report("Globex", 7),
        report("Initech", 12),
    ];
    assert!(ingestor.ingest_documents(docs).await.is_success());

    let vector: Arc<dyn Retriever> = Arc::new(VectorRetriever::new(embedder, store));
    let keyword: Arc<dyn Retriever> = Arc::new(KeywordRetriever::new(index));
    (Arc::new(HybridRetriever::rrf(vec![vector, keyword])), llm)
}

#[tokio::test]
async fn contextual_enrichment_measurably_improves_retrieval_of_chunks_that_omit_their_subject() {
    let (plain, _) = build_reports(false).await;
    let (enriched, llm) = build_reports(true).await;

    let before = evaluate(&*plain, &context_gold(), 1).await.unwrap();
    let after = evaluate(&*enriched, &context_gold(), 1).await.unwrap();
    println!(
        "without context: recall@1 {:.2}  mrr {:.2}",
        before.mean.recall, before.mean.mrr
    );
    println!(
        "with context:    recall@1 {:.2}  mrr {:.2}",
        after.mean.recall, after.mean.mrr
    );

    assert!(llm.calls() > 0);
    assert_eq!(
        after.mean.recall, 1.0,
        "every revenue chunk is found at rank 1 once it names its company"
    );
    assert!(
        after.mean.recall >= before.mean.recall + 0.3,
        "the three revenue sentences are indistinguishable without context (before: {})",
        before.mean.recall
    );
}

#[tokio::test]
async fn cited_text_stays_faithful_to_the_source_when_context_is_added() {
    let embedder = Arc::new(HashEmbedder::default());
    let store = Arc::new(InMemoryVectorStore::new());
    let llm = ScriptedLlm::new();
    let enricher = LlmEnricher::new(llm, {
        let mut v = EnrichOptions::default();
        v.context = true;
        v
    });
    let ingestor = Ingestor::new(embedder.clone(), store.clone(), small_chunker(12))
        .enrich(EnrichmentPipeline::new().with(Arc::new(enricher)));
    let d = report("ACME", 3);
    ingestor.ingest_document(&d).await.unwrap();

    let hits = VectorRetriever::new(embedder, store)
        .retrieve(&Query::new("ACME revenue growth").top_k(5))
        .await
        .unwrap();
    for h in &hits {
        assert_eq!(
            &d.content[h.chunk.span.start..h.chunk.span.end],
            h.chunk.text,
            "spans and shown text never include the generated context"
        );
        assert!(
            h.chunk.metadata["context"]
                .as_str()
                .unwrap()
                .starts_with("Excerpt from: ACME Corp")
        );
    }
}

#[tokio::test]
async fn entities_become_filterable_metadata() {
    let embedder = Arc::new(HashEmbedder::default());
    let store = Arc::new(InMemoryVectorStore::new());
    let enricher = LlmEnricher::new(ScriptedLlm::new(), {
        let mut v = EnrichOptions::default();
        v.entities = true;
        v.document_summary = true;
        v
    });
    let ingestor = Ingestor::new(embedder.clone(), store.clone(), small_chunker(30))
        .enrich(EnrichmentPipeline::new().with(Arc::new(enricher)));
    ingestor
        .ingest_documents(vec![
            doc("a", "Rust was created at Mozilla by Graydon."),
            doc("b", "Tokio is maintained by Carl and friends."),
        ])
        .await;

    let retriever = VectorRetriever::new(embedder, store);
    let only_rust = retriever
        .retrieve(
            &Query::new("who made it")
                .top_k(5)
                .filter(Filter::eq("entities", "Mozilla")),
        )
        .await
        .unwrap();
    assert_eq!(only_rust.len(), 1);
    assert_eq!(only_rust[0].chunk.source.uri, "a");
    assert_eq!(
        only_rust[0].chunk.metadata["doc_title"], "A report",
        "document-level metadata reaches every chunk"
    );
    assert!(only_rust[0].chunk.metadata["entity_types"][0]["name"].is_string());
}

#[tokio::test]
async fn enrichment_results_are_cached_so_reingesting_costs_no_model_calls() {
    let llm = ScriptedLlm::new();
    let cache: Arc<dyn EnrichmentCache> = Arc::new(MemoryEnrichmentCache::new(1000));
    let make = |store: Arc<InMemoryVectorStore>| {
        let enricher = LlmEnricher::new(llm.clone(), {
            let mut v = EnrichOptions::default();
            v.entities = true;
            v
        });
        Ingestor::new(Arc::new(HashEmbedder::default()), store, small_chunker(12)).enrich(
            EnrichmentPipeline::new()
                .with(Arc::new(enricher))
                .cache(cache.clone()),
        )
    };
    let docs = vec![report("ACME", 3), report("Globex", 7)];

    let first = make(Arc::new(InMemoryVectorStore::new()))
        .ingest_documents(docs.clone())
        .await;
    let calls = llm.calls();
    assert!(calls >= 4 && first.enrichment_cache_hits == 0);

    // a new store forces re-embedding, but enrichment must come from the cache
    let second = make(Arc::new(InMemoryVectorStore::new()))
        .ingest_documents(docs)
        .await;
    assert_eq!(llm.calls(), calls);
    assert_eq!(second.enrichment_cache_hits, calls);
    assert_eq!(second.chunks_enriched, first.chunks_enriched);
}

#[tokio::test]
async fn enrichment_failures_fail_the_document_unless_tolerated() {
    let docs = || {
        vec![
            doc("good", "Plain content about Rust."),
            doc("bad", "This one is POISON for the model."),
        ]
    };
    let opts = {
        let mut v = EnrichOptions::default();
        v.entities = true;
        v
    };

    let store = Arc::new(InMemoryVectorStore::new());
    let strict = Ingestor::new(
        Arc::new(HashEmbedder::default()),
        store.clone(),
        small_chunker(30),
    )
    .enrich(EnrichmentPipeline::new().with(Arc::new(LlmEnricher::new(
        ScriptedLlm::poisoned("POISON"),
        opts,
    ))))
    .ingest_documents(docs())
    .await;
    assert_eq!(strict.failures.len(), 1);
    assert_eq!(strict.failures[0].target, "bad");
    assert_eq!(
        store.count().await.unwrap(),
        1,
        "nothing half-enriched was stored for `bad`"
    );

    let store = Arc::new(InMemoryVectorStore::new());
    let tolerant = Ingestor::new(
        Arc::new(HashEmbedder::default()),
        store.clone(),
        small_chunker(30),
    )
    .enrich(
        EnrichmentPipeline::new()
            .with(Arc::new(LlmEnricher::new(
                ScriptedLlm::poisoned("POISON"),
                opts,
            )))
            .tolerate_failures(true),
    )
    .ingest_documents(docs())
    .await;
    assert!(tolerant.is_success());
    assert_eq!(tolerant.enrichment_failures.len(), 1);
    assert_eq!(store.count().await.unwrap(), 2);
}

#[tokio::test]
async fn adding_enrichment_later_reaches_the_keyword_index_but_the_vector_store_needs_force() {
    let embedder = Arc::new(HashEmbedder::default());
    let store = Arc::new(InMemoryVectorStore::new());
    let index = Arc::new(Bm25Index::default());
    let plain = Ingestor::new(embedder.clone(), store.clone(), small_chunker(12))
        .keyword_index(index.clone());
    plain.ingest_documents(vec![report("ACME", 3)]).await;
    assert!(
        index
            .search("ACME", 10, None)
            .await
            .unwrap()
            .iter()
            .all(|h| h.chunk.text.contains("ACME")),
        "only the title chunk names ACME"
    );

    let ctx = || {
        EnrichmentPipeline::new().with(Arc::new(LlmEnricher::new(ScriptedLlm::new(), {
            let mut v = EnrichOptions::default();
            v.context = true;
            v
        })))
    };
    let enriched = Ingestor::new(embedder.clone(), store.clone(), small_chunker(12))
        .keyword_index(index.clone())
        .enrich(ctx());
    let r = enriched.ingest_documents(vec![report("ACME", 3)]).await;
    assert_eq!(r.chunks_added, 0, "stored chunks are not re-embedded");
    assert!(
        index.search("ACME", 10, None).await.unwrap().len() >= 2,
        "the keyword index is rebuilt with context every run"
    );
    let stored = VectorRetriever::new(embedder.clone(), store.clone())
        .retrieve(&Query::new("revenue").top_k(5))
        .await
        .unwrap();
    assert!(
        stored
            .iter()
            .all(|h| h.chunk.metadata.get("context").is_none())
    );

    let forced = Ingestor::new(embedder.clone(), store.clone(), small_chunker(12))
        .keyword_index(index)
        .enrich(ctx())
        .force(true);
    forced.ingest_documents(vec![report("ACME", 3)]).await;
    let stored = VectorRetriever::new(embedder, store)
        .retrieve(&Query::new("revenue").top_k(5))
        .await
        .unwrap();
    assert!(
        stored
            .iter()
            .all(|h| h.chunk.metadata.get("context").is_some()),
        "force re-embeds with the enriched text"
    );
}

// -------------------------------------------------------------- collection router

#[tokio::test]
async fn collections_use_different_embedding_models_and_are_searched_together() {
    let code_store = Arc::new(InMemoryVectorStore::new());
    let text_store = Arc::new(InMemoryVectorStore::new());
    let router = CollectionRouter::new()
        .collection(
            Collection::vector(
                "code",
                DocMatcher::extensions(["rs", "py"]),
                Arc::new(HashEmbedder::new(64)),
                code_store.clone(),
            )
            .unwrap(),
        )
        .collection(
            Collection::vector(
                "docs",
                DocMatcher::Any,
                Arc::new(HashEmbedder::new(256)),
                text_store.clone(),
            )
            .unwrap(),
        );
    assert_eq!(router.names(), ["code", "docs"]);

    let code = doc(
        "src/billing.py",
        "def calculate_invoice_total(items): return sum(items)",
    )
    .metadata("extension", "py");
    let prose = doc(
        "handbook.md",
        "Invoices are calculated at the end of each month by the billing team.",
    );
    let report = router
        .ingest(&ruxiq_rag::loader::MemoryLoader::new(vec![code, prose]))
        .await;
    assert!(report.is_success(), "{:?}", report.failures);

    assert_eq!(code_store.count().await.unwrap(), 1);
    assert_eq!(text_store.count().await.unwrap(), 1);

    let hits = router
        .retriever()
        .retrieve(&Query::new("calculate invoice total").top_k(5))
        .await
        .unwrap();
    let uris: Vec<_> = hits.iter().map(|h| h.chunk.source.uri.as_str()).collect();
    assert!(
        uris.contains(&"src/billing.py") && uris.contains(&"handbook.md"),
        "{uris:?}"
    );
    assert!(hits.iter().all(|h| h.retriever == "hybrid"));
}

#[tokio::test]
async fn a_document_that_changes_type_moves_collections_and_unroutable_documents_are_rejected() {
    let a = Arc::new(InMemoryVectorStore::new());
    let b = Arc::new(InMemoryVectorStore::new());
    let router = CollectionRouter::new()
        .collection(
            Collection::vector(
                "markdown",
                DocMatcher::MimePrefix("text/markdown".into()),
                Arc::new(HashEmbedder::default()),
                a.clone(),
            )
            .unwrap(),
        )
        .collection(
            Collection::vector(
                "plain",
                DocMatcher::Kind(SourceKind::Memory),
                Arc::new(HashEmbedder::new(32)),
                b.clone(),
            )
            .unwrap(),
        );

    router
        .ingest_document(&doc("note", "some text").mime("text/markdown"))
        .await
        .unwrap();
    assert_eq!((a.count().await.unwrap(), b.count().await.unwrap()), (1, 0));
    router
        .ingest_document(&doc("note", "some text").mime("text/plain"))
        .await
        .unwrap();
    assert_eq!(
        (a.count().await.unwrap(), b.count().await.unwrap()),
        (0, 1),
        "no stale copy is left behind"
    );

    let strict = CollectionRouter::new().collection(
        Collection::vector(
            "md-only",
            DocMatcher::MimePrefix("text/markdown".into()),
            Arc::new(HashEmbedder::default()),
            Arc::new(InMemoryVectorStore::new()),
        )
        .unwrap(),
    );
    assert!(matches!(
        strict.ingest_document(&doc("x", "y")).await,
        Err(RagError::InvalidInput(_))
    ));
    let report = strict
        .ingest(&ruxiq_rag::loader::MemoryLoader::new(vec![doc("x", "y")]))
        .await;
    assert_eq!(report.failures.len(), 1);

    let id = doc("note", "").id;
    assert_eq!(router.remove_document(&id).await.unwrap(), 1);
}

#[test]
fn matchers_cover_their_conditions() {
    let d = doc("a", "x")
        .mime("text/markdown")
        .metadata("extension", "RS");
    assert!(DocMatcher::Any.matches(&d));
    assert!(DocMatcher::MimePrefix("text/".into()).matches(&d));
    assert!(!DocMatcher::MimePrefix("image/".into()).matches(&d));
    assert!(
        DocMatcher::extensions(["rs"]).matches(&d),
        "extensions compare case-insensitively"
    );
    assert!(!DocMatcher::extensions(["py"]).matches(&d));
    assert!(DocMatcher::Kind(SourceKind::Memory).matches(&d));
    assert!(DocMatcher::custom(|d| d.content == "x").matches(&d));
}

// ------------------------------------------------------------ knowledge base wiring

#[tokio::test]
async fn the_knowledge_base_exposes_enrichment_and_dedup() {
    let kb = ruxiq_rag::KnowledgeBase::new(
        Arc::new(HashEmbedder::default()),
        Arc::new(InMemoryVectorStore::new()),
    )
    .unwrap()
    .with_dedup(Arc::new(MinHashDedup::new(0.9)))
    .with_enrichment(EnrichmentPipeline::new().with(Arc::new(LlmEnricher::new(
        ScriptedLlm::new(),
        {
            let mut v = EnrichOptions::default();
            v.entities = true;
            v
        },
    ))));
    let article = format!("ACME Corp {}", long_article("billing"));
    let report = kb
        .ingest_documents(vec![doc("a", &article), doc("copy", &article)])
        .await;
    assert_eq!((report.documents, report.duplicates.len()), (1, 1));
    assert!(report.chunks_enriched >= 1);
}

#[tokio::test]
async fn copies_ingested_at_the_same_time_are_still_caught() {
    let text = "Expense reports must be filed within thirty days of the trip, with every receipt attached, or the claim is returned to the employee for completion.";
    let docs: Vec<Document> = (0..16).map(|i| doc(&format!("copy-{i}"), text)).collect();
    let ingestor = Ingestor::new(
        Arc::new(HashEmbedder::new(64)),
        Arc::new(InMemoryVectorStore::new()),
        small_chunker(200),
    )
    .dedup(Arc::new(MinHashDedup::new(0.9)))
    .concurrency(8);
    let report = ingestor.ingest_documents(docs).await;
    assert!(report.is_success(), "{:?}", report.failures);
    assert_eq!(report.documents, 1, "{report:?}");
    assert_eq!(report.duplicates.len(), 15);
}
