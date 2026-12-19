use std::sync::Arc;

use ruxiq_models::embedding::EmbeddingModel;
use ruxiq_rag::chunk::RecursiveChunker;
use ruxiq_rag::loader::{FileSystemLoader, MemoryLoader};
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_rag::tokenizer::WhitespaceTokenizer;
use ruxiq_rag::{
    ContextBuilder, Filter, InMemoryVectorStore, Ingestor, KnowledgeBase, Query, RagError,
    VectorStore,
};
use ruxiq_testkit::HashEmbedder;
use serde_json::json;

fn kb() -> (KnowledgeBase, Arc<HashEmbedder>, Arc<InMemoryVectorStore>) {
    let embedder = Arc::new(HashEmbedder::default());
    let store = Arc::new(InMemoryVectorStore::new());
    let kb = KnowledgeBase::new(embedder.clone(), store.clone()).unwrap();
    (kb, embedder, store)
}

fn mem_doc(uri: &str, text: &str) -> Document {
    Document::new(Source::new(SourceKind::Memory, uri), text)
}

fn write_corpus(dir: &std::path::Path) {
    std::fs::write(
        dir.join("rust.md"),
        "# Rust\n\nRust is a systems language with ownership and borrowing.\n\n## Async\n\nTokio is an async runtime for Rust programs.\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("cooking.txt"),
        "Banana bread needs ripe bananas, flour, sugar and butter. Bake for an hour.",
    )
    .unwrap();
    std::fs::write(
        dir.join("space.txt"),
        "The Voyager probes left the solar system carrying golden records.",
    )
    .unwrap();
}

#[tokio::test]
async fn ingest_directory_then_answer_with_citations() {
    let dir = tempfile::tempdir().unwrap();
    write_corpus(dir.path());
    let (kb, _, store) = kb();

    let report = kb.ingest_dir(dir.path()).await;
    assert!(report.is_success(), "{:?}", report.failures);
    assert_eq!(report.documents, 3);
    assert_eq!(store.count().await.unwrap(), report.chunks_added);

    let ctx = kb
        .context(&Query::new("how do I bake banana bread").top_k(2))
        .await
        .unwrap();
    assert!(ctx.hits[0].chunk.source.uri.ends_with("cooking.txt"));
    assert!(ctx.text.starts_with("[1] "));
    assert_eq!(ctx.citations[0].chunk_id, ctx.hits[0].chunk.id);

    let hits = kb
        .search(&Query::new("tokio async runtime").top_k(1))
        .await
        .unwrap();
    assert_eq!(hits[0].chunk.metadata["section_path"], "Rust > Async");
    assert_eq!(hits[0].rank, 1);
    assert_eq!(hits[0].provenance().retrieved_by, "vector");
}

#[tokio::test]
async fn reingesting_unchanged_content_embeds_nothing() {
    let dir = tempfile::tempdir().unwrap();
    write_corpus(dir.path());
    let (kb, embedder, _) = kb();

    let first = kb.ingest_dir(dir.path()).await;
    let embedded = embedder.texts_embedded();
    let second = kb.ingest_dir(dir.path()).await;

    assert_eq!(second.chunks_added, 0);
    assert_eq!(second.chunks_removed, 0);
    assert_eq!(second.chunks_unchanged, first.chunks_added);
    assert_eq!(embedder.texts_embedded(), embedded);
}

#[tokio::test]
async fn editing_a_document_only_reembeds_what_changed() {
    let embedder = Arc::new(HashEmbedder::default());
    let store = Arc::new(InMemoryVectorStore::new());
    let chunker = Arc::new(
        RecursiveChunker::new(5, 0)
            .unwrap()
            .with_tokenizer(Arc::new(WhitespaceTokenizer)),
    );
    let ingestor = Ingestor::new(embedder.clone(), store.clone(), chunker);

    let v1 = "alpha one two three\n\nbeta four five six\n\ngamma seven eight nine";
    ingestor.ingest_documents(vec![mem_doc("doc", v1)]).await;
    assert_eq!(store.count().await.unwrap(), 3);
    let before = embedder.texts_embedded();

    let v2 = "alpha one two three\n\nbeta CHANGED five six\n\ngamma seven eight nine";
    let report = ingestor.ingest_documents(vec![mem_doc("doc", v2)]).await;

    assert_eq!(
        (
            report.chunks_added,
            report.chunks_unchanged,
            report.chunks_removed
        ),
        (1, 2, 1)
    );
    assert_eq!(embedder.texts_embedded() - before, 1);
    assert_eq!(store.count().await.unwrap(), 3);

    let kb_hits = ruxiq_rag::VectorRetriever::new(embedder, store)
        .retrieve(&Query::new("beta CHANGED").top_k(1))
        .await
        .unwrap();
    assert!(kb_hits[0].chunk.text.contains("CHANGED"));
}

use ruxiq_rag::Retriever;

#[tokio::test]
async fn force_reembeds_everything() {
    let embedder = Arc::new(HashEmbedder::default());
    let store = Arc::new(InMemoryVectorStore::new());
    let ingestor = Ingestor::with_defaults(embedder.clone(), store.clone()).unwrap();
    ingestor
        .ingest_documents(vec![mem_doc("d", "some text here")])
        .await;
    let before = embedder.texts_embedded();

    let forced = Ingestor::with_defaults(embedder.clone(), store.clone())
        .unwrap()
        .force(true);
    let report = forced
        .ingest_documents(vec![mem_doc("d", "some text here")])
        .await;
    assert_eq!(report.chunks_added, 1);
    assert_eq!(embedder.texts_embedded() - before, 1);
    assert_eq!(store.count().await.unwrap(), 1);
}

#[tokio::test]
async fn metadata_filter_and_min_score_narrow_results() {
    let (kb, _, _) = kb();
    kb.ingest_documents(vec![
        mem_doc("en", "the cat sat on the mat")
            .metadata("lang", "en")
            .metadata("tenant", "a"),
        mem_doc("fr", "le chat est sur le tapis")
            .metadata("lang", "fr")
            .metadata("tenant", "b"),
    ])
    .await;

    let q = Query::new("the cat sat on the mat").top_k(10);
    assert_eq!(kb.search(&q).await.unwrap().len(), 2);

    let only_b = kb
        .search(&q.clone().filter(Filter::eq("tenant", "b")))
        .await
        .unwrap();
    assert_eq!(only_b.len(), 1);
    assert_eq!(only_b[0].chunk.metadata["lang"], "fr");

    let strict = kb.search(&q.min_score(0.99)).await.unwrap();
    assert_eq!(strict.len(), 1);
    assert_eq!(strict[0].chunk.metadata["lang"], "en");
}

#[tokio::test]
async fn removing_a_document_removes_its_chunks() {
    let (kb, _, store) = kb();
    let doc = mem_doc("gone", "temporary knowledge");
    let id = doc.id.clone();
    kb.ingest_documents(vec![doc, mem_doc("stay", "permanent knowledge")])
        .await;
    assert_eq!(kb.remove_document(&id).await.unwrap(), 1);
    assert_eq!(store.count().await.unwrap(), 1);
    assert!(store.chunk_ids(&id).await.unwrap().is_empty());
}

#[tokio::test]
async fn bad_files_are_reported_but_do_not_stop_ingestion() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("ok.txt"), "good content").unwrap();
    std::fs::write(dir.path().join("bad.txt"), [0xff, 0xfe]).unwrap();
    let (kb, _, store) = kb();

    let report = kb.ingest(&FileSystemLoader::new(dir.path())).await;
    assert_eq!(report.documents, 1);
    assert_eq!(report.failures.len(), 1);
    assert!(report.failures[0].error.contains("UTF-8"));
    assert_eq!(store.count().await.unwrap(), 1);
}

#[tokio::test]
async fn embedding_model_change_is_rejected_not_silently_mixed() {
    struct Other(HashEmbedder);
    #[async_trait::async_trait]
    impl EmbeddingModel for Other {
        fn model(&self) -> &str {
            "other-model"
        }
        async fn batch_embed(
            &self,
            t: &[String],
        ) -> Result<Vec<Vec<f32>>, ruxiq_models::error::ModelError> {
            self.0.batch_embed(t).await
        }
    }

    let store = Arc::new(InMemoryVectorStore::new());
    KnowledgeBase::new(Arc::new(HashEmbedder::default()), store.clone())
        .unwrap()
        .ingest_documents(vec![mem_doc("a", "first")])
        .await;

    let report = KnowledgeBase::new(Arc::new(Other(HashEmbedder::default())), store)
        .unwrap()
        .ingest_documents(vec![mem_doc("b", "second")])
        .await;
    assert_eq!(report.failures.len(), 1);
    assert!(report.failures[0].error.contains("model mismatch"));
}

#[tokio::test]
async fn many_documents_ingest_concurrently_and_completely() {
    let embedder = Arc::new(HashEmbedder::default());
    let store = Arc::new(InMemoryVectorStore::new());
    let ingestor = Ingestor::with_defaults(embedder, store.clone())
        .unwrap()
        .concurrency(8)
        .batch_size(3);
    let docs: Vec<_> = (0..50)
        .map(|i| {
            mem_doc(
                &format!("d{i}"),
                &format!("document number {i} about topic{i}"),
            )
        })
        .collect();
    let report = ingestor.ingest(&MemoryLoader::new(docs)).await;
    assert_eq!(report.documents, 50);
    assert!(report.is_success());
    assert_eq!(store.count().await.unwrap(), 50);
}

#[tokio::test]
async fn empty_query_is_an_error() {
    let (kb, _, _) = kb();
    assert!(matches!(
        kb.search(&Query::new("  ")).await,
        Err(RagError::InvalidInput(_))
    ));
}

#[tokio::test]
async fn tool_definition_and_call_round_trip() {
    let (kb, _, _) = kb();
    kb.ingest_documents(vec![
        mem_doc(
            "tenant-a-doc",
            "refund policy allows returns within thirty days",
        )
        .metadata("tenant", "a"),
        mem_doc(
            "tenant-b-doc",
            "refund policy for enterprise customers is sixty days",
        )
        .metadata("tenant", "b"),
    ])
    .await;
    let tool = kb
        .tool("search_docs", "Search the company knowledge base")
        .scoped_to(Filter::eq("tenant", "a"));

    let def = tool.definition();
    assert_eq!(def.name, "search_docs");
    assert_eq!(def.parameters["required"], json!(["query"]));

    let out = tool
        .call(&json!({ "query": "refund policy", "top_k": 99 }))
        .await
        .unwrap();
    assert!(out.contains("thirty days"));
    assert!(
        !out.contains("sixty days"),
        "scope filter must not be bypassable"
    );

    assert!(matches!(
        tool.call(&json!({})).await,
        Err(RagError::InvalidInput(_))
    ));
    assert!(matches!(
        tool.call(&json!({ "query": " " })).await,
        Err(RagError::InvalidInput(_))
    ));
}

#[tokio::test]
async fn tool_reports_when_nothing_matches() {
    let (kb, _, _) = kb();
    let tool = kb.tool("t", "d");
    assert_eq!(
        tool.call(&json!({ "query": "anything" })).await.unwrap(),
        "No relevant passages found."
    );
}

#[tokio::test]
async fn custom_context_budget_limits_output() {
    let (kb, _, _) = kb();
    kb.ingest_documents(
        (0..10)
            .map(|i| {
                mem_doc(
                    &format!("d{i}"),
                    &format!("shared topic words {i} {}", "filler ".repeat(40)),
                )
            })
            .collect(),
    )
    .await;
    let small = kb
        .context(&Query::new("shared topic words").top_k(10))
        .await
        .unwrap();
    let kb2 = kb.with_context_builder(ContextBuilder::new(60));
    let tiny = kb2
        .context(&Query::new("shared topic words").top_k(10))
        .await
        .unwrap();
    assert!(tiny.token_count <= 60 + 3);
    assert!(tiny.hits.len() < small.hits.len());
}
