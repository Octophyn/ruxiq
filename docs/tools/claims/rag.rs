//! Claims made by modules/rag.md.
use std::sync::Arc;

use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_models::embedding::EmbeddingModel;
use ruxiq_rag::answer::RagAnswerer;
use ruxiq_rag::chunk::{Chunker, MarkdownChunker, RecursiveChunker};
use ruxiq_rag::dedup::MinHashDedup;
use ruxiq_rag::loader::{MemoryLoader, SourceScope};
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_rag::security::PatternRedactor;
use ruxiq_testkit::HashEmbedder;
use ruxiq_rag::*;
use serde_json::json;

fn doc(uri: &str, text: &str) -> Document {
    Document::new(Source::new(SourceKind::Memory, uri), text)
}
fn kb() -> (KnowledgeBase, Arc<InMemoryVectorStore>) {
    let store = Arc::new(InMemoryVectorStore::new());
    (KnowledgeBase::new(Arc::new(HashEmbedder::new(256)), store.clone()).unwrap(), store)
}

#[test]
fn chunker_constructors_validate() {
    assert!(RecursiveChunker::new(0, 0).is_err());
    assert!(RecursiveChunker::new(100, 100).is_err(), "overlap must be smaller than max_tokens");
    assert!(RecursiveChunker::new(100, 10).is_ok());
    assert!(MarkdownChunker::new(0, 0).is_err());
}

#[tokio::test]
async fn markdown_chunks_record_the_section_path_and_spans_index_the_document() {
    let d = doc("guide", "# Guide\n\nIntro text.\n\n## Install\n\nRun the installer.\n");
    let chunks = MarkdownChunker::new(200, 0).unwrap().chunk(&d).await.unwrap();
    let install = chunks.iter().find(|c| c.text.contains("installer")).unwrap();
    assert_eq!(install.metadata["section_path"], "Guide > Install");
    assert_eq!(&d.content[install.span.start..install.span.end], install.text, "spans are byte ranges into the document");
}

#[tokio::test]
async fn ingestion_is_incremental_and_reports_what_it_did() {
    let (kb, store) = kb();
    let r1 = kb.ingest_documents(vec![doc("a", "Rust is a systems language."), doc("b", "Bananas are yellow fruit.")]).await;
    assert!(r1.is_success());
    assert_eq!((r1.documents, r1.chunks_added, r1.chunks_unchanged), (2, 2, 0));
    let r2 = kb.ingest_documents(vec![doc("a", "Rust is a systems language."), doc("b", "Bananas are yellow fruit.")]).await;
    assert_eq!((r2.chunks_added, r2.chunks_unchanged), (0, 2), "re-ingesting unchanged content embeds nothing");
    let r3 = kb.ingest_documents(vec![doc("a", "Rust is a memory safe systems language.")]).await;
    assert_eq!((r3.chunks_added, r3.chunks_removed), (1, 1), "an edited document replaces what changed");
    assert_eq!(store.count().await.unwrap(), 2);
    let id = Source::new(SourceKind::Memory, "b").id();
    assert_eq!(kb.remove_document(&id).await.unwrap(), 1);
    assert_eq!(store.count().await.unwrap(), 1);
}

#[tokio::test]
async fn sync_removes_vanished_documents_but_not_on_an_empty_source() {
    let (kb, store) = kb();
    let scope = || SourceScope::prefix(SourceKind::Memory, "wiki/");
    let loader = |docs: Vec<Document>| MemoryLoader::new(docs).scoped(scope());
    kb.sync(&loader(vec![doc("wiki/a", "alpha page"), doc("wiki/b", "beta page"), doc("other/c", "outside scope")])).await.unwrap();
    assert_eq!(store.count().await.unwrap(), 3);
    let report = kb.sync(&loader(vec![doc("wiki/a", "alpha page")])).await.unwrap();
    assert_eq!(report.removed.len(), 1, "wiki/b vanished; other/c is outside the loader's scope and untouched");
    assert_eq!(store.count().await.unwrap(), 2);
    let empty = kb.sync(&loader(vec![])).await.unwrap();
    assert!(empty.removed.is_empty() && empty.removals_skipped.is_some(), "an empty source is treated as an outage: {empty:?}");
    assert_eq!(store.count().await.unwrap(), 2);
    // a loader without a scope cannot be synced
    assert!(kb.sync(&MemoryLoader::new(vec![doc("x", "y")])).await.is_err());
}

#[tokio::test]
async fn dedup_and_redaction_during_ingestion() {
    let (kb, store) = kb();
    let kb = kb.with_dedup(Arc::new(MinHashDedup::new(0.9))).with_redactor(Arc::new(PatternRedactor::pii()));
    let text = "The quarterly report shows revenue growth across all regions with strong performance in the northern markets and steady results elsewhere in the portfolio this year";
    let r = kb.ingest_documents(vec![doc("one", text), doc("two", text)]).await;
    assert_eq!(r.duplicates.len(), 1, "the second copy is skipped: {r:?}");
    assert_eq!(store.count().await.unwrap(), 1);
    let r = kb.ingest_documents(vec![doc("pii", "Contact bob@example.com or call 415-555-0134 about the unique launch plan")]).await;
    assert!(r.redactions >= 1, "{r:?}");
    let hits = kb.search(&Query::new("contact about the launch plan")).await.unwrap();
    assert!(hits.iter().all(|h| !h.chunk.text.contains("bob@example.com")), "redacted before chunking and indexing");
}

#[tokio::test]
async fn retrieval_results_filters_and_scores() {
    let (kb, _) = kb();
    kb.ingest_documents(vec![
        doc("rust", "Rust ownership and borrowing keep memory safe").metadata("team", "lang").metadata("year", 2024),
        doc("cook", "Banana bread needs ripe bananas and butter").metadata("team", "food").metadata("year", 2020),
    ]).await;
    let hits = kb.search(&Query::new("ownership borrowing memory").top_k(5)).await.unwrap();
    assert_eq!(hits[0].chunk.source.uri, "rust");
    assert_eq!(hits[0].rank, 1);
    assert_eq!(hits[0].provenance().retrieved_by, "vector");
    let only_food = kb.search(&Query::new("anything").filter(Filter::eq("team", "food"))).await.unwrap();
    assert!(only_food.iter().all(|h| h.chunk.source.uri == "cook"));
    let recent = kb.search(&Query::new("bananas memory").filter(Filter::Gte("year".into(), 2023.0))).await.unwrap();
    assert!(recent.iter().all(|h| h.chunk.source.uri == "rust"));
    let strict = kb.search(&Query::new("ownership borrowing memory").min_score(0.999)).await.unwrap();
    assert!(strict.len() < hits.len() || strict.is_empty() || strict[0].score >= 0.999);
    let ctx = kb.context(&Query::new("ownership borrowing memory").top_k(1)).await.unwrap();
    assert!(ctx.text.starts_with("[1] "));
    assert_eq!(ctx.citations[0].index, 1);
    assert_eq!(ctx.citations[0].source_uri, "rust");
}

#[tokio::test]
async fn access_control_is_enforced_and_missing_context_is_an_error() {
    let (kb, _) = kb();
    let kb = kb.with_tenant("acme").with_access_control();
    kb.ingest_documents(vec![
        doc("hr/salaries", "Salary bands for 2025 are confidential").metadata("acl", vec!["group:hr"]),
        doc("wiki/lunch", "Lunch is at noon in the canteen").metadata("acl", vec!["*"]),
    ]).await;
    let alice = AccessContext::new("acme").principal("user:alice").principal("group:eng");
    let hits = kb.search(&Query::new("salary bands lunch").access(alice.clone())).await.unwrap();
    assert!(hits.iter().any(|h| h.chunk.source.uri == "wiki/lunch"));
    assert!(hits.iter().all(|h| h.chunk.source.uri != "hr/salaries"));
    let hr = AccessContext::new("acme").principal("group:hr");
    assert!(kb.search(&Query::new("salary bands").access(hr)).await.unwrap().iter().any(|h| h.chunk.source.uri == "hr/salaries"));
    let other_tenant = AccessContext::new("evil").principal("group:hr");
    assert!(kb.search(&Query::new("salary bands lunch").access(other_tenant)).await.unwrap().is_empty());
    let err = kb.search(&Query::new("salary")).await.unwrap_err();
    assert!(matches!(err, RagError::AccessDenied(_)), "a query without an AccessContext is an error: {err}");
}

#[tokio::test]
async fn answers_cite_and_do_not_call_the_model_without_context() {
    let (kb, _) = kb();
    kb.ingest_documents(vec![doc("policy", "Refunds are issued within 14 days.")]).await;
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("Refunds take 14 days [1]. Also see [7].")]));
    let a = RagAnswerer::new(llm.clone(), kb.retriever()).top_k(3);
    let ans = a.answer("How long do refunds take?", &[]).await.unwrap();
    assert!(ans.grounded);
    assert_eq!(ans.cited.len(), 1);
    assert_eq!(ans.invalid_citations, vec![7], "citations that match no passage are reported");
    let (empty_kb, _) = self::kb();
    let llm2 = Arc::new(ScriptedLlm::new(vec![Reply::text("should not be used")]));
    let none = RagAnswerer::new(llm2.clone(), empty_kb.retriever()).answer("anything?", &[]).await.unwrap();
    assert!(!none.grounded);
    assert_eq!(llm2.calls(), 0, "no passages: the model is not called");
}

#[tokio::test]
async fn embedder_mismatch_is_rejected_by_persistent_stores() {
    let path = std::env::temp_dir().join(format!("kb-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let store = Arc::new(ruxiq_rag::store::SqliteVectorStore::open(&path).unwrap());
    let kb = KnowledgeBase::new(Arc::new(HashEmbedder::new(64)), store.clone()).unwrap();
    assert!(kb.ingest_documents(vec![doc("a", "some text")]).await.is_success());
    let other = KnowledgeBase::new(Arc::new(HashEmbedder::new(128)), store.clone()).unwrap();
    let r = other.ingest_documents(vec![doc("b", "other text")]).await;
    assert!(!r.is_success(), "a different embedding dimension must be refused");
    let err = verify_embedder(store.as_ref(), &HashEmbedder::new(128)).await.unwrap_err();
    assert!(matches!(err, RagError::DimensionMismatch { .. } | RagError::ModelMismatch { .. }), "{err}");
    let _ = EmbeddingModel::model(&HashEmbedder::new(1));
    let _ = json!(null);
}
