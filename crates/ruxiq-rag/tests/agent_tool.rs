#![cfg(feature = "agent-tool")]

use std::sync::Arc;

use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_rag::{Filter, InMemoryVectorStore, KnowledgeBase};
use ruxiq_testkit::HashEmbedder;
use ruxiq_tools::{ToolContext, ToolError, ToolRegistry};
use serde_json::json;

async fn registry() -> ToolRegistry {
    let kb = KnowledgeBase::new(
        Arc::new(HashEmbedder::default()),
        Arc::new(InMemoryVectorStore::new()),
    )
    .unwrap();
    kb.ingest_documents(vec![
        Document::new(
            Source::new(SourceKind::Memory, "a"),
            "refund policy allows returns within thirty days",
        )
        .metadata("tenant", "a"),
        Document::new(
            Source::new(SourceKind::Memory, "b"),
            "refund policy for enterprise is sixty days",
        )
        .metadata("tenant", "b"),
    ])
    .await;
    let tool = kb
        .tool("search_docs", "Search the knowledge base")
        .scoped_to(Filter::eq("tenant", "a"))
        .into_agent_tool();
    let reg = ToolRegistry::default();
    reg.register(Arc::new(tool)).unwrap();
    reg
}

#[tokio::test]
async fn retriever_runs_through_the_registry() {
    let reg = registry().await;
    let run = reg
        .execute(
            "search_docs",
            json!({"query": "refund policy"}),
            &ToolContext::default(),
        )
        .await
        .unwrap();
    assert!(run.text.contains("thirty days"));
    assert!(!run.text.contains("sixty days"));
}

#[tokio::test]
async fn bad_arguments_are_rejected_before_searching() {
    let reg = registry().await;
    let err = reg
        .execute("search_docs", json!({}), &ToolContext::default())
        .await
        .unwrap_err();
    assert!(matches!(err, ToolError::InvalidInput(_)));
}
