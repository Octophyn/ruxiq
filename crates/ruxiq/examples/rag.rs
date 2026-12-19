//! Retrieval: index documents, search them, build a cited context, and give an agent a search tool.
//!
//! ```text
//! cargo run -p ruxiq --example rag --features agent,rag-agent-tool
//! ```
//!
//! `HashEmbedder` is a deterministic stand-in so the program runs offline; use a real embedding model
//! (`OllamaEmbedding`, `OpenAiEmbedding`, `GeminiEmbedding` or your own `EmbeddingModel`) for real relevance, and a
//! persistent store (`SqliteVectorStore`, `QdrantStore`, `PgVectorStore`) instead of the in-memory one.

use ruxiq::prelude::*;
use ruxiq_testkit::{HashEmbedder, Reply, ScriptedLlm};
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let kb = KnowledgeBase::new(
        Arc::new(HashEmbedder::new(256)),
        Arc::new(InMemoryVectorStore::new()),
    )?
    // hybrid search: vectors plus keyword (BM25) matching, fused; `SqliteKeywordIndex` or `PgKeywordIndex` persist it
    .with_hybrid_search(Arc::new(ruxiq::rag::Bm25Index::default()));

    let doc = |uri: &str, text: &str| Document::new(Source::new(SourceKind::Memory, uri), text);
    let report = kb
        .ingest_documents(vec![
            doc(
                "policy/refunds",
                "Refunds are issued within 14 days of purchase to the original payment method.",
            ),
            doc(
                "policy/shipping",
                "Orders ship within two working days. Express shipping costs 9 euros.",
            ),
            doc(
                "policy/returns",
                "Items can be returned within 30 days if unused and in the original box.",
            ),
        ])
        .await;
    println!(
        "indexed {} documents, {} chunks",
        report.documents, report.chunks_added
    );
    // kb.ingest_dir("./docs").await reads Markdown, text, HTML and (feature `rag-parsers`) PDF and Office files

    // search directly
    for hit in kb
        .search(&Query::new("how long do refunds take").top_k(2))
        .await?
    {
        println!("{:.3}  {}", hit.score, hit.chunk.source.uri);
    }

    // or build prompt-ready context with [n] citations
    let context = kb.context(&Query::new("express shipping price")).await?;
    println!("context:\n{}", context.text);
    for c in &context.citations {
        println!("  [{}] {}", c.index, c.source_uri);
    }

    // or let an agent decide when to search
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("search_policies", json!({"query": "refund time"})),
        Reply::text("Refunds take up to 14 days [1]."),
    ]));
    let agent = Agent::builder(llm)
        .system_prompt("Answer from the policies only and cite sources like [1].")
        .tool(Arc::new(
            kb.tool("search_policies", "Search the shop's policies.")
                .into_agent_tool(),
        ))
        .build()?;
    let answer = agent.run("How long does a refund take?").await?;
    println!("{}", answer.text().unwrap_or_default());
    Ok(())
}
