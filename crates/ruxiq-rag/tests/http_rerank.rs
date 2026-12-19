#![cfg(feature = "rerank-http")]
mod common;

use common::{json, serve};
use ruxiq_rag::model::{Chunk, Hit, Metadata, Source, SourceKind, Span};
use ruxiq_rag::rank::{HttpReranker, HttpRerankerConfig};
use ruxiq_rag::{RagError, Reranker};
use serde_json::json;

fn hit(id: &str, text: &str) -> Hit {
    Hit {
        chunk: Chunk {
            id: id.into(),
            doc_id: id.into(),
            source: Source::new(SourceKind::Memory, id),
            text: text.into(),
            ordinal: 0,
            span: Span { start: 0, end: 0 },
            parent_id: None,
            metadata: Metadata::new(),
            content_hash: id.into(),
        },
        score: 0.0,
        retriever: "vector".into(),
        rank: 1,
    }
}

fn reranker(url: String) -> HttpReranker {
    HttpReranker::new(HttpRerankerConfig::new(url, "key-123", "rerank-v3")).unwrap()
}

#[tokio::test]
async fn reorders_by_relevance_score_and_sends_the_documents() {
    let server = serve(|_| {
        json(
            200,
            json!({ "results": [
                { "index": 2, "relevance_score": 0.95 },
                { "index": 0, "relevance_score": 0.40 },
                { "index": 1, "relevance_score": 0.10 },
            ]}),
        )
    })
    .await;
    let out = reranker(server.url())
        .rerank(
            "best doc",
            vec![hit("a", "first"), hit("b", "second"), hit("c", "third")],
        )
        .await
        .unwrap();

    let ids: Vec<_> = out.iter().map(|h| h.chunk.id.as_str()).collect();
    assert_eq!(ids, ["c", "a", "b"]);
    assert_eq!(out[0].score, 0.95);
    assert_eq!(out[0].rank, 1);
    assert!(out[0].retriever.ends_with(">http-rerank"));

    let req = &server.recorded()[0];
    assert_eq!(req.path, "/rerank");
    assert!(req.headers.contains("authorization: bearer key-123"));
    let body = req.json();
    assert_eq!(body["model"], "rerank-v3");
    assert_eq!(body["query"], "best doc");
    assert_eq!(body["documents"], json!(["first", "second", "third"]));
}

#[tokio::test]
async fn accepts_the_voyage_style_data_key_and_ignores_bogus_indexes() {
    let server = serve(|_| {
        json(
            200,
            json!({ "data": [
                { "index": 1, "relevance_score": 0.9 },
                { "index": 1, "relevance_score": 0.8 },
                { "index": 42, "relevance_score": 0.7 },
            ]}),
        )
    })
    .await;
    let out = reranker(server.url())
        .rerank("q", vec![hit("a", "x"), hit("b", "y")])
        .await
        .unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].chunk.id, "b");
}

#[tokio::test]
async fn errors_are_reported_with_status() {
    let server = serve(|_| json(401, json!({ "message": "invalid api token" }))).await;
    let err = reranker(server.url())
        .rerank("q", vec![hit("a", "x")])
        .await
        .unwrap_err();
    assert!(
        matches!(&err, RagError::Rerank(m) if m.contains("401") && m.contains("invalid api token"))
    );

    let server = serve(|_| json(200, json!({ "unexpected": true }))).await;
    assert!(matches!(
        reranker(server.url())
            .rerank("q", vec![hit("a", "x")])
            .await,
        Err(RagError::Rerank(_))
    ));
}

#[tokio::test]
async fn empty_input_makes_no_request_and_bad_config_is_rejected() {
    let server = serve(|_| json(200, json!({ "results": [] }))).await;
    assert!(
        reranker(server.url())
            .rerank("q", vec![])
            .await
            .unwrap()
            .is_empty()
    );
    assert!(server.recorded().is_empty());
    assert!(HttpReranker::new(HttpRerankerConfig::new("http://x", "", "m")).is_err());
    assert!(
        !format!("{:?}", HttpRerankerConfig::new("http://x", "secret", "m")).contains("secret")
    );
}
