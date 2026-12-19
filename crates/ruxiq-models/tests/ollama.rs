#![cfg(feature = "ollama")]
mod common;

use common::{json, serve, text};
use futures_util::StreamExt;
use ruxiq_models::embedding::{EmbeddingModel, OllamaEmbedding};
use ruxiq_models::error::ModelError;
use ruxiq_models::llm::{LLM, Ollama, OllamaConfig};
use ruxiq_models::prompt::{Message, Prompt, PromptConfig};
use ruxiq_models::tool::ToolDefinition;
use serde::Deserialize;
use serde_json::json;

fn config(server: &common::MockServer) -> OllamaConfig {
    OllamaConfig::new("test-model")
        .host("http://127.0.0.1")
        .port(server.addr.port())
}

fn reply(content: &str) -> serde_json::Value {
    json!({
        "model": "test-model", "created_at": "2024-01-01T00:00:00Z",
        "message": { "role": "assistant", "content": content },
        "done": true, "total_duration": 1, "load_duration": 1,
        "prompt_eval_count": 3, "prompt_eval_duration": 1,
        "eval_count": 4, "eval_duration": 1
    })
}

#[tokio::test]
async fn run_sends_history_options_and_reports_usage() {
    let server = serve(vec![json(200, reply("hello"))]).await;
    let llm = Ollama::new(config(&server)).unwrap();
    let prompt = Prompt::new(
        "second",
        PromptConfig::builder()
            .system_prompt("sys")
            .temperature(0.25)
            .max_tokens(32)
            .build(),
    )
    .with_history(vec![Message::user("first"), Message::assistant("ok")]);

    let out = llm.run(prompt).await.unwrap();
    assert_eq!(out.text, "hello");
    assert_eq!(out.model, "test-model");
    assert_eq!(out.usage.total_tokens, 7);

    let body = &server.request_bodies()[0];
    assert_eq!(body["model"], "test-model");
    let roles: Vec<_> = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, ["system", "user", "assistant", "user"]);
    assert_eq!(body["options"]["temperature"], 0.25);
    assert_eq!(body["options"]["num_predict"], 32);
}

#[tokio::test]
async fn run_returns_tool_calls() {
    let mut r = reply("");
    r["message"]["tool_calls"] = json!([{ "function": { "name": "f", "arguments": { "x": 1 } } }]);
    let server = serve(vec![json(200, r)]).await;
    let llm = Ollama::new(config(&server)).unwrap();
    let prompt = Prompt::new("go", PromptConfig::default()).with_tools(vec![ToolDefinition::new(
        "f",
        "does f",
        json!({"type":"object","properties":{"x":{"type":"integer"}}}),
    )]);

    let out = llm.run(prompt).await.unwrap();
    assert_eq!(out.tool_calls[0].name, "f");
    assert_eq!(out.tool_calls[0].arguments, json!({"x": 1}));
    assert_eq!(
        server.request_bodies()[0]["tools"][0]["function"]["name"],
        "f"
    );
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct Answer {
    msg: String,
}

#[tokio::test]
async fn structured_run_parses_and_sends_schema() {
    let server = serve(vec![json(200, reply(r#"{"msg":"hi"}"#))]).await;
    let llm = Ollama::new(config(&server)).unwrap();
    let out = llm
        .structured_run::<Answer>(Prompt::new("q", PromptConfig::default()))
        .await
        .unwrap();
    assert_eq!(out.data.msg, "hi");
    assert_eq!(out.raw, r#"{"msg":"hi"}"#);
    assert!(server.request_bodies()[0]["format"]["properties"]["msg"].is_object());
}

#[tokio::test]
async fn structured_run_reports_bad_json() {
    let server = serve(vec![json(200, reply("not json"))]).await;
    let llm = Ollama::new(config(&server)).unwrap();
    let err = llm
        .structured_run::<Answer>(Prompt::new("q", PromptConfig::default()))
        .await
        .unwrap_err();
    assert!(matches!(err, ModelError::Serialization(_)));
}

#[tokio::test]
async fn stream_yields_deltas_then_final_usage() {
    let ndjson = [
        json!({"model":"test-model","created_at":"t","message":{"role":"assistant","content":"Hel"},"done":false}),
        json!({"model":"test-model","created_at":"t","message":{"role":"assistant","content":"lo"},"done":false}),
        reply(""),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n")
        + "\n";
    let server = serve(vec![text("application/x-ndjson", ndjson)]).await;
    let llm = Ollama::new(config(&server)).unwrap();

    let mut stream = llm
        .stream(Prompt::new("hi", PromptConfig::default()))
        .await
        .unwrap();
    let (mut text, mut last) = (String::new(), None);
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.unwrap();
        text.push_str(&chunk.delta);
        last = Some(chunk);
    }
    assert_eq!(text, "Hello");
    let last = last.unwrap();
    assert!(last.done);
    assert_eq!(last.usage.unwrap().total_tokens, 7);
}

#[tokio::test]
async fn http_error_is_not_retried_when_permanent() {
    let server = serve(vec![common::Canned {
        status: 404,
        content_type: "text/plain",
        body: "model not found".into(),
    }])
    .await;
    let llm = Ollama::new(config(&server)).unwrap();
    let err = llm
        .run(Prompt::new("q", PromptConfig::default()))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, ModelError::Provider { message, .. } if message.contains("model not found"))
    );
    assert_eq!(server.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn unreachable_host_is_a_network_error_after_retries() {
    // port 1 is reserved; nothing listens there
    let llm = Ollama::new(OllamaConfig::new("m").host("http://127.0.0.1").port(1)).unwrap();
    let prompt = Prompt::new("q", PromptConfig::builder().max_retries(1).build());
    let err = llm.run(prompt).await.unwrap_err();
    assert!(matches!(err, ModelError::Network(_)));
}

#[tokio::test]
async fn timeout_is_enforced() {
    // accepts the connection but never answers
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _held = listener.accept().await;
        tokio::time::sleep(std::time::Duration::from_secs(30)).await;
    });
    let llm = Ollama::new(OllamaConfig::new("m").host("http://127.0.0.1").port(port)).unwrap();
    let prompt = Prompt::new(
        "q",
        PromptConfig::builder()
            .timeout(std::time::Duration::from_millis(150))
            .max_retries(0)
            .build(),
    );
    assert!(matches!(
        llm.run(prompt).await.unwrap_err(),
        ModelError::Timeout(_)
    ));
}

#[test]
fn rejects_bad_config() {
    assert!(matches!(
        Ollama::new(OllamaConfig::new("")),
        Err(ModelError::Config(_))
    ));
    assert!(matches!(
        Ollama::new(OllamaConfig::new("m").host("not a url")),
        Err(ModelError::Config(_))
    ));
}

#[tokio::test]
async fn embeddings_batch_and_single() {
    let server = serve(vec![
        json(200, json!({ "embeddings": [[0.1, 0.2], [0.3, 0.4]] })),
        json(200, json!({ "embeddings": [[0.5, 0.6]] })),
    ])
    .await;
    let emb = OllamaEmbedding::new(config(&server)).unwrap();

    let batch = emb.batch_embed(&["a".into(), "b".into()]).await.unwrap();
    assert_eq!(batch, vec![vec![0.1, 0.2], vec![0.3, 0.4]]);
    assert_eq!(server.request_bodies()[0]["input"], json!(["a", "b"]));

    assert_eq!(emb.embed("c").await.unwrap(), vec![0.5, 0.6]);
    assert!(emb.batch_embed(&[]).await.unwrap().is_empty());
}

#[tokio::test]
async fn embeddings_detect_count_mismatch() {
    let server = serve(vec![json(200, json!({ "embeddings": [[0.1]] }))]).await;
    let emb = OllamaEmbedding::new(config(&server)).unwrap();
    assert!(emb.batch_embed(&["a".into(), "b".into()]).await.is_err());
}

/// Needs a running Ollama with the model pulled: `cargo test -- --ignored`.
#[tokio::test]
#[ignore]
async fn live_ollama_roundtrip() {
    let llm = Ollama::new(OllamaConfig::new(
        std::env::var("OLLAMA_MODEL").unwrap_or("qwen3:0.6b".into()),
    ))
    .unwrap();
    let out = llm
        .run(Prompt::new("Say hi", PromptConfig::default()))
        .await
        .unwrap();
    assert!(!out.text.is_empty());
}
