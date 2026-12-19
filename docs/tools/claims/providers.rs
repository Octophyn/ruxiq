//! Claims made by modules/models.md about the hosted providers, against a local fake server.
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::{Json, Router, routing::post};
use ruxiq_models::error::ModelError;
use ruxiq_models::llm::{Anthropic, AnthropicConfig, Gemini, GeminiConfig, LLM, OpenAI, OpenAIConfig};
use ruxiq_models::prompt::{Prompt, PromptConfig, Thinking};
use serde_json::{Value, json};

type Seen = Arc<Mutex<Vec<(HeaderMap, Value)>>>;

async fn serve(reply: impl Fn() -> (StatusCode, Vec<(&'static str, String)>, Value) + Send + Sync + 'static) -> (String, Seen) {
    let seen: Seen = Arc::default();
    let reply = Arc::new(reply);
    async fn handle(State((seen, reply)): State<(Seen, Arc<dyn Fn() -> (StatusCode, Vec<(&'static str, String)>, Value) + Send + Sync>)>, headers: HeaderMap, Json(body): Json<Value>) -> impl IntoResponse {
        seen.lock().unwrap().push((headers, body));
        let (status, hdrs, body) = reply();
        let mut r = (status, Json(body)).into_response();
        for (k, v) in hdrs { r.headers_mut().insert(k, v.parse().unwrap()); }
        r
    }
    let app = Router::new().route("/{*path}", post(handle)).with_state((seen.clone(), reply as Arc<dyn Fn() -> _ + Send + Sync>));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await });
    (url, seen)
}

fn prompt(system: bool) -> Prompt {
    let mut b = PromptConfig::builder().max_retries(0);
    if system { b = b.system_prompt("be brief"); }
    Prompt::new("hello", b.build())
}

#[tokio::test]
async fn anthropic_request_shape_and_response_mapping() {
    let (url, seen) = serve(|| (StatusCode::OK, vec![], json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-x",
        "content": [{"type": "text", "text": "hi there"}],
        "stop_reason": "end_turn", "usage": {"input_tokens": 11, "output_tokens": 7}
    }))).await;
    let llm = Anthropic::new(AnthropicConfig::new("key-1", "claude-x").base_url(&url)).unwrap();
    let r = llm.run(prompt(true)).await.unwrap();
    assert_eq!((r.text.as_str(), r.usage.prompt_tokens, r.usage.completion_tokens, r.usage.total_tokens), ("hi there", 11, 7, 18));
    let (headers, body) = seen.lock().unwrap()[0].clone();
    assert_eq!(headers["x-api-key"], "key-1");
    assert!(headers.contains_key("anthropic-version"));
    assert_eq!(body["system"], "be brief", "Anthropic takes the system prompt as a top-level field");
    assert!(body["messages"].as_array().unwrap().iter().all(|m| m["role"] != "system"));
    assert_eq!(body["max_tokens"], 16_000, "default_max_tokens is 16 000 when the prompt sets none");
    let llm2 = Anthropic::new(AnthropicConfig::new("k", "claude-x").base_url(&url).default_max_tokens(2048)).unwrap();
    llm2.run(prompt(false)).await.unwrap();
    assert_eq!(seen.lock().unwrap()[1].1["max_tokens"], 2048);
}

#[tokio::test]
async fn openai_request_shape_and_legacy_max_tokens() {
    let (url, seen) = serve(|| (StatusCode::OK, vec![], json!({
        "id": "c1", "object": "chat.completion", "model": "gpt-x",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello!"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    }))).await;
    let llm = OpenAI::new(OpenAIConfig::new("key-2", "gpt-x").base_url(&url)).unwrap();
    let mut cfg = PromptConfig::builder().max_retries(0).system_prompt("be brief").max_tokens(50).build();
    let _ = &mut cfg;
    let r = llm.run(Prompt::new("hello", cfg.clone())).await.unwrap();
    assert_eq!((r.text.as_str(), r.usage.total_tokens), ("hello!", 7));
    let (headers, body) = seen.lock().unwrap()[0].clone();
    assert_eq!(headers["authorization"], "Bearer key-2");
    assert_eq!(body["messages"][0]["role"], "system", "OpenAI takes the system prompt as the first message");
    assert_eq!(body["messages"][0]["content"], "be brief");
    assert_eq!(body["max_completion_tokens"], 50);
    assert!(body.get("max_tokens").is_none());
    let legacy = OpenAI::new(OpenAIConfig::new("k", "gpt-x").base_url(&url).legacy_max_tokens(true)).unwrap();
    legacy.run(Prompt::new("hello", cfg)).await.unwrap();
    let body = seen.lock().unwrap()[1].1.clone();
    assert_eq!(body["max_tokens"], 50);
    assert!(body.get("max_completion_tokens").is_none());
}

#[tokio::test]
async fn http_statuses_map_to_model_errors() {
    for (status, check) in [
        (401, (|e: &ModelError| matches!(e, ModelError::Auth(_))) as fn(&ModelError) -> bool),
        (403, |e| matches!(e, ModelError::Auth(_))),
        (429, |e| matches!(e, ModelError::RateLimited { retry_after: Some(d), .. } if *d == Duration::from_secs(3))),
        (500, |e| matches!(e, ModelError::Provider { status: Some(500), .. })),
        (400, |e| matches!(e, ModelError::Provider { status: Some(400), .. })),
    ] {
        let (url, _) = serve(move || (StatusCode::from_u16(status).unwrap(), vec![("retry-after", "3".into())], json!({"error": {"message": "boom"}}))).await;
        let llm = OpenAI::new(OpenAIConfig::new("k", "m").base_url(&url)).unwrap();
        let e = llm.run(prompt(false)).await.unwrap_err();
        assert!(check(&e), "HTTP {status} -> {e:?}");
    }
}

#[tokio::test]
async fn gemini_request_shape_and_response_mapping() {
    let (url, seen) = serve(|| (StatusCode::OK, vec![], json!({
        "candidates": [{ "finishReason": "STOP", "content": { "role": "model", "parts": [
            { "text": "weighing it", "thought": true },
            { "text": "hi there" }
        ]}}],
        "usageMetadata": { "promptTokenCount": 11, "candidatesTokenCount": 7, "thoughtsTokenCount": 5 },
        "modelVersion": "gemini-x-001"
    }))).await;
    let llm = Gemini::new(GeminiConfig::new("key-3", "gemini-x").base_url(&url)).unwrap();
    let cfg = PromptConfig::builder().max_retries(0).system_prompt("be brief").thinking(Thinking::High).build();
    let r = llm.run(Prompt::new("hello", cfg)).await.unwrap();
    assert_eq!(r.text, "hi there", "thought parts are not part of the answer");
    assert_eq!(r.reasoning[0].text, "weighing it");
    assert_eq!((r.usage.prompt_tokens, r.usage.completion_tokens, r.usage.reasoning_tokens), (11, 12, 5), "thoughts count as output");
    assert_eq!(r.model, "gemini-x-001");
    let (headers, body) = seen.lock().unwrap()[0].clone();
    assert_eq!(headers["x-goog-api-key"], "key-3");
    assert_eq!(body["systemInstruction"]["parts"][0]["text"], "be brief");
    assert_eq!(body["generationConfig"]["thinkingConfig"]["thinkingLevel"], "high");
}
