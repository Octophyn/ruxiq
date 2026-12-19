#![cfg(feature = "openai")]
mod common;

use common::{Canned, json, serve, text};
use futures_util::StreamExt;
use ruxiq_models::error::ModelError;
use ruxiq_models::llm::{LLM, OpenAI, OpenAIConfig};
use ruxiq_models::prompt::{Prompt, PromptConfig};
use serde::Deserialize;
use serde_json::json;

fn client(server: &common::MockServer) -> OpenAI {
    OpenAI::new(OpenAIConfig::new("sk-test", "gpt-test").base_url(format!("{}/v1", server.url())))
        .unwrap()
}

fn completion(content: &str) -> serde_json::Value {
    json!({
        "model": "gpt-test-2024",
        "choices": [{ "message": { "role": "assistant", "content": content }, "finish_reason": "stop" }],
        "usage": { "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7 }
    })
}

fn fast() -> PromptConfig {
    PromptConfig::builder().max_retries(2).build()
}

#[tokio::test]
async fn run_authenticates_and_parses() {
    let server = serve(vec![json(200, completion("hi there"))]).await;
    let out = client(&server)
        .run(Prompt::new(
            "hello",
            PromptConfig::builder()
                .system_prompt("be nice")
                .max_tokens(9)
                .build(),
        ))
        .await
        .unwrap();
    assert_eq!(out.text, "hi there");
    assert_eq!(out.model, "gpt-test-2024");
    assert_eq!(out.usage.total_tokens, 7);

    let req = server.requests.lock().unwrap()[0].clone();
    assert_eq!(req.path, "/v1/chat/completions");
    assert!(req.headers.contains("authorization: bearer sk-test"));
    let body = &server.request_bodies()[0];
    assert_eq!(body["messages"][0]["content"], "be nice");
    assert_eq!(body["max_completion_tokens"], 9);
}

#[tokio::test]
async fn retries_transient_failures() {
    let server = serve(vec![
        json(503, json!({ "error": { "message": "overloaded" } })),
        json(429, json!({ "error": { "message": "slow down" } })),
        json(200, completion("finally")),
    ])
    .await;
    let out = client(&server)
        .run(Prompt::new("hi", fast()))
        .await
        .unwrap();
    assert_eq!(out.text, "finally");
    assert_eq!(server.requests.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn auth_errors_are_not_retried() {
    let server = serve(vec![json(
        401,
        json!({ "error": { "message": "bad key" } }),
    )])
    .await;
    let err = client(&server)
        .run(Prompt::new("hi", fast()))
        .await
        .unwrap_err();
    assert!(matches!(&err, ModelError::Auth(m) if m == "bad key"));
    assert_eq!(server.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn exhausted_retries_surface_last_error() {
    let server = serve(vec![json(500, json!({ "error": { "message": "boom" } }))]).await;
    let err = client(&server)
        .run(Prompt::new(
            "hi",
            PromptConfig::builder().max_retries(1).build(),
        ))
        .await
        .unwrap_err();
    assert!(matches!(
        err,
        ModelError::Provider {
            status: Some(500),
            ..
        }
    ));
    assert_eq!(server.requests.lock().unwrap().len(), 2);
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct Answer {
    n: i32,
}

#[tokio::test]
async fn structured_run_uses_json_schema_format() {
    let server = serve(vec![json(200, completion(r#"{"n":42}"#))]).await;
    let out = client(&server)
        .structured_run::<Answer>(Prompt::new("q", fast()))
        .await
        .unwrap();
    assert_eq!(out.data.n, 42);
    let body = &server.request_bodies()[0];
    assert_eq!(body["response_format"]["type"], "json_schema");
    assert!(body["response_format"]["json_schema"]["schema"]["properties"]["n"].is_object());
}

#[tokio::test]
async fn stream_assembles_text_tool_calls_and_usage() {
    let sse = [
        r#"data: {"choices":[{"delta":{"role":"assistant","content":"Hel"}}]}"#,
        r#"data: {"choices":[{"delta":{"content":"lo"}}]}"#,
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"f","arguments":"{\"a\":"}}]}}]}"#,
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}]}"#,
        r#"data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":6}}"#,
        "data: [DONE]",
    ]
    .join("\n\n")
        + "\n\n";
    let server = serve(vec![text("text/event-stream", sse)]).await;

    let mut stream = client(&server)
        .stream(Prompt::new("hi", fast()))
        .await
        .unwrap();
    let (mut out, mut last) = (String::new(), None);
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.unwrap();
        out.push_str(&chunk.delta);
        last = Some(chunk);
    }
    assert_eq!(out, "Hello");
    let last = last.unwrap();
    assert!(last.done);
    assert_eq!(last.tool_calls[0].id, "c1");
    assert_eq!(last.tool_calls[0].arguments, json!({"a": 1}));
    assert_eq!(last.usage.unwrap().total_tokens, 10);
    assert_eq!(server.request_bodies()[0]["stream"], true);
}

#[tokio::test]
async fn stream_open_failure_is_reported() {
    let server = serve(vec![Canned {
        status: 400,
        content_type: "application/json",
        body: json!({"error":{"message":"bad"}}).to_string(),
    }])
    .await;
    let result = client(&server).stream(Prompt::new("hi", fast())).await;
    assert!(matches!(
        result,
        Err(ModelError::Provider {
            status: Some(400),
            ..
        })
    ));
}
