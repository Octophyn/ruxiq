#![cfg(feature = "anthropic")]
mod common;

use common::{json, serve, text};
use futures_util::StreamExt;
use ruxiq_models::error::ModelError;
use ruxiq_models::llm::{Anthropic, AnthropicConfig, AnthropicJsonMode, LLM};
use ruxiq_models::prompt::{Message, Prompt, PromptConfig, Thinking};
use ruxiq_models::tool::ToolDefinition;
use serde::Deserialize;
use serde_json::json;

fn client(server: &common::MockServer) -> Anthropic {
    Anthropic::new(AnthropicConfig::new("ak-test", "claude-test").base_url(server.url())).unwrap()
}

fn message(content: serde_json::Value) -> serde_json::Value {
    json!({
        "model": "claude-test-1", "role": "assistant", "content": content,
        "usage": { "input_tokens": 8, "output_tokens": 3 }
    })
}

fn fast() -> PromptConfig {
    PromptConfig::builder().max_retries(2).build()
}

#[tokio::test]
async fn run_sends_headers_system_and_parses() {
    let server = serve(vec![json(
        200,
        message(json!([{ "type": "text", "text": "hey" }])),
    )])
    .await;
    let out = client(&server)
        .run(Prompt::new(
            "hello",
            PromptConfig::builder().system_prompt("sys").build(),
        ))
        .await
        .unwrap();
    assert_eq!(out.text, "hey");
    assert_eq!(out.model, "claude-test-1");
    assert_eq!(out.usage.total_tokens, 11);

    let req = server.requests.lock().unwrap()[0].clone();
    assert_eq!(req.path, "/v1/messages");
    assert!(req.headers.contains("x-api-key: ak-test"));
    assert!(req.headers.contains("anthropic-version: 2023-06-01"));
    let body = &server.request_bodies()[0];
    assert_eq!(body["system"], "sys");
    assert_eq!(body["max_tokens"], 16_000);
}

#[tokio::test]
async fn tool_round_trip_shapes() {
    let server = serve(vec![json(
        200,
        message(json!([{ "type": "tool_use", "id": "tu1", "name": "f", "input": { "q": "x" } }])),
    )])
    .await;
    let prompt = Prompt::new("", fast())
        .with_history(vec![
            Message::user("find x"),
            Message::assistant_tool_calls(
                "",
                vec![ruxiq_models::tool::ToolCall::new("tu0", "f", json!({}))],
            ),
            Message::tool_result("tu0", "nothing"),
        ])
        .with_tools(vec![ToolDefinition::new(
            "f",
            "search",
            json!({"type":"object"}),
        )]);
    let out = client(&server).run(prompt).await.unwrap();
    assert_eq!(out.tool_calls[0].id, "tu1");
    assert_eq!(out.tool_calls[0].arguments, json!({"q":"x"}));

    let body = &server.request_bodies()[0];
    assert_eq!(body["tools"][0]["input_schema"]["type"], "object");
    assert_eq!(body["messages"][2]["content"][0]["type"], "tool_result");
    assert_eq!(body["messages"].as_array().unwrap().len(), 3);
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct Answer {
    n: i32,
}

fn forced_tool_client(server: &common::MockServer) -> Anthropic {
    Anthropic::new(
        AnthropicConfig::new("ak-test", "claude-old")
            .base_url(server.url())
            .json_mode(AnthropicJsonMode::ForcedTool),
    )
    .unwrap()
}

#[tokio::test]
async fn structured_run_uses_structured_outputs() {
    let server = serve(vec![json(
        200,
        message(json!([{ "type": "text", "text": "{\"n\": 7}" }])),
    )])
    .await;
    let out = client(&server)
        .structured_run::<Answer>(Prompt::new("q", fast()))
        .await
        .unwrap();
    assert_eq!(out.data.n, 7);
    let body = &server.request_bodies()[0];
    assert!(body.get("tool_choice").is_none());
    let schema = &body["output_config"]["format"]["schema"];
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(schema["properties"]["n"]["type"], "integer");
    assert!(
        schema["properties"]["n"].get("format").is_none(),
        "int32 is not an accepted format"
    );
}

#[tokio::test]
async fn structured_run_extracts_forced_tool_input() {
    let server = serve(vec![json(
        200,
        message(json!([{ "type": "tool_use", "id": "t", "name": "respond", "input": { "n": 7 } }])),
    )])
    .await;
    let out = forced_tool_client(&server)
        .structured_run::<Answer>(Prompt::new("q", fast()))
        .await
        .unwrap();
    assert_eq!(out.data.n, 7);
    let body = &server.request_bodies()[0];
    assert_eq!(body["tool_choice"]["name"], "respond");
}

#[tokio::test]
async fn structured_run_errors_without_tool_call() {
    let server = serve(vec![json(
        200,
        message(json!([{ "type": "text", "text": "nope" }])),
    )])
    .await;
    let err = forced_tool_client(&server)
        .structured_run::<Answer>(Prompt::new("q", fast()))
        .await
        .unwrap_err();
    assert!(matches!(err, ModelError::Provider { .. }));
}

#[tokio::test]
async fn retries_overloaded_then_succeeds() {
    let server = serve(vec![
        json(529, json!({ "error": { "message": "overloaded" } })),
        json(200, message(json!([{ "type": "text", "text": "ok" }]))),
    ])
    .await;
    assert_eq!(
        client(&server)
            .run(Prompt::new("hi", fast()))
            .await
            .unwrap()
            .text,
        "ok"
    );
    assert_eq!(server.requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn bad_key_is_an_auth_error() {
    let server = serve(vec![json(
        401,
        json!({ "error": { "message": "invalid x-api-key" } }),
    )])
    .await;
    let err = client(&server)
        .run(Prompt::new("hi", fast()))
        .await
        .unwrap_err();
    assert!(matches!(err, ModelError::Auth(_)));
}

#[tokio::test]
async fn stream_text_tool_use_and_usage() {
    let events = [
        ("message_start", json!({"type":"message_start","message":{"usage":{"input_tokens":12,"output_tokens":1}}})),
        ("content_block_start", json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})),
        ("content_block_delta", json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hel"}})),
        ("content_block_delta", json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"lo"}})),
        ("content_block_stop", json!({"type":"content_block_stop","index":0})),
        ("content_block_start", json!({"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"tu","name":"f","input":{}}})),
        ("content_block_delta", json!({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"a\":"}})),
        ("content_block_delta", json!({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"1}"}})),
        ("content_block_stop", json!({"type":"content_block_stop","index":1})),
        ("message_delta", json!({"type":"message_delta","usage":{"output_tokens":20}})),
        ("message_stop", json!({"type":"message_stop"})),
    ]
    .iter()
    .map(|(e, d)| format!("event: {e}\ndata: {d}\n\n"))
    .collect::<String>();
    let server = serve(vec![text("text/event-stream", events)]).await;

    let mut stream = client(&server)
        .stream(Prompt::new("hi", fast()))
        .await
        .unwrap();
    let (mut out, mut calls, mut last) = (String::new(), vec![], None);
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.unwrap();
        out.push_str(&chunk.delta);
        calls.extend(chunk.tool_calls.clone());
        last = Some(chunk);
    }
    assert_eq!(out, "Hello");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, json!({"a": 1}));
    let last = last.unwrap();
    assert!(last.done);
    assert_eq!(last.usage.unwrap().total_tokens, 32);
}

#[tokio::test]
async fn stream_error_event_surfaces() {
    let sse = "event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":\"overloaded\"}}\n\n";
    let server = serve(vec![text("text/event-stream", sse)]).await;
    let mut stream = client(&server)
        .stream(Prompt::new("hi", fast()))
        .await
        .unwrap();
    let first = stream.next().await.unwrap();
    assert!(matches!(first, Err(ModelError::Stream(m)) if m == "overloaded"));
}

#[tokio::test]
async fn stream_thinking_is_streamed_kept_and_replayed() {
    let events = [
        ("message_start", json!({"type":"message_start","message":{"usage":{"input_tokens":12,"output_tokens":1,"cache_read_input_tokens":30}}})),
        ("content_block_start", json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}})),
        ("content_block_delta", json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me "}})),
        ("content_block_delta", json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"look."}})),
        ("content_block_delta", json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig-1"}})),
        ("content_block_stop", json!({"type":"content_block_stop","index":0})),
        ("content_block_start", json!({"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_9","name":"f","input":{}}})),
        ("content_block_delta", json!({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{}"}})),
        ("content_block_stop", json!({"type":"content_block_stop","index":1})),
        ("message_delta", json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":20}})),
        ("message_stop", json!({"type":"message_stop"})),
    ]
    .iter()
    .map(|(e, d)| format!("event: {e}\ndata: {d}\n\n"))
    .collect::<String>();
    let server = serve(vec![
        text("text/event-stream", events),
        json(200, message(json!([{ "type": "text", "text": "done" }]))),
    ])
    .await;
    let llm = client(&server);
    let prompt = Prompt::new(
        "hi",
        PromptConfig::builder()
            .thinking(Thinking::Medium)
            .max_retries(0)
            .build(),
    );
    let mut stream = llm.stream(prompt).await.unwrap();
    let (mut thought, mut calls, mut last) = (String::new(), vec![], None);
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.unwrap();
        thought.push_str(&chunk.reasoning_delta);
        calls.extend(chunk.tool_calls.clone());
        last = Some(chunk);
    }
    let last = last.unwrap();
    assert_eq!(thought, "Let me look.");
    assert_eq!(last.reasoning[0].signature.as_deref(), Some("sig-1"));
    assert_eq!(
        last.finish_reason,
        Some(ruxiq_models::response::FinishReason::ToolCalls)
    );
    let usage = last.usage.unwrap();
    assert_eq!(
        (
            usage.prompt_tokens,
            usage.cached_prompt_tokens,
            usage.completion_tokens
        ),
        (42, 30, 20)
    );

    let first = &server.request_bodies()[0];
    assert_eq!(first["thinking"]["type"], "adaptive");
    assert_eq!(first["output_config"]["effort"], "medium");

    // the next turn sends the thinking block back, unchanged and before the tool call
    let turn = Message::assistant_tool_calls("", calls)
        .with_reasoning(last.reasoning.clone())
        .with_provider_data(last.provider_data.clone());
    let next = Prompt::new("", fast()).with_history(vec![
        Message::user("hi"),
        turn,
        Message::tool_result("toolu_9", "42"),
    ]);
    llm.run(next).await.unwrap();
    let body = &server.request_bodies()[1];
    assert_eq!(
        body["messages"][1]["content"],
        json!([
            { "type": "thinking", "thinking": "Let me look.", "signature": "sig-1" },
            { "type": "tool_use", "id": "toolu_9", "name": "f", "input": {} }
        ])
    );
}

#[tokio::test]
async fn the_api_key_never_follows_a_redirect_to_another_host() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let elsewhere = serve(vec![json(
        200,
        message(json!([{ "type": "text", "text": "hey" }])),
    )])
    .await;
    let target = format!(
        "{}/v1/messages",
        elsewhere.url().replace("127.0.0.1", "localhost")
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let mut buf = vec![0u8; 16 * 1024];
            let _ = socket.read(&mut buf).await;
            let reply = format!(
                "HTTP/1.1 307 Temporary Redirect\r\nLocation: {target}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            let _ = socket.write_all(reply.as_bytes()).await;
        }
    });
    let llm = Anthropic::new(
        AnthropicConfig::new("ak-test", "claude-test").base_url(format!("http://{addr}")),
    )
    .unwrap();
    let result = llm.run(Prompt::new("hello", fast())).await;
    assert!(result.is_err(), "{result:?}");
    assert!(
        elsewhere.requests.lock().unwrap().is_empty(),
        "the key and the prompt must not reach another host"
    );
}
