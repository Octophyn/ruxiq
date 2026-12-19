//! The built-in providers pass `ruxiq_testkit::conformance::{llm, embedding}`.
//!
//! OpenAI runs against testkit's rule-based `ModelServer`. Anthropic, Gemini and Ollama run against the canned mock server
//! (`common`), which replays one response per request in the suite's documented call order. The Ollama embedder runs
//! against a small mock that embeds with testkit's `HashEmbedder`.
#![cfg(any(
    feature = "openai",
    feature = "anthropic",
    feature = "gemini",
    feature = "ollama"
))]
mod common;

use ruxiq_testkit::conformance::{LlmCapabilities, llm};

fn caps() -> LlmCapabilities {
    LlmCapabilities::all().time_limit(std::time::Duration::from_secs(10))
}

#[cfg(feature = "openai")]
#[tokio::test]
async fn openai_against_the_model_server_conforms() {
    use ruxiq_models::llm::{OpenAI, OpenAIConfig};
    let server = ruxiq_testkit::ModelServer::start().unwrap();
    let model =
        OpenAI::new(OpenAIConfig::new("sk-test", "gpt-test").base_url(server.base_url())).unwrap();
    // the model server answers by rule (so it is deterministic) and has no JSON mode
    llm(&model, caps().json(false).deterministic(true)).await;
}

#[cfg(feature = "anthropic")]
#[tokio::test]
async fn anthropic_conforms() {
    use common::{json, serve, text};
    use ruxiq_models::llm::{Anthropic, AnthropicConfig};
    use serde_json::{Value, json};

    fn message(content: Value) -> Value {
        json!({
            "model": "claude-test-1", "role": "assistant", "content": content,
            "usage": { "input_tokens": 8, "output_tokens": 3 }
        })
    }
    fn sse(events: &[Value]) -> String {
        events
            .iter()
            .map(|d| format!("event: {}\ndata: {d}\n\n", d["type"].as_str().unwrap()))
            .collect()
    }
    let start = json!({"type":"message_start","message":{"model":"claude-test-1","usage":{"input_tokens":12,"output_tokens":1}}});
    let end = [
        json!({"type":"message_delta","usage":{"output_tokens":20}}),
        json!({"type":"message_stop"}),
    ];
    let text_stream = sse(&[
        vec![
            start.clone(),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello "}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"there."}}),
            json!({"type":"content_block_stop","index":0}),
        ],
        end.to_vec(),
    ]
    .concat());
    let tool_stream = sse(&[
        vec![
            start,
            json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tu2","name":"get_weather","input":{}}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"Paris\"}"}}),
            json!({"type":"content_block_stop","index":0}),
        ],
        end.to_vec(),
    ]
    .concat());

    let server = serve(vec![
        json(200, message(json!([{"type": "text", "text": "Hello there."}]))),
        text("text/event-stream", text_stream),
        json(
            200,
            message(
                json!([{"type": "tool_use", "id": "tu1", "name": "get_weather", "input": {"city": "Paris"}}]),
            ),
        ),
        json(200, message(json!([{"type": "text", "text": "It is sunny in Paris."}]))),
        text("text/event-stream", tool_stream),
        json(
            200,
            message(json!([{"type": "text", "text": "{\"city\": \"Paris\", \"country\": \"France\"}"}])),
        ),
    ])
    .await;
    let model =
        Anthropic::new(AnthropicConfig::new("ak-test", "claude-test").base_url(server.url()))
            .unwrap();
    llm(&model, caps().deterministic(true)).await;

    let bodies = server.request_bodies();
    assert_eq!(bodies.len(), 6, "one request per documented call");
    assert_eq!(
        bodies[3]["messages"][2]["content"][0]["tool_use_id"], "tu1",
        "the tool result answers the call by id"
    );
    assert_eq!(
        bodies[5]["output_config"]["format"]["type"], "json_schema",
        "JSON mode uses structured outputs"
    );
}

#[cfg(feature = "gemini")]
#[tokio::test]
async fn gemini_conforms() {
    use common::{json, serve, text};
    use ruxiq_models::llm::{Gemini, GeminiConfig};
    use serde_json::{Value, json};

    fn reply(parts: Value) -> Value {
        json!({
            "candidates": [{ "content": { "role": "model", "parts": parts }, "finishReason": "STOP" }],
            "usageMetadata": { "promptTokenCount": 8, "candidatesTokenCount": 3 },
            "modelVersion": "gemini-test-001"
        })
    }
    fn sse(events: Vec<Value>) -> String {
        events.iter().map(|d| format!("data: {d}\n\n")).collect()
    }
    let call = json!([{ "functionCall": { "name": "get_weather", "args": { "city": "Paris" } }, "thoughtSignature": "sig" }]);
    let server = serve(vec![
        json(200, reply(json!([{ "text": "Hello there." }]))),
        text(
            "text/event-stream",
            sse(vec![
                reply(json!([{ "text": "Hello " }])),
                reply(json!([{ "text": "there." }])),
            ]),
        ),
        json(200, reply(call.clone())),
        json(200, reply(json!([{ "text": "It is sunny in Paris." }]))),
        text("text/event-stream", sse(vec![reply(call)])),
        json(
            200,
            reply(json!([{ "text": "{\"city\": \"Paris\", \"country\": \"France\"}" }])),
        ),
    ])
    .await;
    let model =
        Gemini::new(GeminiConfig::new("g-test", "gemini-test").base_url(server.url())).unwrap();
    llm(&model, caps().deterministic(true)).await;

    let bodies = server.request_bodies();
    assert_eq!(bodies.len(), 6, "one request per documented call");
    let requests = server.requests.lock().unwrap().clone();
    assert_eq!(requests[0].path, "/models/gemini-test:generateContent");
    assert_eq!(
        requests[1].path,
        "/models/gemini-test:streamGenerateContent?alt=sse"
    );
    assert!(requests[0].headers.contains("x-goog-api-key: g-test"));
    assert_eq!(
        bodies[3]["contents"][1]["parts"][0]["thoughtSignature"], "sig",
        "the thought signature goes back with the call"
    );
    assert_eq!(
        bodies[3]["contents"][2]["parts"][0]["functionResponse"]["name"],
        "get_weather"
    );
}

#[cfg(feature = "ollama")]
#[tokio::test]
async fn ollama_conforms() {
    use common::{json, serve, text};
    use ruxiq_models::llm::{Ollama, OllamaConfig};
    use serde_json::{Value, json};

    fn reply(message: Value, done: bool) -> Value {
        let mut v = json!({"model": "test-model", "created_at": "2024-01-01T00:00:00Z", "message": message, "done": done});
        if done {
            for (k, n) in [
                ("total_duration", 1),
                ("load_duration", 1),
                ("prompt_eval_count", 3),
                ("prompt_eval_duration", 1),
                ("eval_count", 4),
                ("eval_duration", 1),
            ] {
                v[k] = json!(n);
            }
        }
        v
    }
    let say = |t: &str| json!({"role": "assistant", "content": t});
    let call = json!({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]});
    let ndjson = |lines: Vec<Value>| {
        lines
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n")
            + "\n"
    };

    let server = serve(vec![
        json(200, reply(say("Hello there."), true)),
        text(
            "application/x-ndjson",
            ndjson(vec![
                reply(say("Hello "), false),
                reply(say("there."), false),
                reply(say(""), true),
            ]),
        ),
        json(200, reply(call.clone(), true)),
        json(200, reply(say("It is sunny in Paris."), true)),
        text(
            "application/x-ndjson",
            ndjson(vec![reply(call, false), reply(say(""), true)]),
        ),
        json(
            200,
            reply(say(r#"{"city": "Paris", "country": "France"}"#), true),
        ),
    ])
    .await;
    let model = Ollama::new(
        OllamaConfig::new("test-model")
            .host("http://127.0.0.1")
            .port(server.addr.port()),
    )
    .unwrap();
    llm(&model, caps().deterministic(true)).await;
    assert_eq!(server.request_bodies().len(), 6);
}

/// Serves embedding requests by embedding the texts `inputs` finds with a `HashEmbedder`; `reply` shapes the
/// answer. Returns the port.
#[cfg(any(feature = "ollama", feature = "openai", feature = "gemini"))]
async fn hash_embed_server(
    inputs: fn(&serde_json::Value) -> Vec<String>,
    reply: fn(Vec<Vec<f32>>) -> serde_json::Value,
) -> u16 {
    use ruxiq_models::embedding::EmbeddingModel;
    use ruxiq_testkit::HashEmbedder;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 8192];
                let body_start = loop {
                    let n = sock.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break p + 4;
                    }
                };
                let head = String::from_utf8_lossy(&buf[..body_start]).to_lowercase();
                let len: usize = head
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(0);
                while buf.len() < body_start + len {
                    let n = sock.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }
                let req: serde_json::Value =
                    serde_json::from_slice(&buf[body_start..]).unwrap_or_default();
                let vectors = HashEmbedder::new(64)
                    .batch_embed(&inputs(&req))
                    .await
                    .unwrap();
                let body = reply(vectors).to_string();
                let answer = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(answer.as_bytes()).await;
            });
        }
    });
    port
}

#[cfg(any(feature = "ollama", feature = "openai", feature = "gemini"))]
fn embedding_options() -> ruxiq_testkit::conformance::EmbeddingOptions {
    ruxiq_testkit::conformance::EmbeddingOptions::new()
        .expect_semantic(true)
        .time_limit(std::time::Duration::from_secs(10))
}

#[cfg(any(feature = "ollama", feature = "openai"))]
fn input_texts(req: &serde_json::Value) -> Vec<String> {
    match &req["input"] {
        serde_json::Value::String(s) => vec![s.clone()],
        serde_json::Value::Array(a) => a
            .iter()
            .map(|v| v.as_str().unwrap_or_default().to_owned())
            .collect(),
        _ => vec![],
    }
}

#[cfg(feature = "ollama")]
#[tokio::test]
async fn ollama_embedding_conforms() {
    use ruxiq_models::embedding::OllamaEmbedding;
    use ruxiq_models::llm::OllamaConfig;

    let port = hash_embed_server(input_texts, |v| serde_json::json!({ "embeddings": v })).await;
    let embedder = OllamaEmbedding::new(
        OllamaConfig::new("hash-embed")
            .host("http://127.0.0.1")
            .port(port),
    )
    .unwrap();
    ruxiq_testkit::conformance::embedding(&embedder, embedding_options()).await;
}

#[cfg(feature = "openai")]
#[tokio::test]
async fn openai_embedding_conforms() {
    use ruxiq_models::embedding::OpenAiEmbedding;
    use ruxiq_models::llm::OpenAIConfig;

    // answers in reverse order: the embedder must sort by `index`
    let port = hash_embed_server(input_texts, |v| {
        let mut data: Vec<_> = v
            .into_iter()
            .enumerate()
            .map(|(i, e)| serde_json::json!({ "index": i, "embedding": e }))
            .collect();
        data.reverse();
        serde_json::json!({ "data": data })
    })
    .await;
    let embedder = OpenAiEmbedding::new(
        OpenAIConfig::new("sk-test", "hash-embed").base_url(format!("http://127.0.0.1:{port}/v1")),
    )
    .unwrap();
    ruxiq_testkit::conformance::embedding(&embedder, embedding_options()).await;
}

#[cfg(feature = "gemini")]
#[tokio::test]
async fn gemini_embedding_conforms() {
    use ruxiq_models::embedding::GeminiEmbedding;
    use ruxiq_models::llm::GeminiConfig;

    let port = hash_embed_server(
        |req| {
            req["requests"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|r| r["content"]["parts"][0]["text"].as_str().unwrap_or_default().to_owned())
                .collect()
        },
        |v| serde_json::json!({ "embeddings": v.into_iter().map(|e| serde_json::json!({ "values": e })).collect::<Vec<_>>() }),
    )
    .await;
    let embedder = GeminiEmbedding::new(
        GeminiConfig::new("g-test", "hash-embed")
            .base_url(format!("http://127.0.0.1:{port}/v1beta")),
    )
    .unwrap();
    ruxiq_testkit::conformance::embedding(&embedder, embedding_options()).await;
}
