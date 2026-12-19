//! A provider for a model service Ruxiq does not ship: here, a gateway that speaks a chat-completions protocol.
//!
//! It shows the whole contract in one place: map the prompt (system prompt, history, tools, thinking), call the API
//! with the shared helpers (`with_retry` for timeouts and retries, `check_status` for error mapping, `sse_events`
//! for streaming), and translate the reply into `ChatResponse` / `StreamChunk`. `tests/custom_provider.rs` runs it
//! through the same conformance suite the built-in providers pass.
//!
//! ```text
//! GATEWAY_URL=http://localhost:8080/v1 GATEWAY_KEY=... cargo run -p ruxiq-models --features http --example custom_provider
//! ```

use std::collections::BTreeMap;

use async_stream::try_stream;
use async_trait::async_trait;
use futures_util::StreamExt;
use ruxiq_models::error::ModelError;
use ruxiq_models::http::{build_client, check_status, reqwest, sse_events};
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Prompt, Role};
use ruxiq_models::reliability::with_retry;
use ruxiq_models::response::{ChatResponse, ChatStream, FinishReason, StreamChunk, TokenUsage};
use ruxiq_models::tool::ToolCall;
use serde_json::{Value, json};

pub struct Gateway {
    client: reqwest::Client,
    base_url: String,
    key: String,
    model: String,
}

impl Gateway {
    pub fn new(base_url: &str, key: &str, model: &str) -> Result<Self, ModelError> {
        if model.trim().is_empty() {
            return Err(ModelError::Config("model name is empty".into()));
        }
        Ok(Self {
            client: build_client()?,
            base_url: base_url.trim_end_matches('/').to_owned(),
            key: key.to_owned(),
            model: model.to_owned(),
        })
    }

    fn body(
        &self,
        prompt: &Prompt,
        schema: Option<&Value>,
        stream: bool,
    ) -> Result<Value, ModelError> {
        let cfg = &prompt.prompt_config;
        let mut messages = vec![];
        if !cfg.system_prompt.is_empty() {
            messages.push(json!({ "role": "system", "content": cfg.system_prompt }));
        }
        for m in prompt.messages() {
            if !m.attachments.is_empty() {
                // say so rather than silently dropping what the caller sent
                return Err(ModelError::Unsupported(
                    "this gateway takes text only".into(),
                ));
            }
            messages.push(match m.role {
                Role::System => json!({ "role": "system", "content": m.content }),
                Role::User => json!({ "role": "user", "content": m.content }),
                Role::Assistant => json!({
                    "role": "assistant",
                    "content": m.content,
                    "tool_calls": m.tool_calls.iter().map(|c| json!({
                        "id": c.id, "type": "function",
                        "function": { "name": c.name, "arguments": c.arguments.to_string() },
                    })).collect::<Vec<_>>(),
                }),
                Role::Tool => {
                    json!({ "role": "tool", "tool_call_id": m.tool_call_id, "content": m.content })
                }
            });
        }
        let mut body = json!({ "model": self.model, "messages": messages, "stream": stream });
        if let Some(t) = cfg.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(n) = cfg.max_tokens {
            body["max_tokens"] = json!(n);
        }
        if let Some(level) = cfg.thinking.and_then(|t| t.level()) {
            body["reasoning_effort"] = json!(level);
        }
        if schema.is_none() && !prompt.tools.is_empty() {
            body["tools"] = prompt
                .tools
                .iter()
                .map(|t| {
                    json!({ "type": "function", "function": {
                        "name": t.name, "description": t.description, "parameters": t.parameters,
                    }})
                })
                .collect();
        }
        if let Some(schema) = schema {
            body["response_format"] = json!({ "type": "json_schema", "json_schema": { "name": "out", "schema": schema } });
        }
        Ok(body)
    }

    async fn post(&self, body: &Value) -> Result<reqwest::Response, ModelError> {
        let req = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .bearer_auth(&self.key)
            .json(body);
        // 401/403 → Auth, 429 → RateLimited (with Retry-After), 5xx → retryable Provider
        check_status(req.send().await?).await
    }

    async fn complete(
        &self,
        prompt: Prompt,
        schema: Option<Value>,
    ) -> Result<ChatResponse, ModelError> {
        let body = self.body(&prompt, schema.as_ref(), false)?;
        let cfg = &prompt.prompt_config;
        let v: Value = with_retry(cfg.timeout, cfg.max_retries, || async {
            Ok(self.post(&body).await?.json::<Value>().await?)
        })
        .await?;
        let message = &v["choices"][0]["message"];
        let calls = message["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|c| {
                call(
                    &c["id"],
                    &c["function"]["name"],
                    &c["function"]["arguments"],
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut r = ChatResponse::new(
            message["content"].as_str().unwrap_or_default(),
            v["model"].as_str().unwrap_or(&self.model),
        )
        .with_usage(usage(&v["usage"]))
        .with_tool_calls(calls);
        if let Some(f) = finish(&v["choices"][0]["finish_reason"]) {
            r = r.with_finish_reason(f);
        }
        Ok(r)
    }
}

fn call(id: &Value, name: &Value, arguments: &Value) -> Result<ToolCall, ModelError> {
    let raw = arguments.as_str().unwrap_or("{}");
    let arguments = if raw.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(raw)?
    };
    Ok(ToolCall::new(
        id.as_str().unwrap_or_default(),
        name.as_str().unwrap_or_default(),
        arguments,
    ))
}

fn usage(u: &Value) -> TokenUsage {
    let get = |k: &str| u[k].as_u64().unwrap_or(0);
    TokenUsage::new(get("prompt_tokens"), get("completion_tokens"))
}

fn finish(v: &Value) -> Option<FinishReason> {
    Some(match v.as_str()? {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "tool_calls" => FinishReason::ToolCalls,
        other => FinishReason::Other(other.to_owned()),
    })
}

#[async_trait]
impl LLM for Gateway {
    fn provider(&self) -> &str {
        "gateway"
    }

    fn model(&self) -> &str {
        &self.model
    }

    async fn run(&self, prompt: Prompt) -> Result<ChatResponse, ModelError> {
        self.complete(prompt, None).await
    }

    async fn run_json(&self, prompt: Prompt, schema: Value) -> Result<ChatResponse, ModelError> {
        self.complete(prompt, Some(schema)).await
    }

    async fn stream(&self, prompt: Prompt) -> Result<ChatStream, ModelError> {
        let body = self.body(&prompt, None, true)?;
        let cfg = &prompt.prompt_config;
        // failures before any output come back from here, so a Router can fall back
        let resp = with_retry(cfg.timeout, cfg.max_retries, || self.post(&body)).await?;
        let events = sse_events(resp);
        Ok(Box::pin(try_stream! {
            futures_util::pin_mut!(events);
            let mut calls: BTreeMap<u64, (String, String, String)> = BTreeMap::new();
            let (mut usage_seen, mut finish_seen) = (None, None);
            while let Some(event) = events.next().await {
                let event = event?;
                if event.data.trim() == "[DONE]" {
                    break;
                }
                let v: Value = serde_json::from_str(&event.data)?;
                if !v["usage"].is_null() {
                    usage_seen = Some(usage(&v["usage"]));
                }
                let choice = &v["choices"][0];
                if let Some(f) = finish(&choice["finish_reason"]) {
                    finish_seen = Some(f);
                }
                // tool calls arrive in pieces; collect them and hand them over complete
                for c in choice["delta"]["tool_calls"].as_array().into_iter().flatten() {
                    let entry = calls.entry(c["index"].as_u64().unwrap_or(0)).or_default();
                    entry.0.push_str(c["id"].as_str().unwrap_or_default());
                    entry.1.push_str(c["function"]["name"].as_str().unwrap_or_default());
                    entry.2.push_str(c["function"]["arguments"].as_str().unwrap_or_default());
                }
                if let Some(text) = choice["delta"]["content"].as_str().filter(|t| !t.is_empty()) {
                    yield StreamChunk::text(text);
                }
            }
            let calls = calls
                .into_values()
                .map(|(id, name, args)| call(&json!(id), &json!(name), &json!(args)))
                .collect::<Result<Vec<_>, _>>()?;
            let mut last = StreamChunk::done(usage_seen).with_tool_calls(calls);
            if let Some(f) = finish_seen {
                last = last.with_finish_reason(f);
            }
            yield last;
        }))
    }
}

#[tokio::main]
#[allow(dead_code)] // also compiled into tests/custom_provider.rs, which does not call it
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    use ruxiq_models::prompt::PromptConfig;
    let url = std::env::var("GATEWAY_URL").unwrap_or_else(|_| "http://localhost:8080/v1".into());
    let key = std::env::var("GATEWAY_KEY").unwrap_or_default();
    let gateway = Gateway::new(&url, &key, "default")?;
    let reply = gateway
        .run(Prompt::new(
            "Say hello in one word.",
            PromptConfig::default(),
        ))
        .await?;
    println!("{} ({} tokens)", reply.text, reply.usage.total_tokens);
    Ok(())
}
