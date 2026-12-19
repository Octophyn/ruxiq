use std::collections::BTreeMap;
use std::fmt;

use async_stream::try_stream;
use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::error::ModelError;
use crate::http::{build_client, check_status, sse_events};
use crate::llm::LLM;
use crate::prompt::{Attachment, AttachmentKind, Message, Prompt, Reasoning, Role, Thinking};
use crate::reliability::with_retry;
use crate::response::{ChatResponse, ChatStream, FinishReason, StreamChunk, TokenUsage};
use crate::tool::{ToolCall, ToolDefinition};

/// Settings for [`OpenAI`]. Also works with OpenAI-compatible servers (vLLM, LM Studio, DeepSeek, OpenRouter,
/// Azure OpenAI's v1 API, ...) through [`base_url`](Self::base_url).
#[derive(Clone)]
#[non_exhaustive]
pub struct OpenAIConfig {
    /// The API key. Read it from the environment ([`from_env`](Self::from_env)) or a secret store.
    pub api_key: String,
    /// The model's name.
    pub model: String,
    /// Includes the version segment, e.g. `https://api.openai.com/v1`.
    pub base_url: String,
    /// The `OpenAI-Organization` header.
    pub organization: Option<String>,
    /// Send `max_tokens` instead of `max_completion_tokens`, for older
    /// OpenAI-compatible servers.
    pub legacy_max_tokens: bool,
}

impl OpenAIConfig {
    /// Settings for `model` with `api_key`, against `https://api.openai.com/v1`.
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            model: model.into(),
            base_url: "https://api.openai.com/v1".into(),
            organization: None,
            legacy_max_tokens: false,
        }
    }

    /// Reads `OPENAI_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self, ModelError> {
        let key = std::env::var("OPENAI_API_KEY")
            .map_err(|_| ModelError::Config("OPENAI_API_KEY is not set".into()))?;
        Ok(Self::new(key, model))
    }

    /// Sends requests here instead (an OpenAI-compatible server).
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Sets the organization.
    pub fn organization(mut self, organization: impl Into<String>) -> Self {
        self.organization = Some(organization.into());
        self
    }

    /// Sends `max_tokens` instead of `max_completion_tokens`.
    pub fn legacy_max_tokens(mut self, legacy: bool) -> Self {
        self.legacy_max_tokens = legacy;
        self
    }
}

impl fmt::Debug for OpenAIConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAIConfig")
            .field("api_key", &"<redacted>")
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field("organization", &self.organization)
            .finish()
    }
}

/// OpenAI's Chat Completions API, or any server compatible with it.
pub struct OpenAI {
    client: reqwest::Client,
    config: OpenAIConfig,
}

impl OpenAI {
    /// A client for `config`; fails on an empty key or invalid settings.
    pub fn new(config: OpenAIConfig) -> Result<Self, ModelError> {
        if config.api_key.trim().is_empty() {
            return Err(ModelError::Config("openai api key is empty".into()));
        }
        if config.model.trim().is_empty() {
            return Err(ModelError::Config("openai model name is empty".into()));
        }
        Ok(Self {
            client: build_client()?,
            config,
        })
    }

    fn body(
        &self,
        prompt: &Prompt,
        tools: &[ToolDefinition],
        schema: Option<&Value>,
        stream: bool,
    ) -> Result<Value, ModelError> {
        let cfg = &prompt.prompt_config;
        let mut messages = Vec::new();
        if !cfg.system_prompt.is_empty() {
            messages.push(json!({ "role": "system", "content": cfg.system_prompt }));
        }
        for m in prompt.messages() {
            push_message(&mut messages, &m)?;
        }

        let mut body = json!({ "model": self.config.model, "messages": messages });
        if let Some(t) = cfg.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(n) = cfg.max_tokens {
            let key = if self.config.legacy_max_tokens {
                "max_tokens"
            } else {
                "max_completion_tokens"
            };
            body[key] = json!(n);
        }
        // `Off` is left out: only some reasoning models accept turning reasoning off, and they name it differently
        if let Some(level) = cfg.thinking.and_then(Thinking::level) {
            body["reasoning_effort"] = json!(level);
        }
        if !tools.is_empty() {
            body["tools"] = Value::Array(
                tools
                    .iter()
                    .map(|t| {
                        json!({ "type": "function", "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }})
                    })
                    .collect(),
            );
        }
        if let Some(schema) = schema {
            body["response_format"] = json!({
                "type": "json_schema",
                "json_schema": { "name": "response", "schema": schema, "strict": false },
            });
        }
        if stream {
            body["stream"] = json!(true);
            body["stream_options"] = json!({ "include_usage": true });
        }
        Ok(body)
    }

    async fn post(&self, body: &Value) -> Result<reqwest::Response, ModelError> {
        let url = format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let mut req = self
            .client
            .post(url)
            .bearer_auth(&self.config.api_key)
            .json(body);
        if let Some(org) = &self.config.organization {
            req = req.header("OpenAI-Organization", org);
        }
        check_status(req.send().await?).await
    }

    async fn chat(
        &self,
        prompt: &Prompt,
        tools: &[ToolDefinition],
        schema: Option<&Value>,
    ) -> Result<ChatResponse, ModelError> {
        let body = self.body(prompt, tools, schema, false)?;
        let cfg = &prompt.prompt_config;
        let value: Value = with_retry(cfg.timeout, cfg.max_retries, || async {
            Ok(self.post(&body).await?.json::<Value>().await?)
        })
        .await?;
        parse_response(&value)
    }
}

/// Content parts for a user message with attachments.
fn content_parts(text: &str, attachments: &[Attachment]) -> Result<Value, ModelError> {
    let mut parts = Vec::new();
    if !text.is_empty() {
        parts.push(json!({ "type": "text", "text": text }));
    }
    for a in attachments {
        parts.push(attachment_part(a)?);
    }
    Ok(Value::Array(parts))
}

fn attachment_part(a: &Attachment) -> Result<Value, ModelError> {
    match a.kind {
        AttachmentKind::Image => {
            Ok(json!({ "type": "image_url", "image_url": { "url": a.as_url() } }))
        }
        AttachmentKind::Document if a.bytes().is_some() => Ok(json!({ "type": "file", "file": {
            "filename": a.name.clone().unwrap_or_else(|| "document.pdf".into()),
            "file_data": a.as_url(),
        }})),
        AttachmentKind::Audio if a.bytes().is_some() => {
            let format = match a.mime_type.as_str() {
                "audio/wav" | "audio/x-wav" | "audio/wave" => "wav",
                "audio/mpeg" | "audio/mp3" => "mp3",
                other => {
                    return Err(ModelError::Unsupported(format!(
                        "openai takes wav or mp3 audio, not `{other}`"
                    )));
                }
            };
            Ok(
                json!({ "type": "input_audio", "input_audio": { "data": a.base64(), "format": format } }),
            )
        }
        _ => Err(ModelError::Unsupported(format!(
            "openai cannot fetch {:?} attachments from a URL; send the bytes",
            a.kind
        ))),
    }
}

fn push_message(out: &mut Vec<Value>, m: &Message) -> Result<(), ModelError> {
    out.push(message_json(m)?);
    // tool messages carry text only: what a tool returned as files follows as a user turn
    if m.role == Role::Tool && !m.attachments.is_empty() {
        let id = m.tool_call_id.as_deref().unwrap_or_default();
        out.push(json!({
            "role": "user",
            "content": content_parts(&format!("(files returned by tool call {id})"), &m.attachments)?,
        }));
    }
    Ok(())
}

fn message_json(m: &Message) -> Result<Value, ModelError> {
    Ok(match m.role {
        Role::System => json!({ "role": "system", "content": m.content }),
        Role::User if m.attachments.is_empty() => json!({ "role": "user", "content": m.content }),
        Role::User => {
            json!({ "role": "user", "content": content_parts(&m.content, &m.attachments)? })
        }
        Role::Assistant if m.tool_calls.is_empty() => {
            json!({ "role": "assistant", "content": m.content })
        }
        Role::Assistant => json!({
            "role": "assistant",
            "content": if m.content.is_empty() { Value::Null } else { json!(m.content) },
            "tool_calls": m.tool_calls.iter().map(|c| json!({
                "id": c.id,
                "type": "function",
                "function": { "name": c.name, "arguments": c.arguments.to_string() },
            })).collect::<Vec<_>>(),
        }),
        Role::Tool => json!({
            "role": "tool",
            "tool_call_id": m.tool_call_id.clone().unwrap_or_default(),
            "content": m.content,
        }),
    })
}

fn usage_of(v: &Value) -> TokenUsage {
    let get = |p: &str| v.pointer(p).and_then(Value::as_u64).unwrap_or(0);
    TokenUsage::new(get("/prompt_tokens"), get("/completion_tokens"))
        .with_reasoning_tokens(get("/completion_tokens_details/reasoning_tokens"))
        .with_cached_prompt_tokens(get("/prompt_tokens_details/cached_tokens"))
}

fn finish_reason(v: &Value) -> Option<FinishReason> {
    Some(match v.as_str()? {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "tool_calls" | "function_call" => FinishReason::ToolCalls,
        "content_filter" => FinishReason::ContentFilter,
        other => FinishReason::Other(other.to_owned()),
    })
}

/// Reasoning text some OpenAI-compatible servers return (`reasoning_content` from DeepSeek and vLLM,
/// `reasoning` from OpenRouter). OpenAI itself does not return reasoning on Chat Completions.
fn reasoning_text(v: &Value) -> Option<&str> {
    v.get("reasoning_content")
        .or_else(|| v.get("reasoning"))
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
}

fn parse_arguments(raw: &str) -> Result<Value, ModelError> {
    if raw.trim().is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_str(raw)
        .map_err(|e| ModelError::Serialization(format!("tool arguments are not valid JSON: {e}")))
}

fn parse_response(v: &Value) -> Result<ChatResponse, ModelError> {
    let message = v
        .pointer("/choices/0/message")
        .ok_or_else(|| ModelError::Provider {
            status: None,
            message: "response contained no choices".into(),
        })?;
    let mut tool_calls = Vec::new();
    for c in message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        tool_calls.push(ToolCall::new(
            c["id"].as_str().unwrap_or_default(),
            c["function"]["name"].as_str().unwrap_or_default(),
            parse_arguments(c["function"]["arguments"].as_str().unwrap_or(""))?,
        ));
    }
    let mut r = ChatResponse::new(
        message["content"].as_str().unwrap_or_default(),
        v["model"].as_str().unwrap_or_default(),
    )
    .with_usage(v.get("usage").map(usage_of).unwrap_or_default())
    .with_tool_calls(tool_calls)
    .with_reasoning(
        reasoning_text(message)
            .map(|t| vec![Reasoning::new("openai", t)])
            .unwrap_or_default(),
    );
    if let Some(f) = v
        .pointer("/choices/0/finish_reason")
        .and_then(finish_reason)
    {
        r = r.with_finish_reason(f);
    }
    Ok(r)
}

#[derive(Default)]
struct PartialCall {
    id: String,
    name: String,
    arguments: String,
}

#[async_trait]
impl LLM for OpenAI {
    fn provider(&self) -> &str {
        "openai"
    }

    fn model(&self) -> &str {
        &self.config.model
    }

    async fn run(&self, prompt: Prompt) -> Result<ChatResponse, ModelError> {
        self.chat(&prompt, &prompt.tools, None).await
    }

    async fn run_json(&self, prompt: Prompt, schema: Value) -> Result<ChatResponse, ModelError> {
        self.chat(&prompt, &[], Some(&schema)).await
    }

    /// The per-attempt timeout covers establishing the stream, not its full duration.
    async fn stream(&self, prompt: Prompt) -> Result<ChatStream, ModelError> {
        let body = self.body(&prompt, &prompt.tools, None, true)?;
        let cfg = &prompt.prompt_config;
        let resp = with_retry(cfg.timeout, cfg.max_retries, || self.post(&body)).await?;

        let events = sse_events(resp);
        let stream = try_stream! {
            futures_util::pin_mut!(events);
            let mut calls: BTreeMap<u64, PartialCall> = BTreeMap::new();
            let mut usage = None;
            let mut finish = None;
            let mut reasoning = String::new();
            while let Some(event) = events.next().await {
                let event = event?;
                if event.data.trim() == "[DONE]" {
                    break;
                }
                let v: Value = serde_json::from_str(&event.data)?;
                if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
                    usage = Some(usage_of(u));
                }
                let Some(choice) = v.pointer("/choices/0") else { continue };
                if let Some(f) = choice.get("finish_reason").and_then(finish_reason) {
                    finish = Some(f);
                }
                if let Some(delta) = choice.get("delta").and_then(reasoning_text) {
                    reasoning.push_str(delta);
                    yield StreamChunk::reasoning_text(delta);
                }
                if let Some(text) = choice.pointer("/delta/content").and_then(Value::as_str)
                    && !text.is_empty()
                {
                        yield StreamChunk::text(text);
                }
                for c in choice
                    .pointer("/delta/tool_calls")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let entry = calls.entry(c["index"].as_u64().unwrap_or(0)).or_default();
                    if let Some(id) = c["id"].as_str() { entry.id = id.to_owned(); }
                    if let Some(n) = c.pointer("/function/name").and_then(Value::as_str) {
                        entry.name.push_str(n);
                    }
                    if let Some(a) = c.pointer("/function/arguments").and_then(Value::as_str) {
                        entry.arguments.push_str(a);
                    }
                }
            }
            let mut tool_calls = Vec::new();
            for (_, c) in calls {
                tool_calls.push(ToolCall::new(c.id, c.name, parse_arguments(&c.arguments)?));
            }
            let mut last = StreamChunk::done(usage).with_tool_calls(tool_calls);
            if !reasoning.is_empty() {
                last = last.with_reasoning(vec![Reasoning::new("openai", reasoning)]);
            }
            if let Some(f) = finish {
                last = last.with_finish_reason(f);
            }
            yield last;
        };
        Ok(Box::pin(stream))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt::PromptConfig;

    fn client() -> OpenAI {
        OpenAI::new(OpenAIConfig::new("k", "gpt-test")).unwrap()
    }

    #[test]
    fn rejects_empty_credentials() {
        assert!(OpenAI::new(OpenAIConfig::new("", "m")).is_err());
        assert!(OpenAI::new(OpenAIConfig::new("k", " ")).is_err());
    }

    #[test]
    fn debug_redacts_api_key() {
        let s = format!("{:?}", OpenAIConfig::new("sk-secret", "m"));
        assert!(!s.contains("sk-secret"));
    }

    #[test]
    fn builds_body_with_history_tools_and_limits() {
        let prompt = Prompt::new(
            "next",
            PromptConfig::builder()
                .system_prompt("sys")
                .temperature(0.5)
                .max_tokens(64)
                .build(),
        )
        .with_history(vec![
            Message::user("q"),
            Message::assistant_tool_calls("", vec![ToolCall::new("c1", "f", json!({"a":1}))]),
            Message::tool_result("c1", "42"),
        ])
        .with_tools(vec![ToolDefinition::new(
            "f",
            "d",
            json!({"type":"object"}),
        )]);
        let body = client().body(&prompt, &prompt.tools, None, false).unwrap();

        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(
            body["messages"][2]["tool_calls"][0]["function"]["arguments"],
            "{\"a\":1}"
        );
        assert!(body["messages"][2]["content"].is_null());
        assert_eq!(body["messages"][3]["tool_call_id"], "c1");
        assert_eq!(body["messages"][4]["content"], "next");
        assert_eq!(body["temperature"], 0.5);
        assert_eq!(body["max_completion_tokens"], 64);
        assert_eq!(body["tools"][0]["function"]["name"], "f");
        assert!(body.get("stream").is_none());
    }

    #[test]
    fn parses_tool_call_response() {
        let v = json!({
            "model": "gpt-test",
            "choices": [{ "message": { "content": null, "tool_calls": [
                { "id": "c1", "type": "function",
                  "function": { "name": "f", "arguments": "{\"x\":2}" } }
            ]}}],
            "usage": { "prompt_tokens": 3, "completion_tokens": 4 }
        });
        let r = parse_response(&v).unwrap();
        assert_eq!(r.tool_calls[0].arguments, json!({"x":2}));
        assert_eq!(r.usage, TokenUsage::new(3, 4));
        assert_eq!(r.usage.total_tokens, 7);
        assert_eq!(r.finish_reason, None);
    }

    #[test]
    fn sends_attachments_as_content_parts_and_thinking_as_effort() {
        let png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let prompt = Prompt::new(
            "what is this?",
            PromptConfig::builder()
                .thinking(Thinking::Budget(10_000))
                .build(),
        )
        .with_attachments([
            Attachment::image(png, "image/png"),
            Attachment::document(b"%PDF-1.7".to_vec(), "application/pdf").named("a.pdf"),
        ]);
        let body = client().body(&prompt, &[], None, false).unwrap();
        let parts = &body["messages"][0]["content"];
        assert_eq!(parts[0]["text"], "what is this?");
        assert!(
            parts[1]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,iVBORw0KGgo")
        );
        assert_eq!(parts[2]["file"]["filename"], "a.pdf");
        assert_eq!(body["reasoning_effort"], "high");

        let off = Prompt::new("x", PromptConfig::builder().thinking(Thinking::Off).build());
        assert!(
            client()
                .body(&off, &[], None, false)
                .unwrap()
                .get("reasoning_effort")
                .is_none()
        );

        let url_doc =
            Prompt::new("x", PromptConfig::default()).with_attachments([Attachment::new(
                AttachmentKind::Document,
                "application/pdf",
                crate::prompt::AttachmentSource::Url("https://example.com/a.pdf".into()),
            )]);
        assert!(matches!(
            client().body(&url_doc, &[], None, false),
            Err(ModelError::Unsupported(_))
        ));
    }

    #[test]
    fn tool_attachments_follow_as_a_user_turn() {
        let png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let prompt = Prompt::new("next", PromptConfig::default()).with_history(vec![
            Message::tool_result("c1", "chart attached")
                .with_attachment(Attachment::image(png, "image/png")),
        ]);
        let body = client().body(&prompt, &[], None, false).unwrap();
        assert_eq!(body["messages"][0]["role"], "tool");
        assert_eq!(body["messages"][1]["role"], "user");
        assert_eq!(body["messages"][1]["content"][1]["type"], "image_url");
    }

    #[test]
    fn parses_reasoning_usage_details_and_finish_reason() {
        let v = json!({
            "model": "deepseek-reasoner",
            "choices": [{ "finish_reason": "length", "message": {
                "content": "4", "reasoning_content": "2+2 is 4" } }],
            "usage": { "prompt_tokens": 10, "completion_tokens": 20,
                       "completion_tokens_details": { "reasoning_tokens": 15 },
                       "prompt_tokens_details": { "cached_tokens": 8 } }
        });
        let r = parse_response(&v).unwrap();
        assert_eq!(r.reasoning[0].text, "2+2 is 4");
        assert_eq!(r.reasoning[0].provider, "openai");
        assert_eq!(r.usage.reasoning_tokens, 15);
        assert_eq!(r.usage.cached_prompt_tokens, 8);
        assert_eq!(r.finish_reason, Some(FinishReason::Length));
    }
}
