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

const PROVIDER: &str = "anthropic";

/// Name of the synthetic tool used by [`AnthropicJsonMode::ForcedTool`].
const JSON_TOOL: &str = "respond";

/// Beta that lets a request drop thinking blocks whose conversation prefix changed instead of failing.
const BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";

/// How [`Thinking`] is sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum AnthropicThinking {
    /// `thinking: {type: "adaptive"}` with `output_config.effort` set from the level. For current models.
    #[default]
    Adaptive,
    /// `thinking: {type: "enabled", budget_tokens: n}`. For older models (Claude Haiku 4.5 and earlier) that do
    /// not accept adaptive thinking; current models reject it.
    Budget,
}

/// How [`LLM::run_json`] gets JSON that matches the schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum AnthropicJsonMode {
    /// Structured outputs (`output_config.format`). The schema is adapted to what the API accepts (objects closed
    /// with `additionalProperties: false`; numeric, length and unknown `format` constraints removed), so check
    /// those constraints yourself if they matter.
    #[default]
    OutputFormat,
    /// A forced call to a synthetic tool. For older models without structured outputs; current models reject
    /// forced tool use, and it cannot be combined with thinking.
    ForcedTool,
}

/// Settings for [`Anthropic`].
#[derive(Clone)]
#[non_exhaustive]
pub struct AnthropicConfig {
    /// The API key. Read it from the environment ([`from_env`](Self::from_env)) or a secret store.
    pub api_key: String,
    /// The model's name.
    pub model: String,
    /// The API root (default `https://api.anthropic.com`).
    pub base_url: String,
    /// The `anthropic-version` header.
    pub api_version: String,
    /// The API requires `max_tokens`; used when the prompt does not set one.
    pub default_max_tokens: u32,
    /// How thinking is requested.
    pub thinking_style: AnthropicThinking,
    /// `thinking.display` sent with adaptive thinking: `"summarized"` (default) returns readable summaries of the
    /// reasoning, `None` leaves the model default (on current models, empty text with only a signature).
    pub thinking_display: Option<String>,
    /// How JSON output is obtained.
    pub json_mode: AnthropicJsonMode,
    /// Ask the API to drop, rather than reject, replayed thinking blocks whose earlier conversation changed
    /// (system prompt, tools or messages edited, for example by trimming history). Sends adaptive thinking on
    /// every request. Default off.
    pub drop_stale_thinking: bool,
    /// Extra `anthropic-beta` values.
    pub betas: Vec<String>,
}

impl AnthropicConfig {
    /// Settings for `model` with `api_key` and the defaults.
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            model: model.into(),
            base_url: "https://api.anthropic.com".into(),
            api_version: "2023-06-01".into(),
            default_max_tokens: 16_000,
            thinking_style: AnthropicThinking::default(),
            thinking_display: Some("summarized".into()),
            json_mode: AnthropicJsonMode::default(),
            drop_stale_thinking: false,
            betas: vec![],
        }
    }

    /// Reads `ANTHROPIC_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self, ModelError> {
        let key = std::env::var("ANTHROPIC_API_KEY")
            .map_err(|_| ModelError::Config("ANTHROPIC_API_KEY is not set".into()))?;
        Ok(Self::new(key, model))
    }

    /// Sends requests here instead.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// `max_tokens` when the prompt sets none (default 16 000).
    pub fn default_max_tokens(mut self, n: u32) -> Self {
        self.default_max_tokens = n;
        self
    }

    /// How thinking is requested.
    pub fn thinking_style(mut self, style: AnthropicThinking) -> Self {
        self.thinking_style = style;
        self
    }

    /// `thinking.display`; `None` leaves the model default.
    pub fn thinking_display(mut self, display: Option<&str>) -> Self {
        self.thinking_display = display.map(str::to_owned);
        self
    }

    /// How JSON output is obtained.
    pub fn json_mode(mut self, mode: AnthropicJsonMode) -> Self {
        self.json_mode = mode;
        self
    }

    /// Drops rather than rejects stale replayed thinking.
    pub fn drop_stale_thinking(mut self, drop: bool) -> Self {
        self.drop_stale_thinking = drop;
        self
    }

    /// Adds an `anthropic-beta` value.
    pub fn beta(mut self, beta: impl Into<String>) -> Self {
        self.betas.push(beta.into());
        self
    }
}

impl fmt::Debug for AnthropicConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnthropicConfig")
            .field("api_key", &"<redacted>")
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field("api_version", &self.api_version)
            .field("thinking_style", &self.thinking_style)
            .field("json_mode", &self.json_mode)
            .finish()
    }
}

/// Claude, through the Messages API.
///
/// Reasoning is kept the way the API requires: thinking blocks (with their signatures) and the exact order of
/// the reply's content blocks travel back in [`ChatResponse::reasoning`] and [`ChatResponse::provider_data`],
/// and are replayed unchanged as long as the turn's text and tool calls are unchanged.
pub struct Anthropic {
    client: reqwest::Client,
    config: AnthropicConfig,
}

impl Anthropic {
    /// A client for `config`; fails on an empty key or invalid settings.
    pub fn new(config: AnthropicConfig) -> Result<Self, ModelError> {
        if config.api_key.trim().is_empty() {
            return Err(ModelError::Config("anthropic api key is empty".into()));
        }
        if config.model.trim().is_empty() {
            return Err(ModelError::Config("anthropic model name is empty".into()));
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
        json_schema: Option<&Value>,
        stream: bool,
    ) -> Result<Value, ModelError> {
        let cfg = &prompt.prompt_config;
        let mut max_tokens = cfg.max_tokens.unwrap_or(self.config.default_max_tokens);
        let mut body = json!({
            "model": self.config.model,
            "messages": messages_json(&prompt.messages())?,
        });
        if !cfg.system_prompt.is_empty() {
            body["system"] = json!(cfg.system_prompt);
        }
        if let Some(t) = cfg.temperature {
            body["temperature"] = json!(t);
        }

        let mut output_config = serde_json::Map::new();
        let thinking = cfg.thinking.filter(|t| *t != Thinking::Off);
        match (self.config.thinking_style, thinking) {
            (AnthropicThinking::Adaptive, Some(t)) => {
                body["thinking"] = self.adaptive();
                if let Some(level) = t.level() {
                    output_config.insert("effort".into(), json!(level));
                }
            }
            (AnthropicThinking::Adaptive, None) if self.config.drop_stale_thinking => {
                body["thinking"] = self.adaptive();
            }
            (AnthropicThinking::Budget, Some(t)) => {
                let budget = t.budget_tokens().unwrap_or(1_024).max(1_024);
                // the budget is part of max_tokens and must be smaller than it
                if max_tokens <= budget {
                    max_tokens = budget + self.config.default_max_tokens;
                }
                body["thinking"] = json!({ "type": "enabled", "budget_tokens": budget });
            }
            _ => {}
        }
        body["max_tokens"] = json!(max_tokens);

        match (json_schema, self.config.json_mode) {
            (Some(schema), AnthropicJsonMode::OutputFormat) => {
                output_config.insert(
                    "format".into(),
                    json!({ "type": "json_schema", "schema": strict_schema(schema) }),
                );
            }
            (Some(schema), AnthropicJsonMode::ForcedTool) => {
                let mut schema = schema.clone();
                if let Some(obj) = schema.as_object_mut() {
                    obj.remove("$schema");
                }
                body["tools"] = json!([{
                    "name": JSON_TOOL,
                    "description": "Respond with the final answer in the required structure.",
                    "input_schema": schema,
                }]);
                body["tool_choice"] = json!({ "type": "tool", "name": JSON_TOOL });
            }
            (None, _) if !tools.is_empty() => {
                body["tools"] = Value::Array(
                    tools
                        .iter()
                        .map(|t| {
                            json!({
                                "name": t.name,
                                "description": t.description,
                                "input_schema": t.parameters,
                            })
                        })
                        .collect(),
                );
            }
            _ => {}
        }
        if !output_config.is_empty() {
            body["output_config"] = Value::Object(output_config);
        }
        if stream {
            body["stream"] = json!(true);
        }
        Ok(body)
    }

    fn adaptive(&self) -> Value {
        let mut t = json!({ "type": "adaptive" });
        if let Some(d) = &self.config.thinking_display {
            t["display"] = json!(d);
        }
        if self.config.drop_stale_thinking {
            t["block_binding"] = json!({ "prefix_mismatch_behavior": "drop_block" });
        }
        t
    }

    fn betas(&self) -> Vec<&str> {
        let mut betas: Vec<&str> = self.config.betas.iter().map(String::as_str).collect();
        if self.config.drop_stale_thinking
            && self.config.thinking_style == AnthropicThinking::Adaptive
        {
            betas.push(BINDING_BETA);
        }
        betas
    }

    async fn post(&self, body: &Value) -> Result<reqwest::Response, ModelError> {
        let url = format!("{}/v1/messages", self.config.base_url.trim_end_matches('/'));
        let mut req = self
            .client
            .post(url)
            .header("x-api-key", &self.config.api_key)
            .header("anthropic-version", &self.config.api_version)
            .json(body);
        let betas = self.betas();
        if !betas.is_empty() {
            req = req.header("anthropic-beta", betas.join(","));
        }
        check_status(req.send().await?).await
    }

    async fn chat(
        &self,
        prompt: &Prompt,
        tools: &[ToolDefinition],
        json_schema: Option<&Value>,
    ) -> Result<ChatResponse, ModelError> {
        let body = self.body(prompt, tools, json_schema, false)?;
        let cfg = &prompt.prompt_config;
        let value: Value = with_retry(cfg.timeout, cfg.max_retries, || async {
            Ok(self.post(&body).await?.json::<Value>().await?)
        })
        .await?;
        let mut response = parse_response(&value)?;
        if json_schema.is_some() && self.config.json_mode == AnthropicJsonMode::ForcedTool {
            // the forced tool call carries the structured answer
            let call = response
                .tool_calls
                .into_iter()
                .find(|c| c.name == JSON_TOOL)
                .ok_or_else(|| ModelError::Provider {
                    status: None,
                    message: "model did not return structured output".into(),
                })?;
            response.text = call.arguments.to_string();
            response.tool_calls = vec![];
            response.provider_data = None;
        }
        Ok(response)
    }
}

/// Adapts a JSON schema to what structured outputs accept: every object closed, unsupported constraints removed.
fn strict_schema(schema: &Value) -> Value {
    const DROP: &[&str] = &[
        "$schema",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "maxItems",
        "uniqueItems",
    ];
    const FORMATS: &[&str] = &[
        "date-time",
        "time",
        "date",
        "duration",
        "email",
        "hostname",
        "uri",
        "ipv4",
        "ipv6",
        "uuid",
    ];
    match schema {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                match k.as_str() {
                    k if DROP.contains(&k) => {}
                    "format" if !v.as_str().is_some_and(|f| FORMATS.contains(&f)) => {}
                    "minItems" if v.as_u64().is_some_and(|n| n > 1) => {}
                    // values, not schemas
                    "enum" | "const" | "default" | "examples" => {
                        out.insert(k.to_owned(), v.clone());
                    }
                    // property names, not schemas: keep the keys, adapt the values
                    "properties" | "$defs" | "definitions" => {
                        let inner = v
                            .as_object()
                            .map(|o| {
                                o.iter()
                                    .map(|(n, s)| (n.clone(), strict_schema(s)))
                                    .collect()
                            })
                            .unwrap_or_default();
                        out.insert(k.to_owned(), Value::Object(inner));
                    }
                    _ => {
                        out.insert(k.clone(), strict_schema(v));
                    }
                }
            }
            let is_object = out.get("type").is_some_and(|t| {
                t == "object"
                    || t.as_array()
                        .is_some_and(|a| a.iter().any(|x| x == "object"))
            }) || out.contains_key("properties");
            if is_object {
                out.insert("additionalProperties".into(), json!(false));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(strict_schema).collect()),
        other => other.clone(),
    }
}

fn attachment_block(a: &Attachment) -> Result<Value, ModelError> {
    let source = match (a.kind, a.bytes(), a.url()) {
        (_, _, Some(url)) => json!({ "type": "url", "url": url }),
        (AttachmentKind::Document, Some(bytes), _) if a.mime_type == "text/plain" => json!({
            "type": "text",
            "media_type": "text/plain",
            "data": String::from_utf8_lossy(bytes),
        }),
        (_, Some(_), _) => json!({
            "type": "base64",
            "media_type": a.mime_type,
            "data": a.base64().unwrap_or_default(),
        }),
        _ => {
            return Err(ModelError::Unsupported(
                "the attachment has no content".into(),
            ));
        }
    };
    match a.kind {
        AttachmentKind::Image => Ok(json!({ "type": "image", "source": source })),
        AttachmentKind::Document => {
            let mut block = json!({ "type": "document", "source": source });
            if let Some(name) = &a.name {
                block["title"] = json!(name);
            }
            Ok(block)
        }
        _ => Err(ModelError::Unsupported(format!(
            "anthropic does not take {:?} attachments",
            a.kind
        ))),
    }
}

/// The content blocks an earlier reply had, if the turn still says the same thing.
fn replayable(m: &Message) -> Option<&Vec<Value>> {
    let blocks = m.provider_data_for(PROVIDER)?.get("content")?.as_array()?;
    let text: String = blocks
        .iter()
        .filter(|b| b["type"] == "text")
        .filter_map(|b| b["text"].as_str())
        .collect();
    let calls: Vec<(&str, &str, &Value)> = blocks
        .iter()
        .filter(|b| b["type"] == "tool_use")
        .map(|b| {
            (
                b["id"].as_str().unwrap_or_default(),
                b["name"].as_str().unwrap_or_default(),
                &b["input"],
            )
        })
        .collect();
    let same_calls = calls.len() == m.tool_calls.len()
        && calls
            .iter()
            .zip(&m.tool_calls)
            .all(|((id, name, input), c)| *id == c.id && *name == c.name && **input == c.arguments);
    (text == m.content && same_calls).then_some(blocks)
}

fn reasoning_block(r: &Reasoning) -> Option<Value> {
    if r.provider != PROVIDER {
        return None;
    }
    Some(if r.redacted {
        json!({ "type": "redacted_thinking", "data": r.signature.clone().unwrap_or_default() })
    } else {
        json!({ "type": "thinking", "thinking": r.text, "signature": r.signature.clone()? })
    })
}

fn messages_json(messages: &[Message]) -> Result<Vec<Value>, ModelError> {
    let mut out: Vec<Value> = Vec::new();
    for m in messages {
        match m.role {
            // Anthropic takes the system prompt as a top-level field.
            Role::System => {}
            Role::User if m.attachments.is_empty() => {
                out.push(json!({ "role": "user", "content": m.content }));
            }
            Role::User => {
                // documents and images read best before the question about them
                let mut blocks = m
                    .attachments
                    .iter()
                    .map(attachment_block)
                    .collect::<Result<Vec<_>, _>>()?;
                if !m.content.is_empty() {
                    blocks.push(json!({ "type": "text", "text": m.content }));
                }
                out.push(json!({ "role": "user", "content": blocks }));
            }
            Role::Assistant => {
                let blocks = match replayable(m) {
                    Some(raw) => raw.clone(),
                    None => {
                        let mut blocks: Vec<Value> =
                            m.reasoning.iter().filter_map(reasoning_block).collect();
                        if !m.content.is_empty() {
                            blocks.push(json!({ "type": "text", "text": m.content }));
                        }
                        for c in &m.tool_calls {
                            blocks.push(json!({
                                "type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments,
                            }));
                        }
                        blocks
                    }
                };
                if !blocks.is_empty() {
                    out.push(json!({ "role": "assistant", "content": blocks }));
                }
            }
            Role::Tool => {
                let content = if m.attachments.is_empty() {
                    json!(m.content)
                } else {
                    let mut blocks = vec![json!({ "type": "text", "text": m.content })];
                    for a in &m.attachments {
                        blocks.push(attachment_block(a)?);
                    }
                    Value::Array(blocks)
                };
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id.clone().unwrap_or_default(),
                    "content": content,
                });
                // consecutive results answer one assistant turn: keep them in one user message
                let merged = out.last_mut().and_then(|last| {
                    let is_results = last["role"] == "user"
                        && last["content"]
                            .as_array()
                            .is_some_and(|a| a.first().is_some_and(|b| b["type"] == "tool_result"));
                    is_results.then(|| last["content"].as_array_mut()).flatten()
                });
                match merged {
                    Some(blocks) => blocks.push(block),
                    None => out.push(json!({ "role": "user", "content": [block] })),
                }
            }
        }
    }
    Ok(out)
}

/// `input_tokens` excludes cached input; the prompt total includes it.
fn usage_of(v: &Value) -> TokenUsage {
    let get = |k| v.get(k).and_then(Value::as_u64).unwrap_or(0);
    let cache_read = get("cache_read_input_tokens");
    TokenUsage::new(
        get("input_tokens") + cache_read + get("cache_creation_input_tokens"),
        get("output_tokens"),
    )
    .with_cached_prompt_tokens(cache_read)
}

fn finish_reason(v: &Value) -> Option<FinishReason> {
    Some(match v.as_str()? {
        "end_turn" | "stop_sequence" => FinishReason::Stop,
        "max_tokens" | "model_context_window_exceeded" => FinishReason::Length,
        "tool_use" => FinishReason::ToolCalls,
        "refusal" => FinishReason::ContentFilter,
        other => FinishReason::Other(other.to_owned()),
    })
}

/// Text, tool calls, reasoning and (when the layout is more than text plus tool calls) the raw blocks.
struct Parsed {
    text: String,
    tool_calls: Vec<ToolCall>,
    reasoning: Vec<Reasoning>,
    provider_data: Option<Value>,
}

fn parse_blocks(blocks: Vec<Value>) -> Parsed {
    let mut p = Parsed {
        text: String::new(),
        tool_calls: vec![],
        reasoning: vec![],
        provider_data: None,
    };
    let mut texts = 0;
    let mut plain = true;
    for b in &blocks {
        match b["type"].as_str() {
            Some("text") => {
                texts += 1;
                p.text.push_str(b["text"].as_str().unwrap_or_default());
                plain &= b.get("citations").is_none();
            }
            Some("tool_use") => p.tool_calls.push(ToolCall::new(
                b["id"].as_str().unwrap_or_default(),
                b["name"].as_str().unwrap_or_default(),
                b["input"].clone(),
            )),
            Some("thinking") => {
                plain = false;
                let mut r = Reasoning::new(PROVIDER, b["thinking"].as_str().unwrap_or_default());
                if let Some(sig) = b["signature"].as_str() {
                    r = r.signed(sig);
                }
                p.reasoning.push(r);
            }
            Some("redacted_thinking") => {
                plain = false;
                p.reasoning.push(Reasoning::redacted(
                    PROVIDER,
                    b["data"].as_str().unwrap_or_default(),
                ));
            }
            _ => plain = false,
        }
    }
    if !plain || texts > 1 {
        p.provider_data = Some(json!({ "provider": PROVIDER, "content": blocks }));
    }
    p
}

fn parse_response(v: &Value) -> Result<ChatResponse, ModelError> {
    let blocks = v["content"]
        .as_array()
        .ok_or_else(|| ModelError::Provider {
            status: None,
            message: "response contained no content".into(),
        })?
        .clone();
    let p = parse_blocks(blocks);
    let mut r = ChatResponse::new(p.text, v["model"].as_str().unwrap_or_default())
        .with_usage(v.get("usage").map(usage_of).unwrap_or_default())
        .with_tool_calls(p.tool_calls)
        .with_reasoning(p.reasoning);
    if let Some(f) = finish_reason(&v["stop_reason"]) {
        r = r.with_finish_reason(f);
    }
    if let Some(d) = p.provider_data {
        r = r.with_provider_data(d);
    }
    Ok(r)
}

/// A content block being streamed.
enum Open {
    Text(String),
    Tool {
        id: String,
        name: String,
        json: String,
    },
    Thinking {
        text: String,
        signature: String,
    },
    Other(Value),
}

impl Open {
    fn start(block: &Value) -> Self {
        let s = |k: &str| block[k].as_str().unwrap_or_default().to_owned();
        match block["type"].as_str() {
            Some("text") => Open::Text(s("text")),
            Some("tool_use") => Open::Tool {
                id: s("id"),
                name: s("name"),
                json: String::new(),
            },
            Some("thinking") => Open::Thinking {
                text: s("thinking"),
                signature: s("signature"),
            },
            _ => Open::Other(block.clone()),
        }
    }

    fn finish(self) -> Result<Value, ModelError> {
        Ok(match self {
            Open::Text(text) => json!({ "type": "text", "text": text }),
            Open::Tool { id, name, json } => {
                let input = if json.trim().is_empty() {
                    json!({})
                } else {
                    serde_json::from_str(&json).map_err(|e| {
                        ModelError::Serialization(format!("tool arguments are not valid JSON: {e}"))
                    })?
                };
                json!({ "type": "tool_use", "id": id, "name": name, "input": input })
            }
            Open::Thinking { text, signature } => {
                json!({ "type": "thinking", "thinking": text, "signature": signature })
            }
            Open::Other(block) => block,
        })
    }
}

#[async_trait]
impl LLM for Anthropic {
    fn provider(&self) -> &str {
        PROVIDER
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
            let mut open: BTreeMap<u64, Open> = BTreeMap::new();
            let mut done: BTreeMap<u64, Value> = BTreeMap::new();
            let mut usage = TokenUsage::default();
            let mut finish = None;
            while let Some(event) = events.next().await {
                let event = event?;
                let v: Value = serde_json::from_str(&event.data)?;
                let index = v["index"].as_u64().unwrap_or(0);
                match v["type"].as_str().unwrap_or_default() {
                    "message_start" => {
                        usage = usage_of(&v["message"]["usage"]);
                    }
                    "content_block_start" => {
                        open.insert(index, Open::start(&v["content_block"]));
                    }
                    "content_block_delta" => {
                        let delta = &v["delta"];
                        let piece = |k: &str| delta[k].as_str().unwrap_or_default().to_owned();
                        match (open.get_mut(&index), delta["type"].as_str()) {
                            (Some(Open::Text(text)), Some("text_delta")) => {
                                let d = piece("text");
                                text.push_str(&d);
                                if !d.is_empty() {
                                    yield StreamChunk::text(d);
                                }
                            }
                            (Some(Open::Tool { json, .. }), Some("input_json_delta")) => {
                                json.push_str(&piece("partial_json"));
                            }
                            (Some(Open::Thinking { text, .. }), Some("thinking_delta")) => {
                                let d = piece("thinking");
                                text.push_str(&d);
                                if !d.is_empty() {
                                    yield StreamChunk::reasoning_text(d);
                                }
                            }
                            (Some(Open::Thinking { signature, .. }), Some("signature_delta")) => {
                                signature.push_str(&piece("signature"));
                            }
                            _ => {}
                        }
                    }
                    "content_block_stop" => {
                        if let Some(block) = open.remove(&index) {
                            let block = block.finish()?;
                            if block["type"] == "tool_use" {
                                yield StreamChunk::tool_calls(vec![ToolCall::new(
                                    block["id"].as_str().unwrap_or_default(),
                                    block["name"].as_str().unwrap_or_default(),
                                    block["input"].clone(),
                                )]);
                            }
                            done.insert(index, block);
                        }
                    }
                    "message_delta" => {
                        if let Some(n) = v.pointer("/usage/output_tokens").and_then(Value::as_u64) {
                            usage.completion_tokens = n;
                            usage.total_tokens = usage.prompt_tokens + n;
                        }
                        if let Some(f) = v.pointer("/delta/stop_reason").and_then(finish_reason) {
                            finish = Some(f);
                        }
                    }
                    "message_stop" => break,
                    "error" => {
                        let msg = v.pointer("/error/message").and_then(Value::as_str)
                            .unwrap_or("unknown stream error");
                        Err(ModelError::Stream(msg.to_owned()))?;
                    }
                    _ => {}
                }
            }
            // tool calls were sent as they completed; the last chunk carries the rest
            let parsed = parse_blocks(done.into_values().collect());
            let mut last = StreamChunk::done(Some(usage)).with_reasoning(parsed.reasoning);
            if let Some(f) = finish {
                last = last.with_finish_reason(f);
            }
            if let Some(d) = parsed.provider_data {
                last = last.with_provider_data(d);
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

    fn client() -> Anthropic {
        Anthropic::new(AnthropicConfig::new("k", "claude-test")).unwrap()
    }

    fn png() -> Vec<u8> {
        vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
    }

    #[test]
    fn rejects_empty_credentials() {
        assert!(Anthropic::new(AnthropicConfig::new("", "m")).is_err());
    }

    #[test]
    fn debug_redacts_api_key() {
        assert!(!format!("{:?}", AnthropicConfig::new("sk-secret", "m")).contains("sk-secret"));
    }

    #[test]
    fn merges_consecutive_tool_results_and_skips_empty_turns() {
        let msgs = vec![
            Message::user("q"),
            Message::assistant_tool_calls(
                "",
                vec![
                    ToolCall::new("a", "f", json!({})),
                    ToolCall::new("b", "g", json!({})),
                ],
            ),
            Message::tool_result("a", "1"),
            Message::tool_result("b", "2"),
            Message::assistant(""),
        ];
        let out = messages_json(&msgs).unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(out[1]["content"][0]["type"], "tool_use");
        assert_eq!(out[2]["content"].as_array().unwrap().len(), 2);
        assert_eq!(out[2]["content"][1]["tool_use_id"], "b");
    }

    #[test]
    fn body_uses_top_level_system_and_default_max_tokens() {
        let prompt = Prompt::new("hi", PromptConfig::builder().system_prompt("sys").build());
        let body = client().body(&prompt, &[], None, false).unwrap();
        assert_eq!(body["system"], "sys");
        assert_eq!(body["max_tokens"], 16_000);
        assert_eq!(body["messages"][0]["content"], "hi");
        assert!(body.get("thinking").is_none());
        assert!(body.get("output_config").is_none());
    }

    #[test]
    fn json_mode_uses_structured_outputs_with_a_closed_schema() {
        let prompt = Prompt::new("hi", PromptConfig::default());
        let schema = json!({
            "$schema": "x",
            "type": "object",
            "properties": {
                "n": { "type": "integer", "format": "int64", "minimum": 0 },
                "when": { "type": "string", "format": "date-time" },
                "tags": { "type": "array", "items": { "type": "object", "properties": {} }, "maxItems": 3 },
                "properties": { "type": "string" }
            },
            "$defs": { "Inner": { "type": "object", "properties": { "x": { "type": "string" } } } }
        });
        let body = client().body(&prompt, &[], Some(&schema), false).unwrap();
        assert!(body.get("tool_choice").is_none());
        let s = &body["output_config"]["format"]["schema"];
        assert_eq!(body["output_config"]["format"]["type"], "json_schema");
        assert!(s.get("$schema").is_none());
        assert_eq!(s["additionalProperties"], false);
        assert!(s["properties"]["n"].get("format").is_none());
        assert!(s["properties"]["n"].get("minimum").is_none());
        assert_eq!(s["properties"]["when"]["format"], "date-time");
        assert_eq!(
            s["properties"]["tags"]["items"]["additionalProperties"],
            false
        );
        assert!(s["properties"]["tags"].get("maxItems").is_none());
        assert_eq!(
            s["properties"]["properties"]["type"], "string",
            "a property may be called `properties`"
        );
        assert_eq!(s["$defs"]["Inner"]["additionalProperties"], false);
    }

    #[test]
    fn forced_tool_json_mode_for_older_models() {
        let c =
            Anthropic::new(AnthropicConfig::new("k", "m").json_mode(AnthropicJsonMode::ForcedTool))
                .unwrap();
        let prompt = Prompt::new("hi", PromptConfig::default());
        let schema = json!({ "$schema": "x", "type": "object" });
        let body = c.body(&prompt, &[], Some(&schema), false).unwrap();
        assert_eq!(body["tool_choice"]["name"], JSON_TOOL);
        assert!(body["tools"][0]["input_schema"].get("$schema").is_none());
    }

    #[test]
    fn thinking_is_adaptive_with_effort_or_a_budget_for_older_models() {
        let prompt = Prompt::new(
            "hi",
            PromptConfig::builder().thinking(Thinking::High).build(),
        );
        let body = client().body(&prompt, &[], None, false).unwrap();
        assert_eq!(
            body["thinking"],
            json!({ "type": "adaptive", "display": "summarized" })
        );
        assert_eq!(body["output_config"]["effort"], "high");

        let off = Prompt::new(
            "hi",
            PromptConfig::builder().thinking(Thinking::Off).build(),
        );
        assert!(
            client()
                .body(&off, &[], None, false)
                .unwrap()
                .get("thinking")
                .is_none()
        );

        let old = Anthropic::new(
            AnthropicConfig::new("k", "m").thinking_style(AnthropicThinking::Budget),
        )
        .unwrap();
        let p = Prompt::new(
            "hi",
            PromptConfig::builder()
                .thinking(Thinking::Budget(20_000))
                .max_tokens(8_000)
                .build(),
        );
        let body = old.body(&p, &[], None, false).unwrap();
        assert_eq!(
            body["thinking"],
            json!({ "type": "enabled", "budget_tokens": 20_000 })
        );
        assert!(body["max_tokens"].as_u64().unwrap() > 20_000);
        assert!(body.get("output_config").is_none());
    }

    #[test]
    fn drop_stale_thinking_sets_binding_and_beta() {
        let c = Anthropic::new(AnthropicConfig::new("k", "m").drop_stale_thinking(true)).unwrap();
        let body = c
            .body(
                &Prompt::new("hi", PromptConfig::default()),
                &[],
                None,
                false,
            )
            .unwrap();
        assert_eq!(
            body["thinking"]["block_binding"]["prefix_mismatch_behavior"],
            "drop_block"
        );
        assert_eq!(c.betas(), vec![BINDING_BETA]);
    }

    #[test]
    fn attachments_become_blocks_before_the_text() {
        let prompt = Prompt::new("what is this?", PromptConfig::default()).with_attachments([
            Attachment::image(png(), "image/png"),
            Attachment::document(b"%PDF-1.7".to_vec(), "application/pdf").named("report.pdf"),
            Attachment::image_url("https://example.com/cat.jpg"),
        ]);
        let body = client().body(&prompt, &[], None, false).unwrap();
        let c = &body["messages"][0]["content"];
        assert_eq!(c[0]["type"], "image");
        assert_eq!(c[0]["source"]["media_type"], "image/png");
        assert_eq!(c[1]["type"], "document");
        assert_eq!(c[1]["title"], "report.pdf");
        assert_eq!(
            c[2]["source"],
            json!({ "type": "url", "url": "https://example.com/cat.jpg" })
        );
        assert_eq!(c[3]["text"], "what is this?");

        let audio = Prompt::new("x", PromptConfig::default())
            .with_attachments([Attachment::audio(b"RIFF".to_vec(), "audio/wav")]);
        assert!(matches!(
            client().body(&audio, &[], None, false),
            Err(ModelError::Unsupported(_))
        ));
    }

    #[test]
    fn tool_results_carry_images() {
        let msgs = vec![
            Message::tool_result("t1", "the chart")
                .with_attachment(Attachment::image(png(), "image/png")),
        ];
        let out = messages_json(&msgs).unwrap();
        let content = &out[0]["content"][0]["content"];
        assert_eq!(content[0]["text"], "the chart");
        assert_eq!(content[1]["type"], "image");
    }

    fn interleaved_reply() -> Value {
        json!({
            "model": "claude-test",
            "stop_reason": "tool_use",
            "content": [
                { "type": "thinking", "thinking": "plan", "signature": "s1" },
                { "type": "text", "text": "Checking." },
                { "type": "thinking", "thinking": "", "signature": "s2" },
                { "type": "tool_use", "id": "toolu_1", "name": "f", "input": { "x": 1 } },
                { "type": "redacted_thinking", "data": "enc" },
                { "type": "tool_use", "id": "toolu_2", "name": "g", "input": {} }
            ],
            "usage": { "input_tokens": 5, "output_tokens": 6, "cache_read_input_tokens": 100,
                       "cache_creation_input_tokens": 10 }
        })
    }

    #[test]
    fn parses_reasoning_usage_and_stop_reason() {
        let r = parse_response(&interleaved_reply()).unwrap();
        assert_eq!(r.text, "Checking.");
        assert_eq!(r.tool_calls.len(), 2);
        assert_eq!(r.reasoning.len(), 3);
        assert_eq!(r.reasoning[0].signature.as_deref(), Some("s1"));
        assert_eq!(
            r.reasoning[1].text, "",
            "empty thinking blocks are kept: the signature carries them"
        );
        assert!(r.reasoning[2].redacted);
        assert_eq!(r.usage.prompt_tokens, 115);
        assert_eq!(r.usage.cached_prompt_tokens, 100);
        assert_eq!(r.finish_reason, Some(FinishReason::ToolCalls));
        assert!(r.provider_data.is_some());

        let plain = parse_response(
            &json!({ "content": [{ "type": "text", "text": "hi" }], "stop_reason": "refusal" }),
        )
        .unwrap();
        assert!(
            plain.provider_data.is_none(),
            "plain replies need nothing extra"
        );
        assert_eq!(plain.finish_reason, Some(FinishReason::ContentFilter));
    }

    #[test]
    fn replays_the_exact_blocks_while_the_turn_is_unchanged() {
        let reply = interleaved_reply();
        let r = parse_response(&reply).unwrap();
        let out = messages_json(&[Message::user("q"), r.to_message()]).unwrap();
        assert_eq!(
            out[1]["content"], reply["content"],
            "same blocks, same order"
        );

        // an edited turn is rebuilt from its parts, reasoning first
        let mut edited = r.to_message();
        edited.content = "Changed.".into();
        let out = messages_json(&[edited]).unwrap();
        let types: Vec<&str> = out[0]["content"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b["type"].as_str().unwrap())
            .collect();
        assert_eq!(
            types,
            [
                "thinking",
                "thinking",
                "redacted_thinking",
                "text",
                "tool_use",
                "tool_use"
            ]
        );

        // reasoning from another provider is never sent
        let foreign =
            Message::assistant("x").with_reasoning(vec![Reasoning::new("openai", "t").signed("s")]);
        let out = messages_json(&[foreign]).unwrap();
        assert_eq!(out[0]["content"].as_array().unwrap().len(), 1);
    }
}
