use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use async_stream::try_stream;
use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::error::ModelError;
use crate::gcp::{TokenProvider, default_credentials};
use crate::http::{build_client, check_status, sse_events};
use crate::llm::LLM;
use crate::prompt::{Attachment, Message, Prompt, Reasoning, Role, Thinking};
use crate::reliability::with_retry;
use crate::response::{ChatResponse, ChatStream, FinishReason, StreamChunk, TokenUsage};
use crate::tool::{ToolCall, ToolDefinition};

const PROVIDER: &str = "gemini";

/// How Gemini is reached.
#[derive(Clone)]
#[non_exhaustive]
pub enum GeminiAuth {
    /// The Gemini API (Google AI Studio) with an API key.
    ApiKey(String),
    /// Vertex AI in a Google Cloud project.
    Vertex {
        /// The Google Cloud project.
        project: String,
        /// A region such as `us-central1`, or `global`.
        location: String,
        /// Supplies access tokens.
        tokens: Arc<dyn TokenProvider>,
    },
}

impl fmt::Debug for GeminiAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GeminiAuth::ApiKey(_) => f.write_str("ApiKey(<redacted>)"),
            GeminiAuth::Vertex {
                project, location, ..
            } => f
                .debug_struct("Vertex")
                .field("project", project)
                .field("location", location)
                .finish_non_exhaustive(),
        }
    }
}

/// How [`Thinking`] is sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum GeminiThinking {
    /// `thinkingLevel` (`minimal` for [`Thinking::Off`], else `low`/`medium`/`high`). For Gemini 3 and later.
    #[default]
    Level,
    /// `thinkingBudget` in tokens (`0` for [`Thinking::Off`]). For Gemini 2.5.
    Budget,
}

/// Settings for [`Gemini`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GeminiConfig {
    /// The model's name.
    pub model: String,
    /// How requests are authenticated.
    pub auth: GeminiAuth,
    /// Overrides the endpoint root (up to, not including, `/models/...`).
    pub base_url: Option<String>,
    /// How thinking is requested.
    pub thinking_style: GeminiThinking,
    /// Ask for summaries of the model's thoughts when [`Thinking`] is set.
    pub include_thoughts: bool,
}

impl GeminiConfig {
    /// The Gemini API with an API key.
    pub fn new(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self::with_auth(GeminiAuth::ApiKey(api_key.into()), model)
    }

    /// Vertex AI, authenticated by `tokens` (see [`crate::gcp`]).
    pub fn vertex(
        project: impl Into<String>,
        location: impl Into<String>,
        model: impl Into<String>,
        tokens: Arc<dyn TokenProvider>,
    ) -> Self {
        Self::with_auth(
            GeminiAuth::Vertex {
                project: project.into(),
                location: location.into(),
                tokens,
            },
            model,
        )
    }

    fn with_auth(auth: GeminiAuth, model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            auth,
            base_url: None,
            thinking_style: GeminiThinking::default(),
            include_thoughts: true,
        }
    }

    /// `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) for the Gemini API; otherwise, when `GOOGLE_CLOUD_PROJECT` is set,
    /// Vertex AI in `GOOGLE_CLOUD_LOCATION` (default `global`) with application-default credentials.
    pub fn from_env(model: impl Into<String>) -> Result<Self, ModelError> {
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());
        if let Some(key) = var("GEMINI_API_KEY").or_else(|| var("GOOGLE_API_KEY")) {
            return Ok(Self::new(key, model));
        }
        if let Some(project) = var("GOOGLE_CLOUD_PROJECT") {
            let location = var("GOOGLE_CLOUD_LOCATION").unwrap_or_else(|| "global".into());
            return Ok(Self::vertex(
                project,
                location,
                model,
                default_credentials()?,
            ));
        }
        Err(ModelError::Config(
            "set GEMINI_API_KEY, or GOOGLE_CLOUD_PROJECT for Vertex AI".into(),
        ))
    }

    /// Sends requests here instead.
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// How thinking is requested.
    pub fn thinking_style(mut self, style: GeminiThinking) -> Self {
        self.thinking_style = style;
        self
    }

    /// Whether to ask for thought summaries (default on).
    pub fn include_thoughts(mut self, include: bool) -> Self {
        self.include_thoughts = include;
        self
    }

    /// The endpoint root, before `/models/{model}:{method}`.
    pub(crate) fn root(&self) -> String {
        if let Some(url) = &self.base_url {
            return url.trim_end_matches('/').to_owned();
        }
        match &self.auth {
            GeminiAuth::ApiKey(_) => "https://generativelanguage.googleapis.com/v1beta".into(),
            GeminiAuth::Vertex {
                project, location, ..
            } => {
                let host = if location == "global" {
                    "aiplatform.googleapis.com".to_owned()
                } else {
                    format!("{location}-aiplatform.googleapis.com")
                };
                format!(
                    "https://{host}/v1/projects/{project}/locations/{location}/publishers/google"
                )
            }
        }
    }

    pub(crate) async fn authorize(
        &self,
        req: reqwest::RequestBuilder,
    ) -> Result<reqwest::RequestBuilder, ModelError> {
        Ok(match &self.auth {
            GeminiAuth::ApiKey(key) => req.header("x-goog-api-key", key),
            GeminiAuth::Vertex { tokens, .. } => req.bearer_auth(tokens.token().await?),
        })
    }

    pub(crate) fn validate(&self) -> Result<(), ModelError> {
        if self.model.trim().is_empty() {
            return Err(ModelError::Config("gemini model name is empty".into()));
        }
        match &self.auth {
            GeminiAuth::ApiKey(k) if k.trim().is_empty() => {
                Err(ModelError::Config("gemini api key is empty".into()))
            }
            GeminiAuth::Vertex {
                project, location, ..
            } if project.trim().is_empty() || location.trim().is_empty() => Err(
                ModelError::Config("vertex project and location must be set".into()),
            ),
            _ => Ok(()),
        }
    }
}

/// Gemini, through the Gemini API or Vertex AI (`generateContent`).
///
/// Thought signatures are kept the way the API requires: on [`ToolCall::meta`] for function calls, and the reply's
/// exact parts in [`ChatResponse::provider_data`], replayed while the turn's text and calls are unchanged.
pub struct Gemini {
    client: reqwest::Client,
    config: GeminiConfig,
}

impl Gemini {
    /// A client for `config`; fails on invalid settings.
    pub fn new(config: GeminiConfig) -> Result<Self, ModelError> {
        config.validate()?;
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
    ) -> Result<Value, ModelError> {
        let cfg = &prompt.prompt_config;
        let messages = prompt.messages();
        let mut system: Vec<&str> = vec![];
        if !cfg.system_prompt.is_empty() {
            system.push(&cfg.system_prompt);
        }
        system.extend(
            messages
                .iter()
                .filter(|m| m.role == Role::System)
                .map(|m| m.content.as_str()),
        );

        let mut body = json!({ "contents": contents_json(&messages)? });
        if !system.is_empty() {
            body["systemInstruction"] = json!({ "parts": [{ "text": system.join("\n\n") }] });
        }
        if !tools.is_empty() {
            body["tools"] = json!([{ "functionDeclarations": tools.iter().map(|t| json!({
                "name": t.name,
                "description": t.description,
                "parametersJsonSchema": t.parameters,
            })).collect::<Vec<_>>() }]);
        }

        let mut generation = serde_json::Map::new();
        if let Some(t) = cfg.temperature {
            generation.insert("temperature".into(), json!(t));
        }
        if let Some(n) = cfg.max_tokens {
            generation.insert("maxOutputTokens".into(), json!(n));
        }
        if let Some(t) = cfg.thinking {
            let mut thinking = match (self.config.thinking_style, t) {
                (GeminiThinking::Level, Thinking::Off) => json!({ "thinkingLevel": "minimal" }),
                (GeminiThinking::Level, t) => json!({ "thinkingLevel": t.level() }),
                (GeminiThinking::Budget, t) => {
                    json!({ "thinkingBudget": t.budget_tokens().unwrap_or(0) })
                }
            };
            if self.config.include_thoughts && t != Thinking::Off {
                thinking["includeThoughts"] = json!(true);
            }
            generation.insert("thinkingConfig".into(), thinking);
        }
        if let Some(schema) = schema {
            let mut schema = schema.clone();
            if let Some(obj) = schema.as_object_mut() {
                obj.remove("$schema");
            }
            generation.insert("responseMimeType".into(), json!("application/json"));
            generation.insert("responseJsonSchema".into(), schema);
        }
        if !generation.is_empty() {
            body["generationConfig"] = Value::Object(generation);
        }
        Ok(body)
    }

    async fn post(&self, body: &Value, method: &str) -> Result<reqwest::Response, ModelError> {
        let url = format!(
            "{}/models/{}:{method}",
            self.config.root(),
            self.config.model
        );
        let req = self
            .config
            .authorize(self.client.post(url).json(body))
            .await?;
        check_status(req.send().await?).await
    }

    async fn chat(
        &self,
        prompt: &Prompt,
        tools: &[ToolDefinition],
        schema: Option<&Value>,
    ) -> Result<ChatResponse, ModelError> {
        let body = self.body(prompt, tools, schema)?;
        let cfg = &prompt.prompt_config;
        let v: Value = with_retry(cfg.timeout, cfg.max_retries, || async {
            Ok(self
                .post(&body, "generateContent")
                .await?
                .json::<Value>()
                .await?)
        })
        .await?;
        blocked(&v)?;
        let parts = v
            .pointer("/candidates/0/content/parts")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let p = parse_parts(parts);
        let mut r = ChatResponse::new(
            p.text,
            v["modelVersion"].as_str().unwrap_or(&self.config.model),
        )
        .with_usage(usage_of(&v["usageMetadata"]))
        .with_reasoning(p.reasoning)
        .with_tool_calls(p.tool_calls.clone());
        if let Some(f) = finish_reason(&v, !p.tool_calls.is_empty()) {
            r = r.with_finish_reason(f);
        }
        if let Some(d) = p.provider_data {
            r = r.with_provider_data(d);
        }
        Ok(r)
    }
}

fn attachment_part(a: &Attachment) -> Value {
    match a.bytes() {
        Some(_) => json!({ "inlineData": { "mimeType": a.mime_type, "data": a.base64() } }),
        None => json!({ "fileData": { "mimeType": a.mime_type, "fileUri": a.url() } }),
    }
}

/// The parts an earlier reply had, if the turn still says the same thing.
fn replayable(m: &Message) -> Option<&Vec<Value>> {
    let parts = m.provider_data_for(PROVIDER)?.get("parts")?.as_array()?;
    let text: String = parts
        .iter()
        .filter(|p| p["thought"] != true)
        .filter_map(|p| p["text"].as_str())
        .collect();
    let calls: Vec<&Value> = parts.iter().filter_map(|p| p.get("functionCall")).collect();
    let same_calls = calls.len() == m.tool_calls.len()
        && calls
            .iter()
            .zip(&m.tool_calls)
            .all(|(f, c)| f["name"] == c.name.as_str() && f["args"] == c.arguments);
    (text == m.content && same_calls).then_some(parts)
}

fn call_part(c: &ToolCall) -> Value {
    let mut part = json!({ "functionCall": { "name": c.name, "args": c.arguments } });
    if let Some(sig) = c
        .meta_for(PROVIDER)
        .and_then(|m| m.get("thought_signature"))
        .and_then(Value::as_str)
    {
        part["thoughtSignature"] = json!(sig);
    }
    part
}

fn contents_json(messages: &[Message]) -> Result<Vec<Value>, ModelError> {
    let names: HashMap<&str, &str> = messages
        .iter()
        .flat_map(|m| {
            m.tool_calls
                .iter()
                .map(|c| (c.id.as_str(), c.name.as_str()))
        })
        .collect();
    let mut out: Vec<Value> = vec![];
    for m in messages {
        match m.role {
            Role::System => {}
            Role::User => {
                let mut parts: Vec<Value> = m.attachments.iter().map(attachment_part).collect();
                if !m.content.is_empty() || parts.is_empty() {
                    parts.push(json!({ "text": m.content }));
                }
                out.push(json!({ "role": "user", "parts": parts }));
            }
            Role::Assistant => {
                let parts = match replayable(m) {
                    Some(raw) => raw.clone(),
                    None => {
                        let mut parts = vec![];
                        if !m.content.is_empty() {
                            parts.push(json!({ "text": m.content }));
                        }
                        parts.extend(m.tool_calls.iter().map(call_part));
                        parts
                    }
                };
                if !parts.is_empty() {
                    out.push(json!({ "role": "model", "parts": parts }));
                }
            }
            Role::Tool => {
                let id = m.tool_call_id.as_deref().unwrap_or_default();
                let name = names.get(id).copied().unwrap_or(id);
                let mut parts = vec![json!({ "functionResponse": {
                    "name": name,
                    "response": { "result": m.content },
                }})];
                parts.extend(m.attachments.iter().map(attachment_part));
                // all results for one turn go back together, in one content
                let merged = out.last_mut().and_then(|last| {
                    let is_results = last["role"] == "user"
                        && last["parts"].as_array().is_some_and(|a| {
                            a.first()
                                .is_some_and(|p| p.get("functionResponse").is_some())
                        });
                    is_results.then(|| last["parts"].as_array_mut()).flatten()
                });
                match merged {
                    Some(existing) => existing.extend(parts),
                    None => out.push(json!({ "role": "user", "parts": parts })),
                }
            }
        }
    }
    Ok(out)
}

struct Parsed {
    text: String,
    tool_calls: Vec<ToolCall>,
    reasoning: Vec<Reasoning>,
    provider_data: Option<Value>,
}

fn parse_parts(parts: Vec<Value>) -> Parsed {
    let mut p = Parsed {
        text: String::new(),
        tool_calls: vec![],
        reasoning: vec![],
        provider_data: None,
    };
    let mut keep = false;
    for (i, part) in parts.iter().enumerate() {
        let sig = part["thoughtSignature"].as_str();
        keep |= sig.is_some() || part["thought"] == true;
        if let Some(call) = part.get("functionCall") {
            let mut c = ToolCall::new(
                call["id"]
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("call_{i}")),
                call["name"].as_str().unwrap_or_default(),
                if call["args"].is_null() {
                    json!({})
                } else {
                    call["args"].clone()
                },
            );
            if let Some(sig) = sig {
                c = c.with_meta(json!({ "provider": PROVIDER, "thought_signature": sig }));
            }
            p.tool_calls.push(c);
        } else if let Some(text) = part["text"].as_str() {
            if part["thought"] == true {
                let mut r = Reasoning::new(PROVIDER, text);
                if let Some(sig) = sig {
                    r = r.signed(sig);
                }
                p.reasoning.push(r);
            } else {
                p.text.push_str(text);
            }
        } else {
            keep = true;
        }
    }
    if keep {
        p.provider_data = Some(json!({ "provider": PROVIDER, "parts": parts }));
    }
    p
}

/// A prompt the API refused outright comes back with no candidates.
fn blocked(v: &Value) -> Result<(), ModelError> {
    let none = v["candidates"].as_array().is_none_or(Vec::is_empty);
    match v
        .pointer("/promptFeedback/blockReason")
        .and_then(Value::as_str)
    {
        Some(reason) if none => Err(ModelError::Provider {
            status: None,
            message: format!("gemini blocked the prompt ({reason})"),
        }),
        _ => Ok(()),
    }
}

/// Thought tokens are billed as output.
fn usage_of(u: &Value) -> TokenUsage {
    let get = |k| u.get(k).and_then(Value::as_u64).unwrap_or(0);
    let thoughts = get("thoughtsTokenCount");
    TokenUsage::new(
        get("promptTokenCount") + get("toolUsePromptTokenCount"),
        get("candidatesTokenCount") + thoughts,
    )
    .with_reasoning_tokens(thoughts)
    .with_cached_prompt_tokens(get("cachedContentTokenCount"))
}

fn finish_reason(v: &Value, has_calls: bool) -> Option<FinishReason> {
    let reason = v.pointer("/candidates/0/finishReason")?.as_str()?;
    Some(match reason {
        "STOP" if has_calls => FinishReason::ToolCalls,
        "STOP" => FinishReason::Stop,
        "MAX_TOKENS" => FinishReason::Length,
        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" | "IMAGE_SAFETY" => {
            FinishReason::ContentFilter
        }
        other => FinishReason::Other(other.to_owned()),
    })
}

/// Joins streamed parts: consecutive text of the same kind becomes one part, and a signature that arrives on its
/// own (an empty text part) attaches to the part before it.
fn merge_part(parts: &mut Vec<Value>, part: Value) {
    let text_only = part.get("functionCall").is_none() && part["text"].is_string();
    if text_only && let Some(last) = parts.last_mut() {
        let same_kind =
            last["text"].is_string() && (last["thought"] == true) == (part["thought"] == true);
        let text = part["text"].as_str().unwrap_or_default();
        if same_kind && last.get("thoughtSignature").is_none() {
            let joined = format!("{}{text}", last["text"].as_str().unwrap_or_default());
            last["text"] = json!(joined);
            if let Some(sig) = part.get("thoughtSignature") {
                last["thoughtSignature"] = sig.clone();
            }
            return;
        }
        if text.is_empty()
            && last.get("thoughtSignature").is_none()
            && let Some(sig) = part.get("thoughtSignature")
        {
            last["thoughtSignature"] = sig.clone();
            return;
        }
    }
    parts.push(part);
}

#[async_trait]
impl LLM for Gemini {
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
        let body = self.body(&prompt, &prompt.tools, None)?;
        let cfg = &prompt.prompt_config;
        let resp = with_retry(cfg.timeout, cfg.max_retries, || {
            self.post(&body, "streamGenerateContent?alt=sse")
        })
        .await?;

        let events = sse_events(resp);
        let stream = try_stream! {
            futures_util::pin_mut!(events);
            let mut parts: Vec<Value> = vec![];
            let mut last_event = Value::Null;
            while let Some(event) = events.next().await {
                let v: Value = serde_json::from_str(&event?.data)?;
                blocked(&v)?;
                for part in v.pointer("/candidates/0/content/parts").and_then(Value::as_array).cloned().unwrap_or_default() {
                    if let Some(text) = part["text"].as_str().filter(|t| !t.is_empty()) {
                        if part["thought"] == true {
                            yield StreamChunk::reasoning_text(text);
                        } else {
                            yield StreamChunk::text(text);
                        }
                    }
                    merge_part(&mut parts, part);
                }
                last_event = v;
            }
            let p = parse_parts(parts);
            let has_calls = !p.tool_calls.is_empty();
            let mut last = StreamChunk::done(Some(usage_of(&last_event["usageMetadata"])))
                .with_tool_calls(p.tool_calls)
                .with_reasoning(p.reasoning);
            if let Some(f) = finish_reason(&last_event, has_calls) {
                last = last.with_finish_reason(f);
            }
            if let Some(d) = p.provider_data {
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
    use crate::gcp::StaticToken;
    use crate::prompt::PromptConfig;

    fn client() -> Gemini {
        Gemini::new(GeminiConfig::new("k", "gemini-test")).unwrap()
    }

    #[test]
    fn endpoints_for_both_backends() {
        assert_eq!(
            GeminiConfig::new("k", "m").root(),
            "https://generativelanguage.googleapis.com/v1beta"
        );
        let tokens: Arc<dyn TokenProvider> = Arc::new(StaticToken::new("t"));
        assert_eq!(
            GeminiConfig::vertex("p", "us-central1", "m", tokens.clone()).root(),
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/publishers/google"
        );
        assert!(
            GeminiConfig::vertex("p", "global", "m", tokens)
                .root()
                .starts_with("https://aiplatform.googleapis.com/")
        );
        assert!(Gemini::new(GeminiConfig::new("", "m")).is_err());
        assert!(!format!("{:?}", GeminiConfig::new("secret-key", "m")).contains("secret-key"));
    }

    #[test]
    fn body_has_system_tools_thinking_and_schema() {
        let prompt = Prompt::new(
            "hi",
            PromptConfig::builder()
                .system_prompt("sys")
                .temperature(0.2)
                .max_tokens(100)
                .thinking(Thinking::Low)
                .build(),
        )
        .with_history(vec![Message::system("also this")]);
        let tools = vec![ToolDefinition::new("f", "d", json!({"type": "object"}))];
        let body = client().body(&prompt, &tools, None).unwrap();
        assert_eq!(
            body["systemInstruction"]["parts"][0]["text"],
            "sys\n\nalso this"
        );
        assert_eq!(
            body["contents"].as_array().unwrap().len(),
            1,
            "system turns move to the instruction"
        );
        assert_eq!(
            body["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]["type"],
            "object"
        );
        let g = &body["generationConfig"];
        assert_eq!(
            g["thinkingConfig"],
            json!({ "thinkingLevel": "low", "includeThoughts": true })
        );
        assert_eq!(g["maxOutputTokens"], 100);

        let old = Gemini::new(
            GeminiConfig::new("k", "gemini-2.5-flash").thinking_style(GeminiThinking::Budget),
        )
        .unwrap();
        let off = Prompt::new("x", PromptConfig::builder().thinking(Thinking::Off).build());
        assert_eq!(
            old.body(&off, &[], None).unwrap()["generationConfig"]["thinkingConfig"],
            json!({ "thinkingBudget": 0 })
        );

        let schema = json!({ "$schema": "x", "type": "object" });
        let body = client()
            .body(
                &Prompt::new("q", PromptConfig::default()),
                &[],
                Some(&schema),
            )
            .unwrap();
        assert_eq!(
            body["generationConfig"]["responseMimeType"],
            "application/json"
        );
        assert!(
            body["generationConfig"]["responseJsonSchema"]
                .get("$schema")
                .is_none()
        );
    }

    #[test]
    fn attachments_and_tool_results() {
        let png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let messages = vec![
            Message::user("what is it").with_attachments([
                Attachment::image(png.clone(), "image/png"),
                Attachment::image_url("https://example.com/a.png"),
            ]),
            Message::assistant_tool_calls(
                "",
                vec![
                    ToolCall::new("c1", "f", json!({"a": 1}))
                        .with_meta(json!({ "provider": "gemini", "thought_signature": "sig" })),
                    ToolCall::new("c2", "g", json!({})),
                ],
            ),
            Message::tool_result("c1", "one"),
            Message::tool_result("c2", "two").with_attachment(Attachment::image(png, "image/png")),
        ];
        let c = contents_json(&messages).unwrap();
        assert_eq!(c[0]["parts"][0]["inlineData"]["mimeType"], "image/png");
        assert_eq!(
            c[0]["parts"][1]["fileData"]["fileUri"],
            "https://example.com/a.png"
        );
        assert_eq!(c[0]["parts"][2]["text"], "what is it");
        assert_eq!(c[1]["role"], "model");
        assert_eq!(c[1]["parts"][0]["thoughtSignature"], "sig");
        assert!(c[1]["parts"][1].get("thoughtSignature").is_none());
        assert_eq!(c.len(), 3, "both results answer one turn");
        assert_eq!(c[2]["parts"][0]["functionResponse"]["name"], "f");
        assert_eq!(
            c[2]["parts"][1]["functionResponse"]["response"]["result"],
            "two"
        );
        assert!(c[2]["parts"][2].get("inlineData").is_some());
    }

    #[test]
    fn parses_signatures_thoughts_usage_and_replays_parts() {
        let v = json!({
            "modelVersion": "gemini-test-001",
            "candidates": [{ "finishReason": "STOP", "content": { "role": "model", "parts": [
                { "text": "thinking it over", "thought": true },
                { "text": "Let me check." , "thoughtSignature": "s0" },
                { "functionCall": { "name": "f", "args": { "x": 1 } }, "thoughtSignature": "s1" }
            ]}}],
            "usageMetadata": { "promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 7,
                               "cachedContentTokenCount": 4 }
        });
        let parts = v
            .pointer("/candidates/0/content/parts")
            .unwrap()
            .as_array()
            .unwrap()
            .clone();
        let p = parse_parts(parts.clone());
        assert_eq!(p.text, "Let me check.");
        assert_eq!(p.reasoning[0].text, "thinking it over");
        assert_eq!(
            p.tool_calls[0].meta_for("gemini").unwrap()["thought_signature"],
            "s1"
        );
        assert_eq!(finish_reason(&v, true), Some(FinishReason::ToolCalls));
        let u = usage_of(&v["usageMetadata"]);
        assert_eq!(
            (
                u.prompt_tokens,
                u.completion_tokens,
                u.reasoning_tokens,
                u.cached_prompt_tokens
            ),
            (10, 12, 7, 4)
        );

        let turn =
            Message::assistant_tool_calls(p.text, p.tool_calls).with_provider_data(p.provider_data);
        let c = contents_json(&[turn]).unwrap();
        assert_eq!(c[0]["parts"], json!(parts), "the exact parts go back");
    }

    #[test]
    fn streamed_parts_are_joined_and_late_signatures_attached() {
        let mut parts = vec![];
        for p in [
            json!({ "text": "a", "thought": true }),
            json!({ "text": "b", "thought": true }),
            json!({ "text": "Hel" }),
            json!({ "text": "lo" }),
            json!({ "text": "", "thoughtSignature": "s" }),
            json!({ "functionCall": { "name": "f", "args": {} }, "thoughtSignature": "s2" }),
        ] {
            merge_part(&mut parts, p);
        }
        assert_eq!(
            json!(parts),
            json!([
                { "text": "ab", "thought": true },
                { "text": "Hello", "thoughtSignature": "s" },
                { "functionCall": { "name": "f", "args": {} }, "thoughtSignature": "s2" }
            ])
        );
    }

    #[test]
    fn blocked_prompt_is_an_error() {
        assert!(blocked(&json!({ "promptFeedback": { "blockReason": "SAFETY" } })).is_err());
        assert!(blocked(&json!({ "candidates": [{}] })).is_ok());
    }
}
