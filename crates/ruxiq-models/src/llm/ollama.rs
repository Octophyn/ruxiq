use std::collections::HashMap;
use std::fmt;

use async_stream::try_stream;
use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::error::ModelError;
use crate::http::{build_client, check_status, ndjson_values};
use crate::llm::LLM;
use crate::prompt::{AttachmentKind, Message, Prompt, Reasoning, Role, Thinking};
use crate::reliability::with_retry;
use crate::response::{ChatResponse, ChatStream, FinishReason, StreamChunk, TokenUsage};
use crate::tool::{ToolCall, ToolDefinition};

const PROVIDER: &str = "ollama";

/// Where an Ollama server is and which model to use.
#[derive(Clone)]
#[non_exhaustive]
pub struct OllamaConfig {
    /// Host, with scheme (default `http://localhost`).
    pub host: String,
    /// Port (default 11434).
    pub port: u16,
    /// The model's name.
    pub model: String,
    /// Sent as a bearer token, for Ollama behind an authenticating proxy or Ollama's hosted API.
    pub api_key: Option<String>,
    /// How long the server keeps the model loaded after a request (`"5m"`, `"1h"`, `"-1"` for always).
    pub keep_alive: Option<String>,
    /// Send [`Thinking`] levels as `"low"`/`"medium"`/`"high"` (models such as gpt-oss) instead of `true`.
    pub think_levels: bool,
}

impl OllamaConfig {
    /// Targets `http://localhost:11434` with the given model.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            host: "http://localhost".into(),
            port: 11434,
            model: model.into(),
            api_key: None,
            keep_alive: None,
            think_levels: false,
        }
    }

    /// Reads `OLLAMA_HOST` (`host:port` or a URL; default `localhost:11434`) and `OLLAMA_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self, ModelError> {
        let mut config = Self::new(model);
        if let Ok(host) = std::env::var("OLLAMA_HOST")
            && !host.trim().is_empty()
        {
            config = config
                .url(&host)
                .map_err(|e| ModelError::Config(format!("OLLAMA_HOST: {e}")))?;
        }
        config.api_key = std::env::var("OLLAMA_API_KEY")
            .ok()
            .filter(|k| !k.trim().is_empty());
        Ok(config)
    }

    /// Sets the host and port from a URL (`https://ollama.internal:443`) or `host:port`, as `OLLAMA_HOST` takes them.
    /// Without a scheme it is `http`, and without a port 11434; a URL with a scheme but no port uses the scheme's (80 or 443).
    pub fn url(mut self, url: &str) -> Result<Self, ModelError> {
        let url = url.trim();
        let with_scheme = if url.contains("://") {
            url.to_owned()
        } else {
            format!("http://{url}")
        };
        let parsed = reqwest::Url::parse(&with_scheme)
            .ok()
            .filter(|u| matches!(u.scheme(), "http" | "https") && u.host_str().is_some())
            .ok_or_else(|| {
                ModelError::Config(format!("`{url}` is not an http(s) URL or host:port"))
            })?;
        self.host = format!(
            "{}://{}",
            parsed.scheme(),
            parsed.host_str().unwrap_or("localhost")
        );
        self.port = match parsed.port() {
            Some(p) => p,
            // a bare `host` means Ollama's own port, as in Ollama itself
            None if !url.contains("://") => 11434,
            None => parsed.port_or_known_default().unwrap_or(11434),
        };
        Ok(self)
    }

    /// Sets the host.
    pub fn host(mut self, host: impl Into<String>) -> Self {
        self.host = host.into();
        self
    }

    /// Sets the port.
    pub fn port(mut self, port: u16) -> Self {
        self.port = port;
        self
    }

    /// Sends this bearer token.
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// How long the model stays loaded.
    pub fn keep_alive(mut self, keep_alive: impl Into<String>) -> Self {
        self.keep_alive = Some(keep_alive.into());
        self
    }

    /// Sends thinking as levels rather than `true`.
    pub fn think_levels(mut self, levels: bool) -> Self {
        self.think_levels = levels;
        self
    }

    /// The server's base URL, checked.
    pub(crate) fn base_url(&self) -> Result<String, ModelError> {
        let url = format!("{}:{}", self.host.trim_end_matches('/'), self.port);
        match reqwest::Url::parse(&url) {
            Ok(u) if matches!(u.scheme(), "http" | "https") && u.host_str().is_some() => Ok(url),
            _ => Err(ModelError::Config(format!("invalid ollama url `{url}`"))),
        }
    }

    pub(crate) fn post(
        &self,
        client: &reqwest::Client,
        base: &str,
        path: &str,
        body: &Value,
    ) -> reqwest::RequestBuilder {
        let req = client.post(format!("{base}{path}")).json(body);
        match &self.api_key {
            Some(key) => req.bearer_auth(key),
            None => req,
        }
    }
}

impl fmt::Debug for OllamaConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OllamaConfig")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("keep_alive", &self.keep_alive)
            .finish()
    }
}

/// A model served by Ollama, through its `/api/chat` endpoint.
pub struct Ollama {
    client: reqwest::Client,
    base: String,
    config: OllamaConfig,
}

impl Ollama {
    /// A client for `config`; fails on an invalid host.
    pub fn new(config: OllamaConfig) -> Result<Self, ModelError> {
        if config.model.trim().is_empty() {
            return Err(ModelError::Config("ollama model name is empty".into()));
        }
        Ok(Self {
            client: build_client()?,
            base: config.base_url()?,
            config,
        })
    }

    fn body(
        &self,
        prompt: &Prompt,
        tools: &[ToolDefinition],
        format: Option<&Value>,
        stream: bool,
    ) -> Result<Value, ModelError> {
        let cfg = &prompt.prompt_config;
        let mut messages = Vec::new();
        if !cfg.system_prompt.is_empty() {
            messages.push(json!({ "role": "system", "content": cfg.system_prompt }));
        }
        // tool results name their tool; Ollama matches results by name
        let mut names: HashMap<&str, &str> = HashMap::new();
        let history = prompt.messages();
        for m in &history {
            for c in &m.tool_calls {
                names.insert(&c.id, &c.name);
            }
            messages.push(message_json(m, &names)?);
        }

        let mut body = json!({
            "model": self.config.model,
            "messages": messages,
            "stream": stream,
        });
        let mut options = serde_json::Map::new();
        if let Some(t) = cfg.temperature {
            options.insert("temperature".into(), json!(t));
        }
        if let Some(n) = cfg.max_tokens {
            options.insert("num_predict".into(), json!(n));
        }
        if !options.is_empty() {
            body["options"] = Value::Object(options);
        }
        match cfg.thinking {
            Some(Thinking::Off) => body["think"] = json!(false),
            Some(t) if self.config.think_levels => body["think"] = json!(t.level()),
            Some(_) => body["think"] = json!(true),
            None => {}
        }
        if let Some(k) = &self.config.keep_alive {
            body["keep_alive"] = json!(k);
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
        if let Some(schema) = format {
            body["format"] = schema.clone();
        }
        Ok(body)
    }

    async fn chat(
        &self,
        prompt: &Prompt,
        tools: &[ToolDefinition],
        format: Option<&Value>,
    ) -> Result<ChatResponse, ModelError> {
        let body = self.body(prompt, tools, format, false)?;
        let cfg = &prompt.prompt_config;
        let v: Value = with_retry(cfg.timeout, cfg.max_retries, || async {
            let req = self
                .config
                .post(&self.client, &self.base, "/api/chat", &body);
            Ok(check_status(req.send().await?)
                .await?
                .json::<Value>()
                .await?)
        })
        .await?;
        let mut r = ChatResponse::new(
            v.pointer("/message/content")
                .and_then(Value::as_str)
                .unwrap_or_default(),
            v["model"].as_str().unwrap_or(&self.config.model),
        )
        .with_usage(usage_of(&v))
        .with_tool_calls(tool_calls(&v["message"], 0))
        .with_reasoning(reasoning(&v["message"]));
        if let Some(f) = finish_reason(&v) {
            r = r.with_finish_reason(f);
        }
        Ok(r)
    }
}

fn message_json(m: &Message, names: &HashMap<&str, &str>) -> Result<Value, ModelError> {
    let role = match m.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let mut out = json!({ "role": role, "content": m.content });
    if !m.attachments.is_empty() {
        let mut images = Vec::new();
        for a in &m.attachments {
            match (a.kind, a.base64()) {
                (AttachmentKind::Image, Some(b64)) => images.push(b64),
                (AttachmentKind::Image, None) => {
                    return Err(ModelError::Unsupported(
                        "ollama cannot fetch images from a URL; send the bytes".into(),
                    ));
                }
                (kind, _) => {
                    return Err(ModelError::Unsupported(format!(
                        "ollama takes images only, not {kind:?} attachments"
                    )));
                }
            }
        }
        out["images"] = json!(images);
    }
    if !m.tool_calls.is_empty() {
        out["tool_calls"] = Value::Array(
            m.tool_calls
                .iter()
                .map(|c| json!({ "function": { "name": c.name, "arguments": c.arguments } }))
                .collect(),
        );
    }
    let thinking: String = m
        .reasoning
        .iter()
        .filter(|r| r.provider == PROVIDER)
        .map(|r| r.text.as_str())
        .collect();
    if !thinking.is_empty() {
        out["thinking"] = json!(thinking);
    }
    if let Some(name) = m.tool_call_id.as_deref().and_then(|id| names.get(id)) {
        out["tool_name"] = json!(name);
    }
    Ok(out)
}

fn tool_calls(message: &Value, offset: usize) -> Vec<ToolCall> {
    message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
        .map(|(i, c)| {
            let arguments = match &c["function"]["arguments"] {
                // some models send the arguments as a JSON string
                Value::String(s) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
                Value::Null => json!({}),
                v => v.clone(),
            };
            ToolCall::new(
                // newer Ollama servers assign ids; older ones do not
                c["id"]
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("call_{}", offset + i)),
                c["function"]["name"].as_str().unwrap_or_default(),
                arguments,
            )
        })
        .collect()
}

fn reasoning(message: &Value) -> Vec<Reasoning> {
    message
        .get("thinking")
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
        .map(|t| vec![Reasoning::new(PROVIDER, t)])
        .unwrap_or_default()
}

fn usage_of(v: &Value) -> TokenUsage {
    let get = |k| v.get(k).and_then(Value::as_u64).unwrap_or(0);
    TokenUsage::new(get("prompt_eval_count"), get("eval_count"))
}

fn finish_reason(v: &Value) -> Option<FinishReason> {
    Some(match v.get("done_reason")?.as_str()? {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        other => FinishReason::Other(other.to_owned()),
    })
}

#[async_trait]
impl LLM for Ollama {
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
        let resp = with_retry(cfg.timeout, cfg.max_retries, || async {
            let req = self
                .config
                .post(&self.client, &self.base, "/api/chat", &body);
            check_status(req.send().await?).await
        })
        .await?;

        let values = ndjson_values(resp);
        let stream = try_stream! {
            futures_util::pin_mut!(values);
            let mut emitted = 0usize;
            let mut thought = String::new();
            while let Some(v) = values.next().await {
                let v = v?;
                if let Some(e) = v.get("error").and_then(Value::as_str) {
                    Err(ModelError::Stream(e.to_owned()))?;
                }
                let message = &v["message"];
                if let Some(t) = message.get("thinking").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                    thought.push_str(t);
                    yield StreamChunk::reasoning_text(t);
                }
                let text = message.get("content").and_then(Value::as_str).unwrap_or_default();
                let calls = tool_calls(message, emitted);
                emitted += calls.len();
                if v["done"] == true {
                    let mut last = StreamChunk::done(Some(usage_of(&v)))
                        .with_text(text)
                        .with_tool_calls(calls);
                    if !thought.is_empty() {
                        last = last.with_reasoning(vec![Reasoning::new(PROVIDER, std::mem::take(&mut thought))]);
                    }
                    if let Some(f) = finish_reason(&v) {
                        last = last.with_finish_reason(f);
                    }
                    yield last;
                    break;
                }
                if !text.is_empty() || !calls.is_empty() {
                    yield StreamChunk::text(text).with_tool_calls(calls);
                }
            }
        };
        Ok(Box::pin(stream))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt::{Attachment, PromptConfig};

    fn client() -> Ollama {
        Ollama::new(OllamaConfig::new("m")).unwrap()
    }

    #[test]
    fn urls_and_host_port_pairs_are_read_like_ollama_host() {
        let at = |u: &str| {
            let c = OllamaConfig::new("m").url(u).unwrap();
            (c.host, c.port)
        };
        assert_eq!(at("gpu-box"), ("http://gpu-box".into(), 11434));
        assert_eq!(at("gpu-box:9000"), ("http://gpu-box".into(), 9000));
        assert_eq!(
            at("https://ollama.example.com"),
            ("https://ollama.example.com".into(), 443)
        );
        assert_eq!(
            at("http://10.0.0.5:11500/"),
            ("http://10.0.0.5".into(), 11500)
        );
        assert!(OllamaConfig::new("m").url("ftp://x").is_err());
        assert!(OllamaConfig::new("m").url("http://").is_err());
    }

    #[test]
    fn sends_images_think_and_tool_names() {
        let png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let prompt = Prompt::new(
            "and now?",
            PromptConfig::builder().thinking(Thinking::High).build(),
        )
        .with_history(vec![
            Message::user("look").with_attachment(Attachment::image(png, "image/png")),
            Message::assistant_tool_calls("", vec![ToolCall::new("c1", "lookup", json!({"q": 1}))])
                .with_reasoning(vec![
                    Reasoning::new("ollama", "hmm"),
                    Reasoning::new("openai", "no"),
                ]),
            Message::tool_result("c1", "found"),
        ]);
        let body = client().body(&prompt, &[], None, false).unwrap();
        let m = &body["messages"];
        assert_eq!(m[0]["images"][0], "iVBORw0KGgo=");
        assert_eq!(
            m[1]["tool_calls"][0]["function"]["arguments"],
            json!({"q": 1})
        );
        assert_eq!(m[1]["thinking"], "hmm");
        assert_eq!(m[2]["tool_name"], "lookup");
        assert_eq!(body["think"], true);

        let levels = Ollama::new(OllamaConfig::new("gpt-oss").think_levels(true)).unwrap();
        assert_eq!(
            levels.body(&prompt, &[], None, false).unwrap()["think"],
            "high"
        );
        let off = Prompt::new("x", PromptConfig::builder().thinking(Thinking::Off).build());
        assert_eq!(
            client().body(&off, &[], None, false).unwrap()["think"],
            false
        );

        let pdf = Prompt::new("x", PromptConfig::default())
            .with_attachments([Attachment::document(b"%PDF".to_vec(), "application/pdf")]);
        assert!(matches!(
            client().body(&pdf, &[], None, false),
            Err(ModelError::Unsupported(_))
        ));
    }

    #[test]
    fn parses_string_arguments_and_reasoning() {
        let message = json!({
            "thinking": "plan",
            "tool_calls": [{ "function": { "name": "f", "arguments": "{\"a\":1}" } }]
        });
        let calls = tool_calls(&message, 3);
        assert_eq!(calls[0].id, "call_3");
        assert_eq!(calls[0].arguments, json!({"a": 1}));
        assert_eq!(reasoning(&message)[0].text, "plan");
    }

    #[test]
    fn debug_redacts_api_key() {
        assert!(!format!("{:?}", OllamaConfig::new("m").api_key("secret")).contains("secret"));
    }
}
