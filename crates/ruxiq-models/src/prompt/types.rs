use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::attachment::Attachment;
use crate::tool::{ToolCall, ToolDefinition};

/// Who wrote a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Instructions.
    System,
    /// The user.
    User,
    /// The model.
    Assistant,
    /// A tool's result.
    Tool,
}

/// A model's reasoning ("thinking") for a turn, kept so it can be sent back with the turn.
///
/// Some providers require their own reasoning to be returned unchanged in later requests (Anthropic's signed
/// thinking blocks when tools are used); others ignore it. `provider` records whose it is, so a different
/// provider (after a fallback) skips it instead of failing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Reasoning {
    /// The readable reasoning or its summary; empty when the provider only returns it encrypted.
    #[serde(default)]
    pub text: String,
    /// Opaque verification data the provider needs back (a signature or encrypted content).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    /// The provider withheld the content (`signature` then holds it encrypted).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub redacted: bool,
    /// Which provider produced it (`LLM::provider()`).
    pub provider: String,
}

impl Reasoning {
    /// Readable reasoning from `provider`.
    pub fn new(provider: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            signature: None,
            redacted: false,
            provider: provider.into(),
        }
    }

    /// Adds the provider's signature.
    pub fn signed(mut self, signature: impl Into<String>) -> Self {
        self.signature = Some(signature.into());
        self
    }

    /// Reasoning the provider withheld, as its encrypted `data`.
    pub fn redacted(provider: impl Into<String>, data: impl Into<String>) -> Self {
        Self {
            text: String::new(),
            signature: Some(data.into()),
            redacted: true,
            provider: provider.into(),
        }
    }
}

/// One turn of a conversation: text, plus any attachments, tool calls and reasoning.
///
/// Build it with the constructors ([`Message::user`], [`Message::assistant`], [`Message::tool_result`]…) and
/// the `with_*` methods; new fields can be added without breaking you.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Message {
    /// Who wrote it.
    pub role: Role,
    /// The text of the turn.
    pub content: String,
    /// Images, audio and documents, after the text. Check untrusted ones with [`Attachment::check`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<Attachment>,
    /// Tool invocations requested by an assistant message.
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    /// For `Role::Tool` messages: the id of the call this result answers.
    #[serde(default)]
    pub tool_call_id: Option<String>,
    /// For assistant messages: the model's reasoning, sent back to providers that need it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasoning: Vec<Reasoning>,
    /// Opaque data the provider that wrote this turn needs back verbatim, shaped `{"provider": name, ..}`.
    /// Other providers ignore it. Keep it when you store or replay a conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_data: Option<serde_json::Value>,
}

impl Message {
    /// A plain message.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            attachments: vec![],
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: vec![],
            provider_data: None,
        }
    }

    /// Adds an attachment.
    pub fn with_attachment(mut self, attachment: Attachment) -> Self {
        self.attachments.push(attachment);
        self
    }

    /// Adds attachments.
    pub fn with_attachments(mut self, attachments: impl IntoIterator<Item = Attachment>) -> Self {
        self.attachments.extend(attachments);
        self
    }

    /// Sets the tool calls.
    pub fn with_tool_calls(mut self, calls: Vec<ToolCall>) -> Self {
        self.tool_calls = calls;
        self
    }

    /// Sets the reasoning.
    pub fn with_reasoning(mut self, reasoning: Vec<Reasoning>) -> Self {
        self.reasoning = reasoning;
        self
    }

    /// Sets the provider data.
    pub fn with_provider_data(mut self, data: Option<serde_json::Value>) -> Self {
        self.provider_data = data;
        self
    }

    /// The provider data, if `provider` wrote it.
    pub fn provider_data_for(&self, provider: &str) -> Option<&serde_json::Value> {
        self.provider_data
            .as_ref()
            .filter(|d| d.get("provider").and_then(serde_json::Value::as_str) == Some(provider))
    }

    /// A system message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }

    /// A user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }

    /// An assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }

    /// An assistant message that calls tools.
    pub fn assistant_tool_calls(content: impl Into<String>, calls: Vec<ToolCall>) -> Self {
        Self::new(Role::Assistant, content).with_tool_calls(calls)
    }

    /// The result of a tool call. Add images a tool produced with [`with_attachment`](Self::with_attachment).
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        let mut m = Self::new(Role::Tool, content);
        m.tool_call_id = Some(tool_call_id.into());
        m
    }
}

/// A request to a model: the new user text (and attachments), prior turns and available tools.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Prompt {
    /// The new user text.
    pub text: String,
    /// Attachments of the new user turn.
    pub attachments: Vec<Attachment>,
    /// Earlier turns, oldest first. `text` is appended as the final user turn.
    pub history: Vec<Message>,
    /// Tools the model may call.
    pub tools: Vec<ToolDefinition>,
    /// Sampling and reliability settings.
    pub prompt_config: PromptConfig,
}

impl Prompt {
    /// A prompt with `text` and no history or tools.
    pub fn new(text: impl Into<String>, prompt_config: PromptConfig) -> Self {
        Self {
            text: text.into(),
            attachments: vec![],
            history: vec![],
            tools: vec![],
            prompt_config,
        }
    }

    /// Attaches images, audio or documents to the new user turn.
    pub fn with_attachments(mut self, attachments: impl IntoIterator<Item = Attachment>) -> Self {
        self.attachments.extend(attachments);
        self
    }

    /// Sets the earlier turns.
    pub fn with_history(mut self, history: Vec<Message>) -> Self {
        self.history = history;
        self
    }

    /// Sets the tools.
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    /// Full ordered conversation (system prompt excluded): history followed by
    /// `text` (and `attachments`) as a user turn. An empty `text` with no attachments adds no turn, which lets
    /// a caller continue a conversation that already ends in a tool result.
    pub fn messages(&self) -> Vec<Message> {
        let mut messages = self.history.clone();
        if !self.text.is_empty() || !self.attachments.is_empty() {
            messages.push(
                Message::user(self.text.clone()).with_attachments(self.attachments.iter().cloned()),
            );
        }
        messages
    }
}

/// How much a model may reason before answering, for models that support it. Each provider maps it to its
/// own setting (OpenAI `reasoning_effort`, Anthropic and Gemini thinking budgets or levels, Ollama `think`);
/// providers whose model cannot reason ignore it, except [`Thinking::Off`] which is never an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Thinking {
    /// Turn reasoning off where the model allows it.
    Off,
    /// Some reasoning.
    Low,
    /// More reasoning.
    Medium,
    /// The most reasoning.
    High,
    /// Up to this many reasoning tokens (providers with level-only settings pick the nearest level).
    Budget(u32),
}

impl Thinking {
    /// A token budget for providers that take one.
    pub fn budget_tokens(self) -> Option<u32> {
        match self {
            Thinking::Off => None,
            Thinking::Low => Some(1_024),
            Thinking::Medium => Some(4_096),
            Thinking::High => Some(16_384),
            Thinking::Budget(n) => Some(n),
        }
    }

    /// `low`, `medium` or `high` for providers that take a level (a budget maps to the nearest).
    pub fn level(self) -> Option<&'static str> {
        match self {
            Thinking::Off => None,
            Thinking::Low => Some("low"),
            Thinking::Medium => Some("medium"),
            Thinking::High => Some("high"),
            Thinking::Budget(n) if n <= 2_048 => Some("low"),
            Thinking::Budget(n) if n <= 8_192 => Some("medium"),
            Thinking::Budget(_) => Some("high"),
        }
    }
}

impl std::str::FromStr for Thinking {
    type Err = String;

    /// `off`, `low`, `medium`, `high`, or a token budget such as `8000`.
    fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" => Ok(Thinking::Off),
            "low" => Ok(Thinking::Low),
            "medium" => Ok(Thinking::Medium),
            "high" => Ok(Thinking::High),
            n => n.parse().map(Thinking::Budget).map_err(|_| {
                format!("`{s}` is not one of off, low, medium, high or a token budget")
            }),
        }
    }
}

/// Sampling and reliability settings. `None` means "provider default". Build it with
/// [`PromptConfig::builder`] (or `PromptConfig::default()` and field assignment).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PromptConfig {
    /// Instructions sent before the conversation.
    pub system_prompt: String,
    /// Sampling temperature.
    pub temperature: Option<f64>,
    /// Longest reply, in tokens.
    pub max_tokens: Option<u32>,
    /// Per-attempt deadline.
    pub timeout: Option<Duration>,
    /// Extra attempts after the first for retryable errors.
    pub max_retries: u32,
    /// Reasoning effort for models that support it; `None` leaves the provider default.
    pub thinking: Option<Thinking>,
}

impl Default for PromptConfig {
    fn default() -> Self {
        Self {
            system_prompt: String::new(),
            temperature: None,
            max_tokens: None,
            timeout: Some(Duration::from_secs(60)),
            max_retries: 2,
            thinking: None,
        }
    }
}

impl PromptConfig {
    /// Starts from the defaults: 60 s per attempt, 2 retries.
    pub fn builder() -> PromptConfigBuilder {
        PromptConfigBuilder::default()
    }
}

/// Builds a [`PromptConfig`].
#[derive(Debug, Clone, Default)]
pub struct PromptConfigBuilder {
    config: PromptConfig,
}

impl PromptConfigBuilder {
    /// Sets the system prompt.
    pub fn system_prompt(mut self, system_prompt: impl Into<String>) -> Self {
        self.config.system_prompt = system_prompt.into();
        self
    }

    /// Sets the temperature.
    pub fn temperature(mut self, temperature: f64) -> Self {
        self.config.temperature = Some(temperature);
        self
    }

    /// Sets the longest reply.
    pub fn max_tokens(mut self, max_tokens: u32) -> Self {
        self.config.max_tokens = Some(max_tokens);
        self
    }

    /// Sets the per-attempt deadline.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.config.timeout = Some(timeout);
        self
    }

    /// Waits indefinitely.
    pub fn no_timeout(mut self) -> Self {
        self.config.timeout = None;
        self
    }

    /// Sets the extra attempts for retryable errors.
    pub fn max_retries(mut self, max_retries: u32) -> Self {
        self.config.max_retries = max_retries;
        self
    }

    /// Sets the reasoning effort.
    pub fn thinking(mut self, thinking: Thinking) -> Self {
        self.config.thinking = Some(thinking);
        self
    }

    /// The configuration.
    pub fn build(self) -> PromptConfig {
        self.config
    }
}
