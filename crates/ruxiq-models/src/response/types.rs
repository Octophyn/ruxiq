use std::pin::Pin;

use futures_util::Stream;
use serde::{Deserialize, Serialize};

use crate::error::ModelError;
use crate::prompt::{Message, Reasoning, Role};
use crate::tool::ToolCall;

/// Tokens a request used.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokenUsage {
    /// Tokens sent.
    pub prompt_tokens: u64,
    /// Everything the model generated, reasoning included.
    pub completion_tokens: u64,
    /// Both together.
    pub total_tokens: u64,
    /// The part of `completion_tokens` spent reasoning, when the provider reports it.
    #[serde(default)]
    pub reasoning_tokens: u64,
    /// The part of `prompt_tokens` served from the provider's prompt cache, when reported.
    #[serde(default)]
    pub cached_prompt_tokens: u64,
}

impl TokenUsage {
    /// Usage of `prompt_tokens` in and `completion_tokens` out.
    pub fn new(prompt_tokens: u64, completion_tokens: u64) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            reasoning_tokens: 0,
            cached_prompt_tokens: 0,
        }
    }

    /// Sets the reasoning tokens.
    pub fn with_reasoning_tokens(mut self, n: u64) -> Self {
        self.reasoning_tokens = n;
        self
    }

    /// Sets the cached prompt tokens.
    pub fn with_cached_prompt_tokens(mut self, n: u64) -> Self {
        self.cached_prompt_tokens = n;
        self
    }

    /// Adds another request's usage to this one.
    pub fn add(&mut self, other: TokenUsage) {
        self.prompt_tokens += other.prompt_tokens;
        self.completion_tokens += other.completion_tokens;
        self.total_tokens += other.total_tokens;
        self.reasoning_tokens += other.reasoning_tokens;
        self.cached_prompt_tokens += other.cached_prompt_tokens;
    }
}

/// Why the model stopped generating.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FinishReason {
    /// A natural end of the reply.
    Stop,
    /// The output token limit cut the reply short.
    Length,
    /// The model wants tools called.
    ToolCalls,
    /// The provider's safety system stopped or withheld the reply.
    ContentFilter,
    /// Anything else, as the provider named it.
    Other(String),
}

/// A complete reply. Custom providers build it with [`ChatResponse::new`] and the `with_*` methods.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct ChatResponse {
    /// The answer.
    pub text: String,
    /// The model that actually served the request (matters behind a router).
    pub model: String,
    /// Tokens used.
    pub usage: TokenUsage,
    /// Tools the model wants called.
    pub tool_calls: Vec<ToolCall>,
    /// The model's reasoning, when it returned any. Keep it in the conversation ([`to_message`](Self::to_message)
    /// does) so providers that need it back get it.
    pub reasoning: Vec<Reasoning>,
    /// Why the model stopped.
    pub finish_reason: Option<FinishReason>,
    /// Opaque data the provider that wrote this turn needs back verbatim, shaped `{"provider": name, ..}`.
    /// Other providers ignore it. Keep it when you store or replay a conversation.
    pub provider_data: Option<serde_json::Value>,
}

impl ChatResponse {
    /// A reply of `text` from `model`.
    pub fn new(text: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            model: model.into(),
            ..Self::default()
        }
    }

    /// Sets the usage.
    pub fn with_usage(mut self, usage: TokenUsage) -> Self {
        self.usage = usage;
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

    /// Sets why the model stopped.
    pub fn with_finish_reason(mut self, reason: FinishReason) -> Self {
        self.finish_reason = Some(reason);
        self
    }

    /// Sets the provider data.
    pub fn with_provider_data(mut self, data: serde_json::Value) -> Self {
        self.provider_data = Some(data);
        self
    }

    /// The assistant turn to append to the conversation: text, tool calls, reasoning and provider data.
    pub fn to_message(&self) -> Message {
        Message::new(Role::Assistant, self.text.clone())
            .with_tool_calls(self.tool_calls.clone())
            .with_reasoning(self.reasoning.clone())
            .with_provider_data(self.provider_data.clone())
    }
}

/// One incremental piece of a streamed reply. Custom providers build it with the constructors
/// ([`StreamChunk::text`], [`StreamChunk::tool_calls`], [`StreamChunk::done`]…).
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct StreamChunk {
    /// The next piece of the answer.
    pub delta: String,
    /// Reasoning text as it is produced (shown to people; not part of the answer).
    pub reasoning_delta: String,
    /// Tool calls completed in this chunk.
    pub tool_calls: Vec<ToolCall>,
    /// Completed reasoning blocks, with any signature the provider needs back (usually on the last chunk).
    pub reasoning: Vec<Reasoning>,
    /// The last chunk.
    pub done: bool,
    /// Usually only present on the final chunk.
    pub usage: Option<TokenUsage>,
    /// Why the model stopped, on the last chunk.
    pub finish_reason: Option<FinishReason>,
    /// As [`ChatResponse::provider_data`]; usually on the last chunk.
    pub provider_data: Option<serde_json::Value>,
}

impl StreamChunk {
    /// A piece of the answer.
    pub fn text(delta: impl Into<String>) -> Self {
        Self {
            delta: delta.into(),
            ..Self::default()
        }
    }

    /// A piece of reasoning.
    pub fn reasoning_text(delta: impl Into<String>) -> Self {
        Self {
            reasoning_delta: delta.into(),
            ..Self::default()
        }
    }

    /// Completed tool calls.
    pub fn tool_calls(calls: Vec<ToolCall>) -> Self {
        Self {
            tool_calls: calls,
            ..Self::default()
        }
    }

    /// The end of the reply.
    pub fn done(usage: Option<TokenUsage>) -> Self {
        Self {
            done: true,
            usage,
            ..Self::default()
        }
    }

    /// Sets the usage.
    pub fn with_usage(mut self, usage: TokenUsage) -> Self {
        self.usage = Some(usage);
        self
    }

    /// Sets the completed reasoning.
    pub fn with_reasoning(mut self, reasoning: Vec<Reasoning>) -> Self {
        self.reasoning = reasoning;
        self
    }

    /// Sets the completed tool calls.
    pub fn with_tool_calls(mut self, calls: Vec<ToolCall>) -> Self {
        self.tool_calls = calls;
        self
    }

    /// Sets the provider data.
    pub fn with_provider_data(mut self, data: serde_json::Value) -> Self {
        self.provider_data = Some(data);
        self
    }

    /// Sets the piece of the answer this chunk carries.
    pub fn with_text(mut self, delta: impl Into<String>) -> Self {
        self.delta = delta.into();
        self
    }

    /// Sets why the model stopped.
    pub fn with_finish_reason(mut self, reason: FinishReason) -> Self {
        self.finish_reason = Some(reason);
        self
    }
}

/// A streamed reply.
pub type ChatStream = Pin<Box<dyn Stream<Item = Result<StreamChunk, ModelError>> + Send>>;

/// A reply parsed into `T`.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct StructuredResponse<T> {
    /// The JSON text.
    pub raw: String,
    /// The parsed value.
    pub data: T,
    /// The model that answered.
    pub model: String,
    /// Tokens used.
    pub usage: TokenUsage,
}
