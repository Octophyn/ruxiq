#[cfg(feature = "anthropic")]
mod anthropic;
#[cfg(feature = "gemini")]
mod gemini;
#[cfg(feature = "ollama")]
mod ollama;
#[cfg(feature = "openai")]
mod openai;

#[cfg(feature = "anthropic")]
pub use anthropic::{Anthropic, AnthropicConfig, AnthropicJsonMode, AnthropicThinking};
#[cfg(feature = "gemini")]
pub use gemini::{Gemini, GeminiAuth, GeminiConfig, GeminiThinking};
#[cfg(feature = "ollama")]
pub use ollama::{Ollama, OllamaConfig};
#[cfg(feature = "openai")]
pub use openai::{OpenAI, OpenAIConfig};

use std::sync::Arc;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::error::ModelError;
use crate::prompt::Prompt;
use crate::response::{ChatResponse, ChatStream, StructuredResponse};

/// A chat model. Object safe (apart from `structured_run`, which is gated on
/// `Self: Sized`), so providers can be held as `Arc<dyn LLM>`.
///
/// Implementors must guarantee:
/// - `stream` yields deltas that concatenate to the same reply `run` would give; each tool call appears once, in
///   the chunk that completes it; usage, when known, comes on a chunk (usually the last). The stream ending marks
///   the end of the reply.
/// - Failures that can be detected before any output (bad credentials, rate limits, unreachable provider) are
///   returned from `stream` itself, not as the first item: a [`Router`](crate::router::Router) falls back only then.
/// - Errors are mapped to the matching [`ModelError`] variant ([`ModelError::from_status`] does this for HTTP), so
///   retry and fallback decisions ([`ModelError::is_retryable`]) work.
/// - Cancellation is by dropping the future or stream; nothing may depend on it running to completion.
///
/// Only `structured_run` has a default: it calls `run_json` with the JSON schema of `T` and deserializes the text.
///
/// Check an implementation with `ruxiq_testkit::conformance::llm`.
#[async_trait]
pub trait LLM: Send + Sync {
    /// Provider identifier, e.g. `"ollama"`.
    fn provider(&self) -> &str;

    /// Model name requests are sent to.
    fn model(&self) -> &str;

    /// Sends the prompt and waits for the whole reply.
    async fn run(&self, prompt: Prompt) -> Result<ChatResponse, ModelError>;

    /// Sends the prompt and streams the reply.
    async fn stream(&self, prompt: Prompt) -> Result<ChatStream, ModelError>;

    /// Runs the prompt constrained to `schema`; `ChatResponse::text` is the JSON document.
    async fn run_json(&self, prompt: Prompt, schema: Value) -> Result<ChatResponse, ModelError>;

    /// Runs the prompt and deserializes the answer into `T`.
    async fn structured_run<T>(&self, prompt: Prompt) -> Result<StructuredResponse<T>, ModelError>
    where
        T: JsonSchema + DeserializeOwned + Send,
        Self: Sized,
    {
        let schema = serde_json::to_value(schemars::schema_for!(T))?;
        let response = self.run_json(prompt, schema).await?;
        let data = serde_json::from_str(&response.text)?;
        Ok(StructuredResponse {
            raw: response.text,
            data,
            model: response.model,
            usage: response.usage,
        })
    }
}

#[async_trait]
impl<L: LLM + ?Sized> LLM for Arc<L> {
    fn provider(&self) -> &str {
        (**self).provider()
    }

    fn model(&self) -> &str {
        (**self).model()
    }

    async fn run(&self, prompt: Prompt) -> Result<ChatResponse, ModelError> {
        (**self).run(prompt).await
    }

    async fn stream(&self, prompt: Prompt) -> Result<ChatStream, ModelError> {
        (**self).stream(prompt).await
    }

    async fn run_json(&self, prompt: Prompt, schema: Value) -> Result<ChatResponse, ModelError> {
        (**self).run_json(prompt, schema).await
    }
}
