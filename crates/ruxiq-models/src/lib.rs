//! Provider-agnostic model layer for Ruxiq.
//!
//! * [`llm::LLM`] — chat, streaming and structured output behind one trait.
//! * [`embedding::EmbeddingModel`] — text embeddings.
//! * [`router::Router`] — an `LLM` that spreads requests over several providers.
//!
//! * [`template`] — prompt, chat and few-shot templates.
//!
//! Providers are feature gated: `ollama` (default), `openai`, `anthropic`, `gemini`. Any other model plugs in by
//! implementing [`llm::LLM`] or [`embedding::EmbeddingModel`].
#![warn(missing_docs)]

/// Embedding models.
pub mod embedding;
/// Errors.
pub mod error;
#[cfg(feature = "gemini")]
pub mod gcp;
/// Chat models and the providers.
pub mod llm;
/// Messages, prompts and attachments.
pub mod prompt;
pub mod reliability;
/// Replies, streams and token usage.
pub mod response;
/// Routing over several models.
pub mod router;
pub mod template;
/// Tool definitions and calls.
pub mod tool;

#[cfg(feature = "http")]
pub mod http;
