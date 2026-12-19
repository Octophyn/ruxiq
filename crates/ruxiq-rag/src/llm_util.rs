//! Shared plumbing for features that ask a model for structured JSON.

use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Prompt, PromptConfig};
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::error::{RagError, Result};

/// Untrusted text must not be able to close the tag that fences it.
pub(crate) fn fence(text: &str, tag: &str) -> String {
    text.replace(&format!("</{tag}"), &format!("<\\/{tag}"))
}

/// Trims, collapses whitespace and caps the length; `None` if nothing is left.
pub(crate) fn clean(s: &str, max_chars: usize) -> Option<String> {
    let s: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let s: String = s.chars().take(max_chars).collect();
    (!s.is_empty()).then_some(s)
}

/// Asks `llm` (temperature 0) for JSON matching `schema` and deserializes it.
pub(crate) async fn ask_json<T: DeserializeOwned>(
    llm: &dyn LLM,
    system: &str,
    user: String,
    schema: Value,
) -> Result<T> {
    let config = PromptConfig::builder()
        .system_prompt(system)
        .temperature(0.0)
        .build();
    let response = llm.run_json(Prompt::new(user, config), schema).await?;
    serde_json::from_str(&response.text).map_err(|e| RagError::Llm(format!("invalid JSON: {e}")))
}
