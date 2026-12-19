//! Model-backed judgements used to keep memory tidy: summarising and spotting contradictions.

use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Message, Prompt, PromptConfig};

use crate::error::Result;

/// Condenses several memories into one.
#[async_trait]
pub trait Summarizer: Send + Sync {
    /// One text that keeps what matters from `texts`.
    async fn summarize(&self, texts: &[String]) -> Result<String>;
}

/// Decides whether a new statement contradicts an older one.
#[async_trait]
pub trait ContradictionDetector: Send + Sync {
    /// Whether `new` contradicts `old`.
    async fn contradicts(&self, new: &str, old: &str) -> Result<bool>;
}

async fn ask(llm: &dyn LLM, system: &str, user: String) -> Result<String> {
    let cfg = PromptConfig::builder()
        .system_prompt(system.to_string())
        .build();
    let prompt = Prompt::new("", cfg).with_history(vec![Message::user(user)]);
    Ok(llm.run(prompt).await?.text)
}

/// Summarizes with a language model.
pub struct LlmSummarizer(pub Arc<dyn LLM>);

#[async_trait]
impl Summarizer for LlmSummarizer {
    async fn summarize(&self, texts: &[String]) -> Result<String> {
        let list = texts
            .iter()
            .map(|t| format!("- {t}"))
            .collect::<Vec<_>>()
            .join("\n");
        ask(
            self.0.as_ref(),
            "You merge related notes into one short, factual note. Keep names, numbers and decisions. Reply with only the note.",
            list,
        )
        .await
    }
}

/// Detects contradictions with a language model.
pub struct LlmContradiction(pub Arc<dyn LLM>);

#[async_trait]
impl ContradictionDetector for LlmContradiction {
    async fn contradicts(&self, new: &str, old: &str) -> Result<bool> {
        let answer = ask(
            self.0.as_ref(),
            "You compare two statements. Reply with exactly YES if they cannot both be true at the same time, otherwise NO.",
            format!("Statement A: {old}\nStatement B: {new}"),
        )
        .await?;
        Ok(answer.trim().to_ascii_uppercase().starts_with("YES"))
    }
}
