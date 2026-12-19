//! Calls the real hosted APIs. Ignored by default; run with the keys set:
//! `cargo test -p ruxiq-models --all-features --test live -- --ignored`. A test whose key is missing passes
//! without calling anything.
#![cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]

use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Prompt, PromptConfig, Thinking};
use ruxiq_testkit::conformance::{LlmCapabilities, llm};

fn has(var: &str) -> bool {
    let set = std::env::var(var).is_ok_and(|v| !v.trim().is_empty());
    if !set {
        eprintln!("{var} is not set; skipping");
    }
    set
}

fn caps() -> LlmCapabilities {
    LlmCapabilities::all().time_limit(std::time::Duration::from_secs(120))
}

async fn reasons(model: &dyn LLM) {
    let config = PromptConfig::builder()
        .thinking(Thinking::Low)
        .max_tokens(4_000)
        .build();
    let r = model
        .run(Prompt::new(
            "What is 17 * 23? Answer with the number only.",
            config,
        ))
        .await
        .unwrap();
    assert!(r.text.contains("391"), "{}", r.text);
}

#[cfg(feature = "openai")]
#[tokio::test]
#[ignore]
async fn live_openai() {
    if !has("OPENAI_API_KEY") {
        return;
    }
    use ruxiq_models::llm::{OpenAI, OpenAIConfig};
    let model_name = std::env::var("OPENAI_MODEL").unwrap_or_else(|_| "gpt-5-mini".into());
    let model = OpenAI::new(OpenAIConfig::from_env(model_name).unwrap()).unwrap();
    llm(&model, caps()).await;
    reasons(&model).await;
}

#[cfg(feature = "anthropic")]
#[tokio::test]
#[ignore]
async fn live_anthropic() {
    if !has("ANTHROPIC_API_KEY") {
        return;
    }
    use ruxiq_models::llm::{Anthropic, AnthropicConfig};
    let model_name = std::env::var("ANTHROPIC_MODEL").unwrap_or_else(|_| "claude-opus-5-5".into());
    let model = Anthropic::new(AnthropicConfig::from_env(model_name).unwrap()).unwrap();
    llm(&model, caps()).await;
    reasons(&model).await;
}

#[cfg(feature = "gemini")]
#[tokio::test]
#[ignore]
async fn live_gemini() {
    if !has("GEMINI_API_KEY") && !has("GOOGLE_CLOUD_PROJECT") {
        return;
    }
    use ruxiq_models::llm::{Gemini, GeminiConfig};
    let model_name = std::env::var("GEMINI_MODEL").unwrap_or_else(|_| "gemini-3-flash".into());
    let model = Gemini::new(GeminiConfig::from_env(model_name).unwrap()).unwrap();
    llm(&model, caps()).await;
    reasons(&model).await;
}
