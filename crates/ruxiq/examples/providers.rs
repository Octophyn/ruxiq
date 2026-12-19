//! The same agent on OpenAI, Anthropic, Gemini or Ollama: only the model changes.
//!
//! ```text
//! RUXIQ_PROVIDER=anthropic RUXIQ_MODEL=claude-sonnet-5-5 ANTHROPIC_API_KEY=... \
//!     cargo run -p ruxiq --example providers --features agent,openai,anthropic,gemini
//! RUXIQ_PROVIDER=openai    RUXIQ_MODEL=...  OPENAI_API_KEY=...
//! RUXIQ_PROVIDER=gemini    RUXIQ_MODEL=...  GEMINI_API_KEY=...      (or GOOGLE_CLOUD_PROJECT for Vertex AI)
//! RUXIQ_PROVIDER=ollama    RUXIQ_MODEL=qwen3:4b                     (OLLAMA_HOST if not on localhost:11434)
//! ```
//!
//! Without `RUXIQ_PROVIDER` it talks to a local OpenAI-compatible test server, which shows the other common case:
//! any service that speaks the OpenAI protocol (vLLM, LiteLLM, a gateway) works through `OpenAIConfig::base_url`.
//! Keys are read from the environment, never from code.

use ruxiq::models::llm::{GeminiConfig, OpenAIConfig};
use ruxiq::prelude::*;
use ruxiq_testkit::ModelServer;

fn model_name(default: Option<&str>) -> Result<String, String> {
    std::env::var("RUXIQ_MODEL")
        .ok()
        .filter(|m| !m.trim().is_empty())
        .or(default.map(str::to_owned))
        .ok_or_else(|| "set RUXIQ_MODEL to the model to use".to_owned())
}

/// The model to use, and the local mock server behind it when no provider is chosen.
type Chosen = (Arc<dyn LLM>, Option<ModelServer>);

fn model() -> Result<Chosen, Box<dyn std::error::Error>> {
    let provider = std::env::var("RUXIQ_PROVIDER").unwrap_or_default();
    let llm: Arc<dyn LLM> = match provider.as_str() {
        "openai" => Arc::new(OpenAI::new(OpenAIConfig::from_env(model_name(None)?)?)?),
        "anthropic" => Arc::new(Anthropic::new(AnthropicConfig::from_env(model_name(
            None,
        )?)?)?),
        "gemini" => Arc::new(Gemini::new(GeminiConfig::from_env(model_name(None)?)?)?),
        "ollama" => Arc::new(Ollama::new(OllamaConfig::from_env(model_name(Some(
            "qwen3:4b",
        ))?)?)?),
        "" => {
            // any OpenAI-compatible endpoint: here a test server that answers "reply: <message>"
            let server = ModelServer::start()?;
            let config =
                OpenAIConfig::new("not-a-real-key", "test-model").base_url(server.base_url());
            return Ok((Arc::new(OpenAI::new(config)?), Some(server)));
        }
        other => {
            return Err(format!(
                "unknown RUXIQ_PROVIDER `{other}`: use openai, anthropic, gemini or ollama"
            )
            .into());
        }
    };
    Ok((llm, None))
}

/// Adds two numbers exactly.
///
/// # Arguments
/// * `a` - The first number.
/// * `b` - The second number.
#[tool(read_only, idempotent)]
fn add(a: f64, b: f64) -> f64 {
    a + b
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (llm, _server) = model()?;
    println!("model: {} / {}", llm.provider(), llm.model());

    let agent = Agent::builder(llm)
        .system_prompt("You are concise. Use tools when they help.")
        .tool(Arc::new(add_tool()))
        .build()?;
    let report = agent.run("What is 21.5 + 20.5? Use the add tool.").await?;
    println!("{}", report.text().unwrap_or("(no answer)"));
    println!("{:?}, {} tokens", report.status, report.usage.total_tokens);
    Ok(())
}
