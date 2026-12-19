//! An agent with a tool, in a few lines.
//!
//! ```text
//! cargo run -p ruxiq --example quickstart --features agent,tools
//! ```
//!
//! The model here is scripted, so the program runs anywhere; swap in a real one (see the `providers` example) and
//! nothing else changes.

use ruxiq::prelude::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use serde_json::json;

/// Current weather for a city.
///
/// # Arguments
/// * `city` - City name, e.g. "Oslo".
#[tool(read_only)]
async fn weather(city: String) -> String {
    format!("It is 7°C and cloudy in {city}.")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // a real model decides this by itself: first call the tool, then answer from its result
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("weather", json!({"city": "Oslo"})),
        Reply::text("Yes, take a jacket: it is 7°C and cloudy in Oslo."),
    ]));

    let agent = Agent::builder(llm)
        .system_prompt("You are a helpful assistant. Use tools when they help.")
        .tool(Arc::new(weather_tool()))
        .build()?;

    let report = agent.run("Do I need a jacket in Oslo today?").await?;
    println!("{}", report.text().unwrap_or("(no answer)"));
    println!(
        "status {:?}, {} steps, {} tokens",
        report.status, report.steps, report.usage.total_tokens
    );
    assert_eq!(report.status, RunStatus::Completed);
    Ok(())
}
