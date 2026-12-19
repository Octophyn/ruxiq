//! Agents from a configuration file: the file declares what exists, your code supplies what the file can only
//! name (here a model, an embedding model and a tool) through the `Catalog`.
//!
//! ```text
//! cargo run -p ruxiq --example config --features config
//! ```
//!
//! The `ruxiq` command line runs the same files: `ruxiq check`, `ruxiq run support "hi"`, `ruxiq serve`,
//! `ruxiq knowledge sync handbook`.

use ruxiq::config::{Format, StringSource};
use ruxiq::prelude::*;
use ruxiq_testkit::{HashEmbedder, Reply, ScriptedLlm};
use serde_json::json;

const CONFIG: &str = r#"
knowledge:
  handbook:
    embedding: { provider: catalog, model: test-embedder }    # or ollama / openai / gemini
    hybrid: true
    sources: ["${HANDBOOK_DIR}"]
    description: Searches the employee handbook.

sessions: {}            # in memory; `sqlite: data/sessions.db` or store.postgres to keep them

agents:
  support:
    system_prompt: "Answer from the handbook. Cite sources."
    model: { provider: catalog, model: scripted }             # or { provider: anthropic, model: ..., api_key_env: ANTHROPIC_API_KEY }
    knowledge: [handbook]                                     # adds the `search_handbook` tool
    tools: { use: [holidays_left] }
    limits: { max_steps: 6 }
"#;

/// Days of holiday the employee has left this year.
#[tool(read_only)]
async fn holidays_left(ctx: &ToolContext) -> u32 {
    if ctx.principal.subject.as_deref() == Some("ada") {
        12
    } else {
        0
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("ruxiq-example-handbook-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    std::fs::write(
        dir.join("holidays.md"),
        "# Holidays\nEveryone gets 25 days a year. Unused days expire in March.",
    )?;
    let catalog = Catalog::new()
        .llm(
            "scripted",
            Arc::new(ScriptedLlm::new(vec![
                Reply::call("search_handbook", json!({"query": "unused holidays"})),
                Reply::call("holidays_left", json!({})),
                Reply::text("You have 12 days left; unused days expire in March [1]."),
            ])),
        )
        .embedder("test-embedder", Arc::new(HashEmbedder::new(128)))
        .tool(Arc::new(holidays_left_tool()));

    // `${VAR}` in a file is filled from the environment when it is loaded, which keeps paths and secrets out of
    // it; this program fills in its temporary directory itself
    let text = CONFIG.replace("${HANDBOOK_DIR}", &dir.display().to_string());
    let config = Config::load(&[&StringSource::new(text, Format::Yaml)]).await?;
    let app = config.build(&catalog).await?; // connects, opens and checks everything now, not on first use

    for (source, report) in app.sync_knowledge("handbook").await? {
        println!(
            "synced {source}: {} chunks added",
            report.ingest.chunks_added
        );
    }

    let runner = app.runner("support").expect("sessions are configured");
    let opts = RunOptions::new().principal(Principal::anonymous().subject("ada").tenant("acme"));
    let turn = runner
        .run("ada", "chat-1", "How many holidays do I have left?", opts)
        .await?;
    println!("{}", turn.text().unwrap_or_default());

    std::fs::remove_dir_all(&dir)?;
    Ok(())
}
