//! Long-term memory: an agent saves what a user tells it, and recalls it in a later conversation.
//!
//! ```text
//! cargo run -p ruxiq --example memory --features agent-memory,memory-agent-tool
//! ```
//!
//! Memories belong to a user and tenant, taken from the run's principal, so one user's memories never reach
//! another. Use `SqliteStore` (feature `memory-sqlite`) or `PostgresStore` to keep them, and a real embedding model.

use ruxiq::agent::MemoryContext;
use ruxiq::memory::memory_tools;
use ruxiq::prelude::*;
use ruxiq_testkit::{HashEmbedder, Reply, ScriptedLlm};
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let memory = Arc::new(
        MemoryManager::new(Arc::new(InMemoryStore::new()))
            .embedder(Arc::new(HashEmbedder::new(128)))
            .redact_common_pii(), // e-mail addresses, phone and card numbers never reach the store
    );

    let llm = Arc::new(ScriptedLlm::new(vec![
        // conversation 1: the model decides the preference is worth keeping
        Reply::call("remember", json!({"text": "Prefers green tea, no sugar"})),
        Reply::text("Noted: green tea, no sugar."),
        // conversation 2: the memory is already in the system prompt
        Reply::text("Your usual green tea, no sugar?"),
    ]));
    let mut builder = Agent::builder(llm)
        .name("barista")
        .system_prompt("Use `remember` for lasting preferences. Never store secrets.")
        // recalls relevant memories at the start of each turn and adds them to the system prompt
        .context_provider(Arc::new(
            MemoryContext::new(memory.clone(), "barista").limit(5),
        ));
    for tool in memory_tools(memory.clone(), "barista") {
        builder = builder.tool(tool); // remember, recall, forget
    }
    let agent = builder.build()?;

    let ada = || RunOptions::new().principal(Principal::anonymous().subject("ada").tenant("cafe"));
    let first = agent
        .run_with("I always take green tea, no sugar.", ada())
        .await?;
    println!("1: {}", first.text().unwrap_or_default());

    // a new conversation (a new run, no shared history)
    let second = agent
        .run_with("Some tea, please, the way I like it.", ada())
        .await?;
    println!("2: {}", second.text().unwrap_or_default());
    println!(
        "recalled into the prompt: {}",
        second.state.recalled.as_deref().unwrap_or("(nothing)")
    );

    // your own code can read and write memories too
    let caller = Caller::new("cafe").user("ada");
    for r in memory
        .recall(&caller, RecallQuery::new("tea").limit(3))
        .await?
    {
        println!("memory: {} ({:?})", r.memory.text, r.memory.scope);
    }
    Ok(())
}
