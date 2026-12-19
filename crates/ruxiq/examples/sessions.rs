//! Sessions and artifacts: a runner with sessions and scoped state, state in instructions, tools that reach
//! the session, artifacts, and a sequential workflow of agents.
//!
//! ```text
//! cargo run -p ruxiq --example sessions --features session,graph
//! ```

use ruxiq::graph::prebuilt::{FlowState, Sequential};
use ruxiq::prelude::*;
use ruxiq::session::{Artifact, SessionHandle, SessionKey, artifact_tools};
use ruxiq_testkit::{Reply, ScriptedLlm};
use serde_json::{Map, json};

/// Sets the user's plan, for every session of this user.
///
/// # Arguments
/// * `plan` - "free" or "pro".
#[tool]
async fn set_plan(ctx: &ToolContext, plan: String) -> Result<String, ToolError> {
    let session = ctx
        .extension::<SessionHandle>()
        .ok_or_else(|| ToolError::failed("runs only inside a session"))?;
    session.set("user:plan", plan.clone()); // `user:` keys are shared by the user's sessions
    session.set("temp:changed", true); // `temp:` keys last one turn
    Ok(format!("plan set to {plan}"))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // --- Runner, sessions and state -----------------------------------------------------------
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("set_plan", json!({"plan": "pro"})),
        Reply::text("Done, you are on pro now."),
        Reply::call(
            "save_artifact",
            json!({"name": "summary.md", "content": "# Upgrade\nAda moved to pro."}),
        ),
        Reply::text("I saved a summary."),
        Reply::text("You are on the pro plan."),
    ]));
    let mut builder = Agent::builder(llm)
        .name("support")
        // filled from session state each turn; `?` means "empty when missing"
        .system_prompt("You help a customer on the {user:plan?} plan.")
        .output_key("last_answer") // the answer is also saved in session state
        .tool(Arc::new(set_plan_tool()));
    for tool in artifact_tools() {
        builder = builder.tool(tool); // save_artifact, load_artifact, list_artifacts
    }
    let artifacts = Arc::new(InMemoryArtifacts::new()); // FsArtifacts, S3Artifacts, PostgresStore in production
    let runner = Runner::new(
        "shop",
        Arc::new(builder.build()?),
        Arc::new(InMemorySessions::new()),
    )
    .artifacts(artifacts.clone());

    let t1 = runner
        .run("ada", "chat-1", "Upgrade me to pro.", RunOptions::new())
        .await?;
    println!("chat-1: {}", t1.text().unwrap_or_default());
    let t2 = runner
        .run("ada", "chat-1", "Write that down.", RunOptions::new())
        .await?;
    println!("chat-1: {}", t2.text().unwrap_or_default());
    println!("  state: {}", serde_json::to_string(&t2.session.state)?);

    // another session of the same user sees `user:` state, not the session's own keys
    let t3 = runner
        .run("ada", "chat-2", "Which plan am I on?", RunOptions::new())
        .await?;
    println!(
        "chat-2: {}  (user:plan = {})",
        t3.text().unwrap_or_default(),
        t3.session.state["user:plan"]
    );

    let scope = SessionKey::new("shop", "ada", "chat-1");
    let (info, summary) = artifacts
        .load(&scope, "summary.md", None)
        .await?
        .expect("saved by the tool");
    println!(
        "artifact summary.md v{}: {:?}",
        info.version,
        String::from_utf8_lossy(&summary.data)
    );
    // your own code saves artifacts too, e.g. an upload; `user:` names are visible in all of the user's sessions
    artifacts
        .save(
            &scope,
            "user:upload.txt",
            &Artifact::text("Invoice 2026-114"),
        )
        .await?;

    // --- Workflow agents: one after another, handing results over by name ----------------------
    let researcher = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text(
        "solar is cheap",
    )])))
    .name("researcher")
    .system_prompt("Research {topic}.")
    .output_key("findings")
    .build()?;
    let writer = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text(
        "Solar power is now cheap.",
    )])))
    .name("writer")
    .system_prompt("Write about {topic} using: {findings}")
    .build()?;
    let flow = Sequential::new("report")
        .agent(Arc::new(researcher))
        .agent(Arc::new(writer))
        .graph()?
        .compile()?;
    let mut values = Map::new();
    values.insert("topic".into(), json!("energy"));
    let run = flow
        .invoke(
            FlowState::update()
                .values(values)
                .messages(vec![Message::user("Write the report.")]),
        )
        .await?;
    println!("findings: {}", run.state.values["findings"]);
    println!(
        "report: {}",
        run.state
            .messages
            .last()
            .map(|m| m.content.as_str())
            .unwrap_or_default()
    );
    Ok(())
}
