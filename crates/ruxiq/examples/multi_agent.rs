//! Several agents working together: an agent used as a tool, a supervisor with workers, and a swarm whose members
//! hand the conversation to each other.
//!
//! ```text
//! cargo run -p ruxiq --example multi_agent --features multi
//! ```
//!
//! The same patterns exist as graphs (`ruxiq::graph::prebuilt::{Supervisor, Swarm}`) when you want checkpoints,
//! interrupts and streaming per step.

use ruxiq::multi::{Member, Worker, supervise};
use ruxiq::prelude::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use serde_json::json;

fn scripted(replies: Vec<Reply>) -> Arc<ScriptedLlm> {
    Arc::new(ScriptedLlm::new(replies))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. An agent as a tool: the caller sends a task, gets the sub-agent's answer back
    let researcher = Arc::new(
        Agent::builder(scripted(vec![Reply::text("Rust 1.0 shipped in May 2015.")]))
            .name("researcher")
            .system_prompt("You find facts. Be brief.")
            .build()?,
    );
    let lead = Agent::builder(scripted(vec![
        Reply::call("researcher", json!({"task": "When did Rust 1.0 ship?"})),
        Reply::text("Rust 1.0 came out in May 2015."),
    ]))
    .tool(Arc::new(
        AgentTool::new(
            "researcher",
            "Looks up facts. Input: the question.",
            researcher,
        )
        .max_depth(2),
    ))
    .build()?;
    println!(
        "agent as tool: {}",
        lead.run("When was Rust 1.0?")
            .await?
            .text()
            .unwrap_or_default()
    );

    // 2. A supervisor that delegates to workers and combines their answers
    let writer = Arc::new(
        Agent::builder(scripted(vec![Reply::text("A crisp paragraph.")]))
            .name("writer")
            .build()?,
    );
    let fact_checker = Arc::new(
        Agent::builder(scripted(vec![Reply::text("All facts check out.")]))
            .name("checker")
            .build()?,
    );
    let manager = supervise(
        Agent::builder(scripted(vec![
            Reply::call("writer", json!({"task": "Write about Rust 1.0"})),
            Reply::call("checker", json!({"task": "Check: A crisp paragraph."})),
            Reply::text("Here is a checked paragraph about Rust 1.0."),
        ]))
        .name("manager")
        .system_prompt("Have `writer` draft and `checker` verify, then answer."),
        &[
            Worker::new("writer", "Writes prose. Input: what to write.", writer),
            Worker::new("checker", "Checks facts. Input: the text.", fact_checker),
        ],
    )
    .build()?;
    println!(
        "supervisor: {}",
        manager
            .run("A paragraph on Rust 1.0")
            .await?
            .text()
            .unwrap_or_default()
    );

    // 3. A swarm: each member can hand the conversation to another with `transfer_to_<name>`
    let triage = Agent::builder(scripted(vec![Reply::call(
        "transfer_to_billing",
        json!({"context": "customer was charged twice"}),
    )]))
    .system_prompt("Route the customer to billing or tech.");
    let billing = Agent::builder(scripted(vec![Reply::text(
        "I refunded the duplicate charge.",
    )]))
    .system_prompt("You handle charges and refunds.");
    let swarm = Swarm::new(vec![
        Member::new("triage", "Routes customers", triage),
        Member::new("billing", "Charges, invoices, refunds", billing),
    ])?
    .max_handoffs(4);
    let report = swarm.run("I was charged twice!", RunOptions::new()).await?;
    println!(
        "swarm {:?}: {}",
        report.path,
        report.report.text().unwrap_or_default()
    );
    Ok(())
}
