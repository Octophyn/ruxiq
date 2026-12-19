//! A workflow: a DAG of tasks with dependencies, retries, a human approval and resumable state.
//!
//! ```text
//! cargo run -p ruxiq --example workflow --features workflow
//! ```
//!
//! Workflows suit fixed business processes (the steps are known in advance); graphs suit agent loops that decide
//! their own next step. Both can call agents.

use ruxiq::prelude::*;
use ruxiq::workflow::{
    ApprovalDecision, InMemoryStateStore, Node, StateStore, WorkflowControl, WorkflowStatus,
};
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let wf = Workflow::new("monthly-report")
        .node(Node::task("revenue", |_| async { Ok(json!(120)) }))
        .node(Node::task("costs", |_| async { Ok(json!(45)) }))
        .node(
            Node::task("profit", |ctx| async move {
                let revenue: i64 = ctx.get("revenue")?;
                let costs: i64 = ctx.get("costs")?;
                let tax = ctx
                    .input("tax_rate")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                Ok(json!(((revenue - costs) as f64 * (1.0 - tax)) as i64))
            })
            .after(["revenue", "costs"]),
        )
        .node(
            Node::approval("sign_off", |ctx| {
                format!(
                    "Publish a profit of {}?",
                    ctx.output("profit").cloned().unwrap_or_default()
                )
            })
            .after(["profit"]),
        )
        .node(
            Node::task("publish", |ctx| async move {
                Ok(json!(format!(
                    "published profit {}",
                    ctx.get::<i64>("profit")?
                )))
            })
            .after(["sign_off"]),
        );
    wf.validate()?; // unknown dependencies, cycles, duplicate ids

    // the state is saved after every node; FileStateStore or PostgresStore survive restarts
    let store = Arc::new(InMemoryStateStore::new());
    let engine = Engine::new().store(store.clone());
    let state = engine.run(&wf, json!({"tax_rate": 0.25})).await?;
    assert_eq!(state.status, WorkflowStatus::WaitingApproval);
    for (node, prompt) in state.waiting_approval() {
        println!("{node} waits: {prompt}");
    }

    // later, perhaps in another process: load, decide, resume
    let mut state = store.load(&state.run_id).await?.expect("saved");
    let decision = ApprovalDecision::Approve {
        note: Some("ok".into()),
    };
    engine
        .resolve_approval(&mut state, "sign_off", decision)
        .await?;
    let state = engine.resume(&wf, state, WorkflowControl::new()).await?;
    assert_eq!(state.status, WorkflowStatus::Completed);
    println!(
        "publish: {}",
        state.output("publish").cloned().unwrap_or_default()
    );
    Ok(())
}
