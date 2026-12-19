//! A person in the loop: the graph stops with a question, is saved, and carries on with the answer, in this process or
//! another one, now or next week.
//!
//! `cargo run -p ruxiq-graph --example graph_human_in_the_loop`

use std::sync::Arc;

use ruxiq_graph::{
    BoxError, Command, END, GraphState, GraphStatus, InMemoryCheckpoints, NodeCtx, RunConfig,
    START, StateGraph,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, Default, Serialize, Deserialize, GraphState)]
struct Mail {
    to: String,
    text: String,
    sent: bool,
}

#[tokio::main]
pub async fn main() -> Result<(), BoxError> {
    let graph = StateGraph::<Mail>::new("mail")
        .node("write", |s: Mail, _| async move {
            Ok(Mail::update().text(format!("Dear {},", s.to)))
        })
        .node("review", |s: Mail, ctx: NodeCtx| async move {
            // The node starts again from the top when the answer arrives, and `interrupt` then returns it. Put work
            // that must not happen twice in `ctx.once`.
            let answer: String = ctx.interrupt(json!({"send this?": s.text}))?;
            Ok(match answer.as_str() {
                "yes" => Command::new().goto("send"),
                "no" => Command::new().goto(END),
                edited => Command::update(Mail::update().text(edited)).goto("review"),
            })
        })
        .node("send", |_, _| async { Ok(Mail::update().sent(true)) })
        .edge(START, "write")
        .edge("write", "review")
        // use `SqliteCheckpoints` or PostgreSQL to outlive the process
        .checkpoints(Arc::new(InMemoryCheckpoints::new()))
        .compile()?;

    let thread = RunConfig::thread("mail-1");
    let run = graph
        .invoke_with(Mail::update().to("Ada"), thread.clone())
        .await?;
    assert_eq!(run.status, GraphStatus::Interrupted);
    println!("asked: {}", run.interrupts[0].payload);

    let run = graph.resume("Hello Ada!", thread.clone()).await?;
    println!("asked again: {}", run.interrupts[0].payload);

    let run = graph.resume("yes", thread).await?;
    println!("{:?}", run.state);
    assert!(run.is_completed() && run.state.sent && run.state.text == "Hello Ada!");
    Ok(())
}
