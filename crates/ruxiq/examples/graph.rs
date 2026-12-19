//! A stateful graph: typed state with reducers, a loop with a router, a question to a person, and
//! checkpoints so the run can stop and continue later.
//!
//! ```text
//! cargo run -p ruxiq --example graph --features graph
//! ```
//!
//! More graph programs (streaming, subgraphs, map-reduce, time travel, agents in graphs, memory) are in
//! `crates/ruxiq-graph/examples/`.

use ruxiq::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, Default, Serialize, Deserialize, GraphState)]
struct Article {
    topic: String,
    draft: String,
    /// Drafts written so far.
    #[reducer(add)]
    revisions: u32,
    /// Every reviewer comment, oldest first.
    #[reducer(append)]
    comments: Vec<String>,
    published: bool,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let graph = StateGraph::<Article>::new("article")
        .node("write", |s: Article, _ctx| async move {
            // a real graph would call an agent or model here (`AgentNode`, `ModelNode`)
            let draft = format!("{} (draft {})", s.topic, s.revisions + 1);
            Ok(Article::update().draft(draft).revisions(1u32))
        })
        .node("review", |s: Article, _ctx| async move {
            let comment = if s.revisions < 2 {
                "needs an example"
            } else {
                "good"
            };
            Ok(Article::update().comments(vec![format!("{}: {comment}", s.draft)]))
        })
        .node("approve", |s: Article, ctx: NodeCtx| async move {
            // stops the run; the answer arrives with `resume`, possibly days later in another process
            let publish: bool = ctx.interrupt(json!({"publish?": s.draft}))?;
            Ok(Command::update(Article::update().published(publish)).goto(END))
        })
        .edge(START, "write")
        .edge("write", "review")
        .route_to("review", ["write", "approve"], |s: &Article| {
            let last = s.comments.last().map(String::as_str).unwrap_or("");
            if last.ends_with("good") {
                "approve"
            } else {
                "write"
            }
        })
        .checkpoints(Arc::new(InMemoryCheckpoints::new())) // SqliteCheckpoints / PostgresStore to survive restarts
        .compile()?;
    println!("{}", graph.mermaid());

    let thread = RunConfig::thread("article-7");
    let run = graph
        .invoke_with(
            Article::update().topic("Rust ownership".to_owned()),
            thread.clone(),
        )
        .await?;
    assert_eq!(run.status, GraphStatus::Interrupted);
    println!("waiting for a person: {:?}", run.state.comments);

    let run = graph.resume(true, thread).await?;
    assert_eq!(run.status, GraphStatus::Completed);
    println!(
        "published {:?} after {} drafts",
        run.state.draft, run.state.revisions
    );
    Ok(())
}
