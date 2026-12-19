//! Branches: a router picks the way, parallel branches run at the same time, a join waits for both, and a loop repeats
//! until the result is good enough.
//!
//! `cargo run -p ruxiq-graph --example graph_branching`

use ruxiq_graph::{BoxError, Command, END, GraphState, Next, START, StateGraph};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, GraphState)]
struct Article {
    topic: String,
    /// Written by two branches at once, so it needs a reducer that combines.
    #[reducer(append)]
    facts: Vec<String>,
    draft: String,
    #[reducer(add)]
    revisions: i64,
}

#[tokio::main]
pub async fn main() -> Result<(), BoxError> {
    let graph = StateGraph::<Article>::new("article")
        .node("web", |s: Article, _| async move {
            Ok(Article::update().facts(vec![format!("the web on {}", s.topic)]))
        })
        .node("papers", |s: Article, _| async move {
            Ok(Article::update().facts(vec![format!("papers on {}", s.topic)]))
        })
        .node("write", |s: Article, _| async move {
            let draft = format!("{} (revision {})", s.facts.join(" and "), s.revisions + 1);
            Ok(Article::update().draft(draft).revisions(1))
        })
        // a node can also choose what comes next itself
        .node("decline", |_, _| async {
            Ok(Command::update(Article::update().draft("no topic given")).goto(END))
        })
        .route_to(START, ["web", "papers", "decline"], |s: &Article| {
            if s.topic.is_empty() {
                Next::to("decline")
            } else {
                Next::all(["web", "papers"])
            }
        })
        .join(["web", "papers"], "write")
        .route_to("write", ["write", END], |s: &Article| {
            if s.revisions < 3 { "write" } else { END }
        })
        .compile()?;

    println!("{}", graph.mermaid());
    let run = graph.invoke(Article::update().topic("rust")).await?;
    println!("{}", run.state.draft);
    assert_eq!(
        run.state.draft,
        "the web on rust and papers on rust (revision 3)"
    );
    let run = graph.invoke(Article::update()).await?;
    assert_eq!(run.state.draft, "no topic given");
    Ok(())
}
