//! Map-reduce: one run of a node per item, all at once, and one node that combines the results.
//!
//! `cargo run -p ruxiq-graph --example graph_map_reduce`

use std::collections::BTreeMap;

use ruxiq_graph::{BoxError, GraphState, Next, NodeCtx, START, StateGraph};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, GraphState)]
struct Words {
    documents: Vec<String>,
    /// Every document adds its entry.
    #[reducer(merge)]
    counts: BTreeMap<String, usize>,
    longest: String,
}

#[tokio::main]
pub async fn main() -> Result<(), BoxError> {
    let graph = StateGraph::<Words>::new("words")
        .node("count", |_, ctx: NodeCtx| async move {
            let document: String = ctx.item()?;
            let n = document.split_whitespace().count();
            Ok(Words::update().counts(BTreeMap::from([(document, n)])))
        })
        .node("pick", |s: Words, _| async move {
            let longest = s.counts.into_iter().max_by_key(|(_, n)| *n);
            Ok(Words::update().longest(longest.map(|(d, _)| d).unwrap_or_default()))
        })
        .route_to(START, ["count"], |s: &Words| {
            Next::send_each("count", s.documents.clone())
        })
        .edge("count", "pick")
        .max_concurrency(8)
        .compile()?;

    let documents = ["one", "one two three", "one two"].map(String::from);
    let run = graph
        .invoke(Words::update().documents(documents.to_vec()))
        .await?;
    println!("{:?}\nlongest: {}", run.state.counts, run.state.longest);
    assert_eq!(run.state.longest, "one two three");
    Ok(())
}
