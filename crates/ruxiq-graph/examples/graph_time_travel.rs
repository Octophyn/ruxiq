//! Time travel: look at every step of a thread, run again from one of them, change the past, or copy the thread.
//!
//! `cargo run -p ruxiq-graph --example graph_time_travel`

use std::sync::Arc;

use ruxiq_graph::{BoxError, GraphState, InMemoryCheckpoints, RunConfig, START, StateGraph};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, GraphState)]
struct Joke {
    topic: String,
    joke: String,
}

#[tokio::main]
pub async fn main() -> Result<(), BoxError> {
    let graph = StateGraph::<Joke>::new("joke")
        .node("topic", |_, _| async { Ok(Joke::update().topic("cats")) })
        .node("tell", |s: Joke, _| async move {
            Ok(Joke::update().joke(format!("a joke about {}", s.topic)))
        })
        .edge(START, "topic")
        .edge("topic", "tell")
        .checkpoints(Arc::new(InMemoryCheckpoints::new()))
        .compile()?;

    let thread = RunConfig::thread("t");
    graph.invoke_with(Joke::update(), thread.clone()).await?;

    let history = graph.history(&thread, None, 10).await?; // newest first
    for s in &history {
        println!("step {}: next {:?}, {:?}", s.step, s.next, s.state);
    }
    let before = history
        .iter()
        .find(|s| s.next == ["tell"])
        .ok_or("no such step")?;
    let past = thread.clone().checkpoint(&before.checkpoint_id);

    // run again from there; nothing before it is repeated
    let again = graph.continue_run(past.clone()).await?;
    assert_eq!(again.state.joke, "a joke about cats");

    // change what happened, then carry on from the change
    graph
        .update_state(&past, Joke::update().topic("crabs"), Some("topic"))
        .await?;
    let other = graph.continue_run(thread.clone()).await?;
    println!("{}", other.state.joke);
    assert_eq!(other.state.joke, "a joke about crabs");

    // or leave the thread alone and try it on a copy
    graph.fork_thread(&past, "copy").await?;
    let copy = graph.continue_run(RunConfig::thread("copy")).await?;
    assert_eq!(copy.state.joke, "a joke about cats");
    Ok(())
}
