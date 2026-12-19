//! Graphs inside graphs: one with a state of its own, whose question reaches the caller of the outer graph.
//!
//! `cargo run -p ruxiq-graph --example graph_subgraphs`

use std::sync::Arc;

use ruxiq_graph::{
    BoxError, GraphState, InMemoryCheckpoints, NodeCtx, RunConfig, START, StateGraph, Subgraph,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, GraphState)]
struct Trip {
    city: String,
    #[reducer(append)]
    plan: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, GraphState)]
struct Hotel {
    place: String,
    nights: u32,
}

#[tokio::main]
pub async fn main() -> Result<(), BoxError> {
    let hotel = StateGraph::<Hotel>::new("hotel")
        .node("nights", |s: Hotel, ctx: NodeCtx| async move {
            let nights: u32 = ctx.interrupt(format!("How many nights in {}?", s.place))?;
            Ok(Hotel::update().nights(nights))
        })
        .edge(START, "nights")
        .compile()?;

    let trip = StateGraph::<Trip>::new("trip")
        .node("train", |s: Trip, _| async move {
            Ok(Trip::update().plan(vec![format!("train to {}", s.city)]))
        })
        // `Subgraph::shared(graph)` is shorter when both graphs have the same state
        .add_node(
            "hotel",
            Subgraph::new(
                hotel,
                |s: &Trip, _| Ok(Hotel::update().place(s.city.clone())),
                |_, h: Hotel| Ok(Trip::update().plan(vec![format!("hotel, {} nights", h.nights)])),
            ),
        )
        .edge(START, "train")
        .edge("train", "hotel")
        // the outer graph's store is enough; the subgraph's steps are kept with the node that runs it
        .checkpoints(Arc::new(InMemoryCheckpoints::new()))
        .compile()?;

    let thread = RunConfig::thread("t");
    let run = trip
        .invoke_with(Trip::update().city("Oslo"), thread.clone())
        .await?;
    println!("asked: {}", run.interrupts[0].payload);
    let run = trip.resume(3, thread).await?;
    println!("{:?}", run.state.plan);
    assert_eq!(run.state.plan, ["train to Oslo", "hotel, 3 nights"]);
    Ok(())
}
