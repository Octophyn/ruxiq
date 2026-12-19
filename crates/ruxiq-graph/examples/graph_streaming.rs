//! Streaming: watch a run as it happens: what nodes change, text as the model writes it, and events of your own.
//!
//! `cargo run -p ruxiq-graph --example graph_streaming`

use std::sync::Arc;

use futures_util::StreamExt;
use ruxiq_graph::prebuilt::ChatState;
use ruxiq_graph::{
    BoxError, EventData, GraphState, ModelNode, NodeCtx, RunConfig, START, StateGraph, StreamMode,
};
use ruxiq_testkit::{Reply, ScriptedLlm};
use serde_json::json;

#[tokio::main]
pub async fn main() -> Result<(), BoxError> {
    // any model works here, for example `Ollama` or `OpenAi` from ruxiq-models
    let model = Arc::new(ScriptedLlm::new(vec![Reply::text("Hello there, Ada.")]));
    let graph = StateGraph::<ChatState>::new("greeter")
        .node("look up", |_, ctx: NodeCtx| async move {
            ctx.emit(json!({"progress": "50 %"}));
            Ok(ChatState::update())
        })
        .add_node("greet", ModelNode::new(model))
        .edge(START, "look up")
        .edge("look up", "greet")
        .compile()?;

    let modes = [
        StreamMode::Updates,
        StreamMode::Messages,
        StreamMode::Custom,
    ];
    let mut events = graph.stream(ChatState::say("hi"), RunConfig::new().modes(modes));
    let mut text = String::new();
    while let Some(event) = events.next().await {
        match event.data {
            EventData::Message { delta, .. } => text.push_str(&delta),
            EventData::Custom { node, data } => println!("{node} reports {data}"),
            EventData::Update { node, .. } => println!("{node} is done"),
            _ => {}
        }
    }
    let run = events.finish().await?;
    println!("streamed: {text}");
    assert_eq!(run.state.answer(), Some(text.as_str()));
    Ok(())
}
