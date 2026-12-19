//! Ready-made graphs: an agent that calls tools, and a supervisor that hands work to others. Both are ordinary graphs, so
//! you can add nodes, interrupts and a store.
//!
//! `cargo run -p ruxiq-graph --example graph_agents`

use std::sync::Arc;

use ruxiq_agent::Agent;
use ruxiq_graph::prebuilt::{ChatState, Supervisor, react_agent};
use ruxiq_graph::{BoxError, InMemoryCheckpoints, ModelNode, RunConfig, ToolsNode};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, ToolError, ToolRegistry};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize, JsonSchema)]
struct City {
    city: String,
}

fn scripted(replies: Vec<Reply>) -> Arc<ScriptedLlm> {
    Arc::new(ScriptedLlm::new(replies))
}

#[tokio::main]
pub async fn main() -> Result<(), BoxError> {
    let tools = ToolRegistry::new();
    tools.register(Arc::new(
        FnTool::new("weather", "The weather in a city.", |c: City| async move {
            Ok::<_, ToolError>(format!("sunny in {}", c.city))
        })
        .read_only(),
    ))?;
    let model = scripted(vec![
        Reply::call("weather", json!({"city": "Oslo"})),
        Reply::text("It is sunny in Oslo."),
    ]);
    let helper = react_agent::<ChatState>("helper", ModelNode::new(model), ToolsNode::new(tools))
        .checkpoints(Arc::new(InMemoryCheckpoints::new()))
        .compile()?;
    let run = helper
        .invoke_with(ChatState::say("weather in Oslo?"), RunConfig::thread("t"))
        .await?;
    println!("{:?}", run.state.answer());
    assert_eq!(run.state.answer(), Some("It is sunny in Oslo."));

    let poet = Agent::builder(scripted(vec![Reply::text("Roses are red.")])).build()?;
    let lead = Agent::builder(scripted(vec![
        Reply::call("transfer_to_poet", json!({"context": "a short poem"})),
        Reply::text("Here it is: Roses are red."),
    ]));
    let team = Supervisor::new("team", lead.system_prompt("You lead a team."))
        .worker("poet", "writes poems", Arc::new(poet))
        .graph()?
        .compile()?;
    let run = team.invoke(ChatState::say("a poem, please")).await?;
    println!("{:?}", run.state.answer());
    assert_eq!(run.state.answer(), Some("Here it is: Roses are red."));
    Ok(())
}
