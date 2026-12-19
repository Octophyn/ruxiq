//! Two kinds of memory: a thread remembers its conversation, and long-term memory carries facts about a user from one
//! thread to another.
//!
//! `cargo run -p ruxiq-graph --features memory --example graph_memory`

use std::sync::Arc;

use ruxiq_graph::{
    BoxError, GraphState, InMemoryCheckpoints, NodeCtx, RunConfig, START, StateGraph,
};
use ruxiq_memory::{InMemoryStore, MemoryManager, NewMemory, RecallQuery, Scope};
use ruxiq_tools::Principal;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, GraphState)]
struct Chat {
    said: String,
    /// Grows over the runs of a thread.
    #[reducer(append)]
    log: Vec<String>,
    recalled: Vec<String>,
}

#[tokio::main]
pub async fn main() -> Result<(), BoxError> {
    let graph = StateGraph::<Chat>::new("chat")
        .node("recall", |s: Chat, ctx: NodeCtx| async move {
            let memory = ctx.memory().ok_or("no memory")?;
            // only what this caller may see
            let found = memory
                .recall(&ctx.memory_caller(), RecallQuery::new(&s.said).limit(3))
                .await?;
            Ok(Chat::update()
                .recalled(found.into_iter().map(|r| r.memory.text).collect::<Vec<_>>()))
        })
        .node("learn", |s: Chat, ctx: NodeCtx| async move {
            let memory = ctx.memory().ok_or("no memory")?;
            let user = ctx.principal().and_then(|p| p.subject.clone());
            let scope = Scope::User(user.ok_or("a user is needed")?);
            memory
                .remember(&ctx.memory_caller(), NewMemory::new(scope, &s.said))
                .await?;
            Ok(Chat::update().log(vec![s.said]))
        })
        .edge(START, "recall")
        .edge("recall", "learn")
        .memory(Arc::new(MemoryManager::new(Arc::new(
            InMemoryStore::default(),
        ))))
        .checkpoints(Arc::new(InMemoryCheckpoints::new()))
        .compile()?;

    let ann = |thread: &str| {
        RunConfig::thread(thread).principal(Principal::anonymous().tenant("acme").subject("ann"))
    };
    let say = |text: &str| Chat::update().said(text);
    graph
        .invoke_with(say("i like green tea"), ann("monday"))
        .await?;
    let run = graph
        .invoke_with(say("and tea with milk"), ann("monday"))
        .await?;
    assert_eq!(run.state.log.len(), 2, "the thread goes on");

    let run = graph
        .invoke_with(say("which tea do i like?"), ann("friday"))
        .await?;
    println!("recalled: {:?}", run.state.recalled);
    assert_eq!(run.state.log.len(), 1, "a new thread starts empty");
    assert!(run.state.recalled.iter().any(|m| m.contains("green tea")));
    Ok(())
}
