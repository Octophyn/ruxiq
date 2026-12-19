//! Stateful agent graphs: nodes that read and update a shared typed state, joined by edges that may branch, fan out,
//! join and loop.
//!
//! ```
//! use std::sync::Arc;
//!
//! use ruxiq_graph::{
//!     Command, END, GraphState, GraphStatus, InMemoryCheckpoints, NodeCtx, RunConfig, START, StateGraph,
//! };
//! use serde::{Deserialize, Serialize};
//! use serde_json::json;
//!
//! #[derive(Clone, Default, Serialize, Deserialize, GraphState)]
//! struct Review {
//!     topic: String,
//!     draft: String,
//!     #[reducer(append)]
//!     notes: Vec<String>,
//! }
//!
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() -> ruxiq_graph::Result<()> {
//! let graph = StateGraph::<Review>::new("review")
//!     .node("write", |s: Review, _ctx| async move {
//!         Ok(Review::update().draft(format!("About {}", s.topic)))
//!     })
//!     .node("approve", |s: Review, ctx: NodeCtx| async move {
//!         let ok: bool = ctx.interrupt(json!({"publish?": s.draft}))?;
//!         Ok(Command::update(Review::update().notes(vec![format!("approved: {ok}")]))
//!             .goto(if ok { END } else { "write" }))
//!     })
//!     .edge(START, "write")
//!     .edge("write", "approve")
//!     .checkpoints(Arc::new(InMemoryCheckpoints::new()))
//!     .compile()?;
//!
//! let cfg = RunConfig::thread("article-1");
//! let run = graph.invoke_with(Review::update().topic("rust"), cfg.clone()).await?;
//! assert_eq!(run.status, GraphStatus::Interrupted);
//! let run = graph.resume(true, cfg).await?;
//! assert_eq!(run.state.notes, ["approved: true"]);
//! # Ok(()) }
//! ```
//!
//! * **State**: [`GraphState`] (derive it), one reducer per field; [`JsonState`] for fields known at run time.
//! * **Nodes**: async functions, or any [`Node`]: [`AgentNode`], [`ModelNode`], [`ToolsNode`], [`ToolNode`],
//!   [`Subgraph`], your own.
//! * **Edges**: [`edge`](StateGraph::edge), [`route`](StateGraph::route) (conditional), [`join`](StateGraph::join),
//!   [`Next::send`] (map-reduce), [`Command::goto`] (decided by the node).
//! * **Threads**: a [`CheckpointStore`] saves every step, which gives conversations, recovery,
//!   [interrupts](NodeCtx::interrupt), [time travel](RunConfig::checkpoint) and [forks](Graph::fork_thread).
//! * **Streaming**: [`Graph::stream`] with [`StreamMode`]s.
//! * **Prebuilt**: [`prebuilt::react_agent`], [`prebuilt::Supervisor`], [`prebuilt::Swarm`].
//! * **Serving**: [`Threads`] runs graphs for a server, with a [`DoubleText`] policy.
//!
//! For a fixed sequence of durable steps without cycles, `ruxiq-workflow` is simpler.
#![warn(missing_docs)]

mod checkpoint;
mod error;
mod event;
mod graph;
mod node;
mod nodes;
pub mod prebuilt;
mod run;
mod serving;
#[cfg(feature = "sqlite")]
mod sqlite;
mod state;

pub use checkpoint::{
    Checkpoint, CheckpointStore, InMemoryCheckpoints, Interrupt, Source, Task, TaskResult,
    ThreadKey,
};
pub use error::{BoxError, GraphError, NodeResult, Result};
pub use event::{EventData, GraphEvent, StreamMode};
pub use graph::{END, Graph, Next, START, StateGraph, Target};
pub use node::{FnNode, Interrupted, Node, NodeCtx, NodeOptions};
pub use nodes::{AgentNode, ModelNode, Subgraph, ToolNode, ToolsNode, approval_decisions};
pub use run::{GraphInput, GraphRun, GraphStatus, GraphStream, RunConfig, Snapshot};
pub use ruxiq_macros::GraphState;
pub use ruxiq_models::prompt::Message;
pub use serving::{AnyGraph, DoubleText, Threads};
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteCheckpoints;
pub use state::{
    Append, Change, Command, GraphState, HasMessages, IntoCommand, JsonState, JsonUpdate, Merge,
    Reducer,
};

/// What `#[derive(GraphState)]` expands to. Not part of the API.
#[doc(hidden)]
pub mod __private {
    pub use serde;
    pub use serde_json::Value;

    /// Tells "set to null" apart from "not set".
    pub fn present<'de, T, D>(d: D) -> Result<Option<T>, D::Error>
    where
        T: serde::Deserialize<'de>,
        D: serde::Deserializer<'de>,
    {
        T::deserialize(d).map(Some)
    }

    pub fn from_value<T: serde::de::DeserializeOwned>(v: Value) -> Result<T, String> {
        serde_json::from_value(v).map_err(|e| e.to_string())
    }

    pub fn debug_update(
        name: &str,
        update: &impl serde::Serialize,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        match serde_json::to_string(update) {
            Ok(s) => write!(f, "{name}{s}"),
            Err(_) => write!(f, "{name}(..)"),
        }
    }
}
