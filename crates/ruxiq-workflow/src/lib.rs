//! Workflows: deterministic, resumable graphs of steps, with agents and tools as nodes.
//!
//! A [`Workflow`] is a DAG of [`Node`]s (tasks, agents, tools, maps, loops, human approvals,
//! subworkflows) with conditions, retries, timeouts and compensations. The [`Engine`] runs the
//! ready nodes in parallel and keeps all progress in a plain [`WorkflowState`], so a run can be
//! saved, paused, cancelled, resumed after a restart, rolled back to a node, or have a failed node
//! retried. Definitions are code; state is data.
#![warn(missing_docs)]

mod engine;
mod error;
mod node;
mod state;
mod store;
mod workflow;

pub use engine::{ApprovalDecision, Engine, WorkflowControl, WorkflowEvent};
pub use error::{Result, WorkflowError};
pub use node::{LoopStep, Node, TriggerRule};
pub use state::{Ctx, NodeState, NodeStatus, WorkflowState, WorkflowStatus};
pub use store::{FileStateStore, InMemoryStateStore, StateStore};
pub use workflow::Workflow;
