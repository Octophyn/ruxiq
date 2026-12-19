//! The A2A (Agent2Agent) protocol: Ruxiq agents talking to agents built with anything else.
//!
//! * [`A2aServer`] publishes an agent card and serves it over JSON-RPC (`message/send`, `message/stream`,
//!   `tasks/get`, `tasks/cancel`), with conversations (`contextId`), streaming, cancellation and approvals
//!   mapped to the `input-required` state.
//! * [`TaskStore`] keeps tasks and conversations: [`InMemoryTasks`] by default, `SqliteTasks` (feature `sqlite`), or
//!   PostgreSQL (`ruxiq-store-postgres`, feature `a2a`).
//! * [`A2aClient`] reads a remote agent's card and talks to it; [`A2aTool`] makes a remote agent a tool.
#![warn(missing_docs)]

mod client;
mod error;
mod server;
mod store;
mod types;

pub use client::{A2aClient, A2aTool, SendOptions, Sent};
pub use error::A2aError;
pub use server::A2aServer;
#[cfg(feature = "sqlite")]
pub use store::SqliteTasks;
pub use store::{InMemoryTasks, TaskRecord, TaskStore};
pub use types::*;
