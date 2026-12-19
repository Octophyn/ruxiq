//! Model Context Protocol for Ruxiq.
//!
//! * **Use** external tool servers: [`StdioConfig`] launches a server process (or [`StreamTransport`]
//!   wraps any byte stream), [`McpClient`] speaks the protocol, [`McpTool`] makes each remote tool an
//!   ordinary Ruxiq tool, and [`McpHub`] puts several servers behind one registry with prefixed names.
//! * **Offer** Ruxiq tools to others: [`McpServer`] serves a `ToolRegistry`.
//!
//! Servers are untrusted. Their tools default to `Sensitive`, their descriptions are length-limited,
//! and calls pass through the registry's validation, timeouts and the agent's approval policy.
#![warn(missing_docs)]

mod bridge;
mod client;
mod error;
#[cfg(feature = "http")]
mod http;
mod hub;
mod server;
mod stream;
mod transport;

pub use bridge::McpTool;
pub use client::{CallResult, McpClient, PROTOCOL_VERSION, RemoteTool, ServerInfo};
pub use error::{McpError, Result};
#[cfg(feature = "http")]
pub use http::HttpTransport;
pub use hub::McpHub;
pub use server::McpServer;
pub use stream::StreamTransport;
pub use transport::{StdioConfig, Transport};

/// Largest JSON-RPC message accepted from the other side, in bytes (16 MiB).
///
/// A peer that sends more — a runaway tool result, a line without an end — is a
/// protocol violation: a client closes the connection (pending calls fail with
/// [`McpError::Protocol`]), a server drops the message and answers with a parse
/// error. Without a cap one bad message could exhaust memory.
pub const MAX_MESSAGE_BYTES: usize = 16 << 20;
