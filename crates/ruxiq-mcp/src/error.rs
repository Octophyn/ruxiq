/// What can go wrong talking to an MCP server.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum McpError {
    /// The connection failed or broke.
    #[error("transport error: {0}")]
    Transport(String),
    /// The other side broke the protocol.
    #[error("protocol error: {0}")]
    Protocol(String),
    /// The server answered with a JSON-RPC error.
    #[error("server error {code}: {message}")]
    Rpc {
        /// The JSON-RPC error code.
        code: i64,
        /// The server's message.
        message: String,
    },
    /// The server did not answer in time.
    #[error("the server did not answer in time")]
    Timeout,
    /// The connection is closed.
    #[error("the connection is closed")]
    Closed,
}

/// A result with an [`McpError`].
pub type Result<T> = std::result::Result<T, McpError>;
