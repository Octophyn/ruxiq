/// What can go wrong talking A2A.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum A2aError {
    /// The request could not be sent or the answer read.
    #[error("transport error: {0}")]
    Transport(String),
    /// The other side broke the protocol.
    #[error("protocol error: {0}")]
    Protocol(String),
    /// The remote agent answered with a JSON-RPC error.
    #[error("remote error {code}: {message}")]
    Rpc {
        /// The JSON-RPC error code.
        code: i64,
        /// The error message.
        message: String,
    },
    /// The agent card could not be read or cannot be trusted.
    #[error("agent card problem: {0}")]
    Card(String),
    /// The remote task did not finish in time.
    #[error("the remote task did not finish in time")]
    Timeout,
    /// The server's task store failed.
    #[error("task store error: {0}")]
    Store(String),
}
