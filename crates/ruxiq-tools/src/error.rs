use std::time::Duration;

/// Why a tool call did not produce a result.
///
/// Most variants are reported back to the model as the tool's output so it can
/// correct itself (bad arguments, a denied permission, a rate limit); only
/// infrastructure problems are worth escalating to a human.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ToolError {
    /// The arguments do not match the tool's schema (or could not be understood).
    #[error("invalid arguments: {0}")]
    InvalidInput(String),

    /// The tool ran and failed. `retryable` says whether trying again could help.
    #[error("{message}")]
    Failed {
        /// What went wrong.
        message: String,
        /// Whether trying again could help.
        retryable: bool,
    },

    /// The call took longer than its timeout.
    #[error("timed out after {0:?}")]
    Timeout(Duration),

    /// The call was cancelled.
    #[error("cancelled")]
    Cancelled,

    /// The caller lacks a permission the tool requires, or policy forbids the call.
    #[error("not permitted: {0}")]
    Denied(String),

    /// Called too often.
    #[error("rate limited; retry in {retry_after:?}")]
    RateLimited {
        /// When to try again.
        retry_after: Duration,
    },

    /// Too many recent failures; the tool is being given time to recover.
    #[error("temporarily unavailable after repeated failures; retry in {retry_after:?}")]
    CircuitOpen {
        /// When to try again.
        retry_after: Duration,
    },

    /// No tool has this name.
    #[error("unknown tool `{0}`")]
    NotFound(String),

    /// The tool is switched off.
    #[error("tool `{0}` is disabled")]
    Disabled(String),

    /// The tool's spec or schema is invalid.
    #[error("invalid tool definition: {0}")]
    InvalidDefinition(String),
}

impl ToolError {
    /// A failure that may not recur if attempted again.
    pub fn failed(message: impl Into<String>) -> Self {
        ToolError::Failed {
            message: message.into(),
            retryable: false,
        }
    }

    /// A transient failure (network blip, busy backend) worth retrying.
    pub fn transient(message: impl Into<String>) -> Self {
        ToolError::Failed {
            message: message.into(),
            retryable: true,
        }
    }

    /// Whether trying again could help.
    pub fn is_retryable(&self) -> bool {
        match self {
            ToolError::Failed { retryable, .. } => *retryable,
            ToolError::Timeout(_) => true,
            _ => false,
        }
    }

    /// Whether this counts against the tool's health (circuit breaker). Bad
    /// arguments, denials and cancellations say nothing about the tool itself.
    pub fn is_tool_fault(&self) -> bool {
        matches!(self, ToolError::Failed { .. } | ToolError::Timeout(_))
    }
}
