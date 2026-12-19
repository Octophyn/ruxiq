use ruxiq_models::error::ModelError;
use ruxiq_tools::ToolError;

/// Problems that stop an agent from starting or continuing a run at all.
///
/// Trouble *during* a run (the model failing, a limit being hit, a tool
/// breaking repeatedly) is not an `Err`: it ends the run with a status in the
/// [`RunReport`](crate::RunReport) and leaves a resumable state behind.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AgentError {
    /// The agent is set up wrongly.
    #[error("invalid configuration: {0}")]
    Config(String),

    /// The run state cannot be used the way it was (resuming a finished run, answering approvals that were never asked, ...).
    #[error("invalid run state: {0}")]
    State(String),

    /// Saving or loading a run failed.
    #[error("run store error: {0}")]
    Store(String),

    /// A tool could not be registered or used.
    #[error(transparent)]
    Tool(#[from] ToolError),

    /// The model failed outside a run.
    #[error(transparent)]
    Model(#[from] ModelError),
}

/// A result with an [`AgentError`].
pub type Result<T> = std::result::Result<T, AgentError>;
