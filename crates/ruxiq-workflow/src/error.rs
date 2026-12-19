/// What can go wrong defining or running a workflow.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum WorkflowError {
    /// The workflow definition is wrong (duplicate node, unknown dependency, cycle).
    #[error("invalid workflow: {0}")]
    Invalid(String),
    /// The state cannot be used the way it was asked.
    #[error("invalid state: {0}")]
    State(String),
    /// The state store failed.
    #[error("store error: {0}")]
    Store(String),
}

/// A result with a [`WorkflowError`].
pub type Result<T> = std::result::Result<T, WorkflowError>;
