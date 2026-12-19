use ruxiq_models::error::ModelError;

/// What can go wrong with memories.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MemoryError {
    /// The caller may not see or change this memory, or the scope it belongs to.
    #[error("access denied: {0}")]
    Denied(String),
    /// No memory has this id.
    #[error("memory `{0}` not found")]
    NotFound(String),
    /// The memory or request is not acceptable (empty or too long text, scores out of range, …).
    #[error("invalid memory: {0}")]
    Invalid(String),
    /// The embedding or language model failed.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// The store failed.
    #[error("store error: {0}")]
    Store(String),
}

/// A result with a [`MemoryError`].
pub type Result<T> = std::result::Result<T, MemoryError>;
