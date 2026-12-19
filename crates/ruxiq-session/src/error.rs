/// What can go wrong with sessions, artifacts and the runner.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SessionError {
    /// The session does not exist.
    #[error("no session `{0}`")]
    NotFound(String),

    /// A session with this id already exists.
    #[error("session `{0}` already exists")]
    Exists(String),

    /// Someone else changed the session since it was read.
    #[error("session `{id}` changed concurrently: expected version {expected}, found {actual}")]
    Conflict {
        /// The session's id.
        id: String,
        /// The version the change was based on.
        expected: u64,
        /// The version in the store.
        actual: u64,
    },

    /// A name, key or value the store will not accept.
    #[error("invalid: {0}")]
    Invalid(String),

    /// An artifact over a size or type limit.
    #[error("rejected: {0}")]
    Rejected(String),

    /// The caller may not do this.
    #[error("not permitted: {0}")]
    Denied(String),

    /// The backing database, file system or object store failed.
    #[error("store error: {0}")]
    Store(String),

    /// The agent failed during a turn.
    #[error(transparent)]
    Agent(#[from] ruxiq_agent::AgentError),
}

/// A result with a [`SessionError`].
pub type Result<T> = std::result::Result<T, SessionError>;

pub(crate) fn store(e: impl std::fmt::Display) -> SessionError {
    SessionError::Store(e.to_string())
}
