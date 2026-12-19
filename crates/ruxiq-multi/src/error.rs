use ruxiq_agent::AgentError;

/// What can go wrong coordinating several agents.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MultiError {
    /// An agent could not run.
    #[error(transparent)]
    Agent(#[from] AgentError),
    /// A member did not finish; the status says how it ended.
    #[error("agent `{agent}` did not finish: {status}")]
    Unfinished {
        /// The member.
        agent: String,
        /// How its run ended.
        status: String,
    },
    /// The pattern is set up wrongly (no members, duplicate names, …).
    #[error("invalid setup: {0}")]
    Setup(String),
    /// Every member failed.
    #[error("no member produced an answer")]
    NoAnswers,
}

/// A result with a [`MultiError`].
pub type Result<T> = std::result::Result<T, MultiError>;
