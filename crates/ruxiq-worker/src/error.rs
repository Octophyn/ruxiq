/// What can go wrong with the job queue.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum QueueError {
    /// The job store failed.
    #[error("queue storage error: {0}")]
    Store(String),
    /// No job has this id.
    #[error("there is no job `{0}`")]
    NotFound(String),
    /// A cron expression or interval is invalid.
    #[error("invalid schedule: {0}")]
    Schedule(String),
    /// The pool or scheduler is set up wrongly.
    #[error("invalid setup: {0}")]
    Setup(String),
    /// A wait ran out before the job finished.
    #[error("timed out waiting for the job")]
    Timeout,
}

/// A result with a [`QueueError`].
pub type Result<T> = std::result::Result<T, QueueError>;
