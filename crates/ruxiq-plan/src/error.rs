/// What can go wrong planning or executing a plan.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PlanError {
    /// The plan is unsound (cycle, unknown dependency, too large ...).
    #[error("invalid plan: {0}")]
    Invalid(String),
    /// The plan cannot fit its budget even with every optional task dropped.
    #[error("over budget: {0}")]
    OverBudget(String),
    /// The planner could not produce a plan.
    #[error("planning failed: {0}")]
    Planner(String),
    /// The executor or planner is set up wrongly (no workers, an unknown assignee, …).
    #[error("setup error: {0}")]
    Setup(String),
}

/// A result with a [`PlanError`].
pub type Result<T> = std::result::Result<T, PlanError>;
