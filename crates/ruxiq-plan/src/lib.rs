//! Planning for agents: break a goal into tasks with dependencies, estimate and budget the work, run
//! it with a team in parallel, and revise the plan when something fails.
//!
//! * [`Plan`] / [`Task`] — validated task graphs; [`Plan::levels`], [`Plan::critical_path`], [`Plan::estimate`]
//!   show what can run in parallel and what it costs; [`Plan::fit`] drops optional tasks to meet a [`Budget`].
//! * [`Planner`] — [`LlmPlanner`] plans with a model (validated and repaired; optionally hierarchical, assigning
//!   tasks to named workers); [`StaticPlanner`] returns a fixed plan.
//! * [`Executor`] — runs a plan with workers: parallel where dependencies allow, dependency results passed on,
//!   token and time budgets enforced, replanning on failure, an optional synthesizer for the final answer.
#![warn(missing_docs)]

mod error;
mod exec;
mod plan;
mod planner;

pub use error::{PlanError, Result};
pub use exec::{ExecutionReport, ExecutionStatus, Executor, TaskRecord, TaskStatus};
pub use plan::{Budget, Estimate, Fit, Plan, Task};
pub use planner::{LlmPlanner, Planner, ReplanInput, StaticPlanner};
