//! Evaluating agents: run cases, check the answer *and* how it was reached, track the trend.
//!
//! * [`Case`] — a task plus [`Check`]s: output text, tool use and order, tool arguments, step,
//!   token and latency budgets, or an [`LlmJudge`] for relevance, faithfulness and custom rubrics.
//! * [`Evaluator`] — runs cases (several at a time, several times each, to measure reliability).
//! * [`EvalSet`] — cases written in a YAML or JSON file (`ruxiq eval run set.yaml` runs one from the command line),
//!   including [`TrajectoryMatch`] checks of the path the agent took.
//! * [`EvalReport`] — pass rates, scores, tokens and latency; saved as JSON and compared with a
//!   baseline to catch regressions in CI.
//!
//! Deterministic checks are the backbone; use judges for what cannot be checked by rule,
//! and calibrate their thresholds against answers you know are good and bad.
#![warn(missing_docs)]

mod check;
mod judge;
mod report;
mod runner;
mod set;

pub use check::*;
pub use judge::LlmJudge;
pub use report::{CaseResult, CheckOutcome, Comparison, EvalReport, Summary, Trial};
pub use runner::{Case, Evaluator};
pub use set::{CaseSpec, EvalSet, Expect, JudgeSpec, PrincipalSpec, SetError, TrajectorySpec};
