//! The Ruxiq agent runtime: a tool-calling loop over an explicit, serializable run state.
#![warn(missing_docs)]

mod agent;
/// Which tool calls need a person's approval.
pub mod approval;
mod compact;
/// Behaviour and limits of a run.
pub mod config;
/// Keeping the conversation within the context window.
pub mod context;
/// Errors.
pub mod error;
/// Events of a run.
pub mod event;
pub mod guard;
pub mod hook;
mod instruction;
mod modes;
mod patterns;
pub mod provider;
pub mod recovery;
/// The serializable state of a run.
pub mod state;
mod store;

pub use agent::{Agent, AgentBuilder, RunControl, RunOptions, RunReport, RunStream, StepOutcome};
pub use approval::{
    ApprovalPolicy, ApprovalRequest, Approver, AutoApprove, AutoDeny, Decision, Verdict,
};
pub use config::AgentConfig;
pub use context::{ApproxCounter, ContextManager, TokenCounter};
pub use error::{AgentError, Result};
pub use event::{AgentEvent, Observer};
pub use guard::{Guard, GuardContext, GuardVerdict};
pub use hook::{FnHook, Hook, HookAction, HookContext, ModelRequest, ModelResponse};
pub use instruction::{InstructionVars, Placeholder, placeholders, render_instructions};
pub use modes::{JobHandle, RunHandle, Schedule};
pub use patterns::{PlanReport, TypedReport};
pub use provider::ContextProvider;
#[cfg(feature = "memory")]
pub use provider::MemoryContext;
pub use recovery::{
    AuthRefresher, Escalation, EscalationInfo, Escalator, FailureClass, RecoveryPolicy, classify,
};
pub use ruxiq_tools::Principal;
pub use state::{
    CallOutcome, Limit, PendingTool, RunOwner, RunState, RunStatus, Summary, TimelineEntry,
};
pub use store::{FileRunStore, InMemoryRunStore, RunStore};
