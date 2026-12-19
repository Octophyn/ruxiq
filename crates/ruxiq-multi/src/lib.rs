//! Several agents working together.
//!
//! * [`AgentTool`] — an agent as a tool another agent can call (delegation, depth-limited).
//! * [`supervise`] — a supervisor that delegates to [`Worker`]s.
//! * [`pipeline`], [`mixture_of_agents`], [`council`], [`debate`] — fixed collaboration patterns.
//! * [`Swarm`] — agents that hand a conversation to each other.
//! * [`EventBus`], [`Blackboard`] and [`collaboration_tools`] — messaging and shared state.
//! * [`AdaptiveAgent`] — route each request to direct answering, retrieval, tools, planning or a team.
//! * [`AgentRegistry`] — find agents by name or capability.
#![warn(missing_docs)]

mod adaptive;
mod agent_tool;
mod bus;
mod error;
mod handoff;
mod patterns;
mod registry;

pub use adaptive::{
    AdaptiveAgent, AdaptiveReport, Classification, Classifier, HybridClassifier, LlmClassifier,
    Mode, RouteKind, RuleClassifier,
};
pub use agent_tool::{AgentTool, DEFAULT_MAX_DEPTH};
pub use bus::{Blackboard, Conflict, Entry, EventBus, Message, collaboration_tools};
pub use error::{MultiError, Result};
pub use handoff::{Member, Swarm, SwarmReport};
pub use patterns::{
    DebateReport, PanelReport, PipelineReport, Worker, council, debate, mixture_of_agents,
    pipeline, supervise,
};
pub use registry::{AgentCard, AgentRegistry};
