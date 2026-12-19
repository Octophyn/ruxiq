use ruxiq_models::response::TokenUsage;
use serde::Serialize;
use serde_json::Value;

use crate::approval::{ApprovalRequest, Decision};
use crate::state::{CallOutcome, RunStatus};

/// What happens during a run, in order. Subscribe to show progress, stream
/// text to a UI, audit tool use, or drive a debugger.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
#[non_exhaustive]
pub enum AgentEvent {
    /// A run began.
    RunStarted {
        /// The run.
        run_id: String,
        /// W3C `traceparent` the run was started under (from `RunOptions` metadata), to join distributed traces.
        traceparent: Option<String>,
    },
    /// A model round trip began.
    StepStarted {
        /// The step, from 0.
        step: usize,
    },
    /// A piece of the model's reply, when streaming is on.
    TextDelta {
        /// The step.
        step: usize,
        /// The next piece of text.
        delta: String,
    },
    /// A piece of the model's reasoning, when streaming is on and the model shares it. Show it to people if
    /// you like; it is not part of the answer.
    ReasoningDelta {
        /// The step.
        step: usize,
        /// The next piece of reasoning.
        delta: String,
    },
    /// The model answered.
    ModelReplied {
        /// The step.
        step: usize,
        /// Its text.
        text: String,
        /// The tools it wants called.
        tool_calls: Vec<String>,
        /// Tokens used.
        usage: TokenUsage,
    },
    /// A tool call began.
    ToolCallStarted {
        /// The step.
        step: usize,
        /// The call's id.
        call_id: String,
        /// The tool.
        tool: String,
        /// The arguments.
        arguments: Value,
    },
    /// A tool call ended.
    ToolCallFinished {
        /// The step.
        step: usize,
        /// The call's id.
        call_id: String,
        /// The tool.
        tool: String,
        /// How it ended.
        outcome: CallOutcome,
        /// How long it took.
        duration_ms: u64,
        /// What the tool declared this call cost.
        cost: f64,
    },
    /// A failed tool call was handled by the recovery policy.
    Recovery {
        /// The step.
        step: usize,
        /// The call's id.
        call_id: String,
        /// The tool.
        tool: String,
        /// What kind of failure it was.
        class: crate::recovery::FailureClass,
        /// What was done about it.
        action: String,
    },
    /// The run stopped for approvals.
    ApprovalRequired {
        /// The calls waiting.
        requests: Vec<ApprovalRequest>,
    },
    /// An approval was decided.
    ApprovalDecided {
        /// The call.
        call_id: String,
        /// The decision.
        decision: Decision,
    },
    /// The run stopped.
    RunFinished {
        /// The run.
        run_id: String,
        /// How it stands.
        status: RunStatus,
        /// The answer, if it completed.
        output: Option<String>,
    },
}

/// Watches events as they happen. Called inline from the run, so keep it quick.
pub trait Observer: Send + Sync {
    /// `agent` is the name of the agent whose run produced the event.
    fn on_event(&self, agent: &str, event: &AgentEvent);

    /// Like [`on_event`](Self::on_event) but also says which run the event belongs to. Override this one when
    /// several runs of the same agent can be in progress at once; by default it calls `on_event`.
    fn on_run_event(&self, agent: &str, _run_id: &str, event: &AgentEvent) {
        self.on_event(agent, event);
    }
}
