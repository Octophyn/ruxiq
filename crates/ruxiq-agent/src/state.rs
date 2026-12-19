use std::collections::HashMap;

use ruxiq_models::prompt::Message;
use ruxiq_models::response::TokenUsage;
use ruxiq_models::tool::ToolCall;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A limit that ended a run. Raise it and continue the run to go on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Limit {
    /// Model round trips per turn.
    Steps,
    /// Tool calls.
    ToolCalls,
    /// Tokens.
    Tokens,
    /// Cost.
    Cost,
}

/// How a run stands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[non_exhaustive]
pub enum RunStatus {
    /// In progress.
    Running,
    /// Tool calls are waiting for a human decision.
    WaitingApproval,
    /// Stopped on request at a step boundary.
    Paused,
    /// Finished with an answer.
    Completed,
    /// Cancelled.
    Cancelled,
    /// Gave up; the reason says why. The state is intact, so the run can be retried or rolled back.
    Failed {
        /// Why.
        reason: String,
    },
    /// Stopped at a limit.
    LimitReached {
        /// Which limit.
        limit: Limit,
    },
}

impl RunStatus {
    /// The stable snake_case name of the variant (the serialised `status` tag), without its data.
    pub fn as_str(&self) -> &'static str {
        match self {
            RunStatus::Running => "running",
            RunStatus::WaitingApproval => "waiting_approval",
            RunStatus::Paused => "paused",
            RunStatus::Completed => "completed",
            RunStatus::Cancelled => "cancelled",
            RunStatus::Failed { .. } => "failed",
            RunStatus::LimitReached { .. } => "limit_reached",
        }
    }

    /// Nothing more will happen without outside action.
    pub fn is_finished(&self) -> bool {
        matches!(
            self,
            RunStatus::Completed
                | RunStatus::Cancelled
                | RunStatus::Failed { .. }
                | RunStatus::LimitReached { .. }
        )
    }
}

/// What became of one tool call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
#[non_exhaustive]
pub enum CallOutcome {
    /// Not finished yet.
    Pending,
    /// It worked.
    Ok {
        /// The result shown to the model.
        output: String,
    },
    /// It failed.
    Error {
        /// The error shown to the model.
        message: String,
    },
    /// Refused by approval policy or by a person.
    Denied {
        /// Why.
        reason: String,
    },
    /// Not run: over a limit, or a repeat of an identical call.
    Skipped {
        /// Why.
        reason: String,
    },
}

impl CallOutcome {
    /// Whether it failed or was refused or skipped.
    pub fn is_failure(&self) -> bool {
        !matches!(self, CallOutcome::Ok { .. } | CallOutcome::Pending)
    }
}

/// One tool call and how it went.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallRecord {
    /// The call's id.
    pub id: String,
    /// The tool.
    pub name: String,
    /// The arguments.
    pub arguments: Value,
    /// How it ended.
    pub outcome: CallOutcome,
    /// How long it took.
    pub duration_ms: u64,
    /// Attempts made.
    pub attempts: u32,
}

/// One model round trip and the tool calls it led to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepRecord {
    /// Position in the run, from 0.
    pub index: usize,
    /// Length of the conversation before this step; rolling back truncates to it.
    pub messages_before: usize,
    /// The model's text.
    pub text: String,
    /// The tool calls it led to.
    pub calls: Vec<CallRecord>,
    /// Tokens used.
    pub usage: TokenUsage,
}

/// What still has to happen to one call of the step in progress.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "disposition", rename_all = "snake_case")]
pub enum Disposition {
    /// Allowed to run as asked.
    Ready,
    /// Waiting for a human.
    NeedsApproval {
        /// Why.
        reason: String,
    },
    /// Approved with different arguments than the model proposed.
    ApprovedWith {
        /// The arguments to use.
        arguments: Value,
    },
    /// Refused.
    Denied {
        /// Why.
        reason: String,
    },
    /// Not run.
    Skipped {
        /// Why.
        reason: String,
    },
}

/// A call of the step in progress and what still has to happen to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedCall {
    /// The call.
    pub call: ToolCall,
    /// What still has to happen.
    pub disposition: Disposition,
}

/// What one step did, in brief.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineEntry {
    /// The step.
    pub step: usize,
    /// What the model said alongside any tool calls (or its answer).
    pub text: String,
    /// Each tool call as (tool name, `ok` / `error` / `denied` / `skipped` / `pending`).
    pub calls: Vec<(String, String)>,
    /// Tokens used.
    pub tokens: u64,
}

/// A model-written digest standing in for the first `covers` messages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    /// How many messages it replaces.
    pub covers: usize,
    /// The digest.
    pub text: String,
}

/// The step that has the model's reply but not yet its tool results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InFlight {
    /// The step.
    pub step: usize,
    /// Its calls.
    pub calls: Vec<PlannedCall>,
}

/// Everything about a run, as plain data: serialise it to pause a run for days,
/// then hand it back to the agent to carry on. It is also what makes
/// [`rollback_to`](Self::rollback_to) and [`fork_at`](Self::fork_at) possible.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunState {
    /// The run's id.
    pub run_id: String,
    /// The conversation.
    pub messages: Vec<Message>,
    /// How it stands.
    pub status: RunStatus,
    /// Every finished step.
    pub steps: Vec<StepRecord>,
    /// The step waiting for tool results, if any.
    pub in_flight: Option<InFlight>,
    /// Tokens used.
    pub usage: TokenUsage,
    /// Tool costs so far.
    pub cost: f64,
    /// Tool calls so far.
    pub tool_calls: usize,
    /// Names of the tools offered to the model.
    pub active_tools: Vec<String>,
    /// The final answer, once completed.
    pub output: Option<String>,
    /// First step of the current user turn, for the per-turn step limit.
    pub turn_start: usize,
    /// Steps in a row in which every tool call failed.
    pub consecutive_failed_steps: usize,
    /// Empty replies in a row.
    pub empty_replies: usize,
    /// How often each exact call (tool plus arguments) has been made.
    pub call_counts: HashMap<String, usize>,
    /// Sequence for the next synthesized call id.
    pub next_call_seq: usize,
    /// Digest of old messages; the messages themselves are kept so the run can still be rolled back.
    #[serde(default)]
    pub summary: Option<Summary>,
    /// Context supplied for the current turn by a [`ContextProvider`](crate::ContextProvider).
    #[serde(default)]
    pub recalled: Option<String>,
    /// Who started the run. Servers use it to keep one caller from reading, approving or cancelling another's runs.
    #[serde(default)]
    pub owner: Option<RunOwner>,
    /// Long-running tool calls whose final result has not arrived; deliver it with
    /// [`Agent::complete_tool`](crate::Agent::complete_tool).
    #[serde(default)]
    pub pending_tools: Vec<PendingTool>,
}

/// A long-running tool call that has started and not yet finished.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingTool {
    /// The call's id.
    pub call_id: String,
    /// The tool.
    pub tool: String,
    /// The arguments.
    pub arguments: Value,
    /// What the tool returned at once (a ticket, a job id).
    pub interim: String,
    /// When it started, in milliseconds since the Unix epoch.
    pub started_ms: u64,
}

/// The identity that started a run (tenant and subject of its principal).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunOwner {
    /// The tenant.
    pub tenant: Option<String>,
    /// The subject.
    pub subject: Option<String>,
}

impl RunOwner {
    /// `None` for a principal with neither tenant nor subject (an anonymous run has no owner to protect).
    pub fn of(principal: &ruxiq_tools::Principal) -> Option<Self> {
        if principal.tenant.is_none() && principal.subject.is_none() {
            return None;
        }
        Some(Self {
            tenant: principal.tenant.clone(),
            subject: principal.subject.clone(),
        })
    }

    /// Whether `caller` may see and control a run owned by `self`: the same tenant and subject, or an
    /// operator holding the `runs:manage` permission **in the same tenant** (or any tenant for the `*` superuser).
    pub fn permits(&self, caller: &ruxiq_tools::Principal) -> bool {
        let same_tenant = self.tenant == caller.tenant;
        if same_tenant && self.subject == caller.subject {
            return true;
        }
        let manager = caller.missing(&["runs:manage".to_string()]).is_none();
        manager && (same_tenant || caller.permissions.contains("*"))
    }
}

pub(crate) fn call_signature(name: &str, args: &Value) -> String {
    format!("{name}\u{1f}{args}")
}

impl RunState {
    /// A fresh run with no messages.
    pub fn new(run_id: impl Into<String>) -> Self {
        Self {
            run_id: run_id.into(),
            messages: vec![],
            status: RunStatus::Running,
            steps: vec![],
            in_flight: None,
            usage: TokenUsage::default(),
            cost: 0.0,
            tool_calls: 0,
            active_tools: vec![],
            output: None,
            turn_start: 0,
            consecutive_failed_steps: 0,
            empty_replies: 0,
            call_counts: HashMap::new(),
            next_call_seq: 0,
            summary: None,
            recalled: None,
            owner: None,
            pending_tools: vec![],
        }
    }

    /// Whether `caller` may access this run. Runs without an owner are open (they were started anonymously).
    pub fn accessible_by(&self, caller: &ruxiq_tools::Principal) -> bool {
        self.owner.as_ref().is_none_or(|o| o.permits(caller))
    }

    /// Calls that wait for a human decision.
    pub fn awaiting_approval(&self) -> Vec<&PlannedCall> {
        self.in_flight
            .iter()
            .flat_map(|f| f.calls.iter())
            .filter(|c| matches!(c.disposition, Disposition::NeedsApproval { .. }))
            .collect()
    }

    /// Recomputes the counters that are derived from the recorded steps.
    pub(crate) fn recompute(&mut self) {
        self.usage = TokenUsage::default();
        self.tool_calls = 0;
        self.call_counts.clear();
        for step in &self.steps {
            self.usage = TokenUsage::new(
                self.usage.prompt_tokens + step.usage.prompt_tokens,
                self.usage.completion_tokens + step.usage.completion_tokens,
            );
            for call in &step.calls {
                if !matches!(
                    call.outcome,
                    CallOutcome::Skipped { .. } | CallOutcome::Pending
                ) {
                    self.tool_calls += 1;
                    *self
                        .call_counts
                        .entry(call_signature(&call.name, &call.arguments))
                        .or_insert(0) += 1;
                }
            }
        }
    }

    /// Rewinds the run to just before step `step`, discarding it and everything
    /// after. The run is left `Paused`; continue it (perhaps with different
    /// instructions or tools) to take a different path from there.
    pub fn rollback_to(&mut self, step: usize) -> Result<(), crate::AgentError> {
        let Some(target) = self.steps.get(step) else {
            return Err(crate::AgentError::State(format!(
                "the run has {} steps; there is no step {step} to roll back to",
                self.steps.len()
            )));
        };
        let keep = target.messages_before;
        if self.summary.as_ref().is_some_and(|s| s.covers > keep) {
            self.summary = None;
        }
        self.messages.truncate(keep);
        self.steps.truncate(step);
        self.in_flight = None;
        self.output = None;
        self.consecutive_failed_steps = 0;
        self.empty_replies = 0;
        self.turn_start = self.turn_start.min(step);
        self.status = RunStatus::Paused;
        self.recompute();
        Ok(())
    }

    /// The run as it was just before step `step` (same id), leaving this one untouched.
    /// Use it to inspect the past; to branch from it, use [`fork_at`](Self::fork_at).
    pub fn state_at(&self, step: usize) -> Result<RunState, crate::AgentError> {
        let mut past = self.clone();
        past.rollback_to(step)?;
        Ok(past)
    }

    /// One line per step of what happened, for debugging and audits.
    pub fn timeline(&self) -> Vec<TimelineEntry> {
        self.steps
            .iter()
            .map(|s| TimelineEntry {
                step: s.index,
                text: s.text.clone(),
                calls: s
                    .calls
                    .iter()
                    .map(|c| {
                        let result = match &c.outcome {
                            CallOutcome::Pending => "pending",
                            CallOutcome::Ok { .. } => "ok",
                            CallOutcome::Error { .. } => "error",
                            CallOutcome::Denied { .. } => "denied",
                            CallOutcome::Skipped { .. } => "skipped",
                        };
                        (c.name.clone(), result.to_string())
                    })
                    .collect(),
                tokens: s.usage.total_tokens,
            })
            .collect()
    }

    /// A copy of the run as it was before step `step`, under a new id, leaving this run untouched.
    pub fn fork_at(
        &self,
        step: usize,
        new_run_id: impl Into<String>,
    ) -> Result<RunState, crate::AgentError> {
        let mut fork = self.clone();
        fork.run_id = new_run_id.into();
        fork.rollback_to(step)?;
        Ok(fork)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(index: usize, before: usize, name: &str, ok: bool) -> StepRecord {
        StepRecord {
            index,
            messages_before: before,
            text: String::new(),
            calls: vec![CallRecord {
                id: format!("c{index}"),
                name: name.into(),
                arguments: serde_json::json!({"n": index}),
                outcome: if ok {
                    CallOutcome::Ok { output: "o".into() }
                } else {
                    CallOutcome::Skipped { reason: "r".into() }
                },
                duration_ms: 1,
                attempts: 1,
            }],
            usage: TokenUsage::new(10, 5),
        }
    }

    fn state() -> RunState {
        let mut s = RunState::new("r1");
        s.messages = (0..7).map(|i| Message::user(format!("m{i}"))).collect();
        s.steps = vec![
            step(0, 1, "a", true),
            step(1, 3, "b", true),
            step(2, 5, "c", false),
        ];
        s.recompute();
        s
    }

    #[test]
    fn counters_are_derived_from_the_recorded_steps() {
        let s = state();
        assert_eq!(s.usage, TokenUsage::new(30, 15));
        assert_eq!(s.tool_calls, 2, "skipped calls do not count");
        assert_eq!(s.call_counts.len(), 2);
    }

    #[test]
    fn rollback_rewinds_messages_steps_and_counters() {
        let mut s = state();
        s.output = Some("done".into());
        s.status = RunStatus::Completed;
        s.rollback_to(1).unwrap();
        assert_eq!(
            (s.messages.len(), s.steps.len(), s.tool_calls, s.usage),
            (3, 1, 1, TokenUsage::new(10, 5))
        );
        assert_eq!(
            (s.status.clone(), s.output.clone()),
            (RunStatus::Paused, None)
        );
        assert!(s.rollback_to(1).is_err(), "step 1 no longer exists");
        s.rollback_to(0).unwrap();
        assert_eq!((s.messages.len(), s.steps.len()), (1, 0));
    }

    #[test]
    fn a_fork_leaves_the_original_alone() {
        let original = state();
        let fork = original.fork_at(2, "r2").unwrap();
        assert_eq!(
            (fork.run_id.as_str(), fork.steps.len(), fork.messages.len()),
            ("r2", 2, 5)
        );
        assert_eq!(original.steps.len(), 3);
        assert_eq!(original.run_id, "r1");
        assert!(original.fork_at(9, "x").is_err());
    }

    #[test]
    fn state_survives_serialisation() {
        let mut s = state();
        s.in_flight = Some(InFlight {
            step: 3,
            calls: vec![PlannedCall {
                call: ToolCall::new("c", "t", serde_json::json!({})),
                disposition: Disposition::NeedsApproval {
                    reason: "risky".into(),
                },
            }],
        });
        s.status = RunStatus::WaitingApproval;
        let json = serde_json::to_string(&s).unwrap();
        let back: RunState = serde_json::from_str(&json).unwrap();
        assert_eq!(back, s);
        assert_eq!(back.awaiting_approval().len(), 1);
        assert!(json.contains("\"status\":\"waiting_approval\""));
        assert!(
            RunStatus::Failed { reason: "x".into() }.is_finished()
                && !RunStatus::Paused.is_finished()
        );
    }
}
