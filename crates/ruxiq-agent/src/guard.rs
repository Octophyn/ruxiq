//! Guardrails: checks on what goes into and comes out of a run.

use async_trait::async_trait;
use ruxiq_tools::Principal;
use serde_json::Value;

/// What a guard decided about a piece of text.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GuardVerdict {
    /// The text is fine.
    Allow,
    /// Continue with this text instead (redacted, neutralised).
    Rewrite(String),
    /// Stop: the reason is recorded and, for tool calls and outputs, shown to the model.
    Block(String),
}

/// Who and what a check is about.
#[derive(Debug, Clone, Copy)]
pub struct GuardContext<'a> {
    /// The agent.
    pub agent: &'a str,
    /// The run.
    pub run_id: &'a str,
    /// Who the run is for.
    pub principal: &'a Principal,
}

/// A checkpoint at each point where untrusted data crosses into or out of the model.
/// Every method defaults to allowing, so a guard overrides only what it cares about.
/// Several guards run in the order registered: rewrites chain, the first block wins.
///
/// Implementors must keep checks quick (they run inline on every turn and tool call), be safe to call concurrently
/// from many runs, and treat the text as untrusted data. A guard cannot fail: when it cannot decide (a classifier
/// is unreachable), it returns the verdict its policy calls for: `Block` to fail closed, `Allow` to fail open.
///
/// Check an implementation with `ruxiq_testkit::conformance::guard`.
#[async_trait]
pub trait Guard: Send + Sync {
    /// The user's message, before the model sees it.
    async fn check_input(&self, _text: &str, _ctx: &GuardContext<'_>) -> GuardVerdict {
        GuardVerdict::Allow
    }

    /// The arguments of a tool call, before the tool runs (after any approval).
    /// A block turns the call into a denial the model is told about. `Rewrite` is not supported for arguments.
    async fn check_tool_call(
        &self,
        _tool: &str,
        _arguments: &Value,
        _ctx: &GuardContext<'_>,
    ) -> GuardVerdict {
        GuardVerdict::Allow
    }

    /// What a tool returned, before the model sees it. Tool output is untrusted: it may carry
    /// instructions planted by whoever controls the data source.
    async fn check_tool_output(
        &self,
        _tool: &str,
        _text: &str,
        _ctx: &GuardContext<'_>,
    ) -> GuardVerdict {
        GuardVerdict::Allow
    }

    /// The model's final answer, before it is returned.
    async fn check_output(&self, _text: &str, _ctx: &GuardContext<'_>) -> GuardVerdict {
        GuardVerdict::Allow
    }
}
