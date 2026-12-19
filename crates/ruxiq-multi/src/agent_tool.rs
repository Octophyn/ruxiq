use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_agent::{Agent, RunControl, RunOptions, RunStatus};
use ruxiq_tools::{Risk, Tool, ToolContext, ToolError, ToolOutput, ToolSpec};
use serde_json::{Value, json};

/// How deep agents may call agents. Stops runaway delegation (A asks B asks A ...).
pub const DEFAULT_MAX_DEPTH: u64 = 3;

/// Lets one agent call another as a tool: the input is a task, the output is the other agent's answer.
///
/// The worker runs as the caller's principal, stops when the caller is cancelled, and is refused
/// beyond `max_depth` levels of delegation. Its model tokens and tool costs are recorded in the call's
/// [`Spend`](ruxiq_tools::Spend), so the calling agent's usage, `max_total_tokens` and `max_cost` cover
/// them; its run carries `parent_run_id` in its metadata.
pub struct AgentTool {
    agent: Arc<Agent>,
    spec: ToolSpec,
    max_depth: u64,
}

impl AgentTool {
    /// Offers `agent` as the tool `name`; the model sends `{"task": "..."}` and gets the agent's answer.
    pub fn new(name: impl Into<String>, description: impl Into<String>, agent: Arc<Agent>) -> Self {
        let mut spec = ToolSpec::new(
            name,
            description,
            json!({
                "type": "object",
                "properties": {"task": {"type": "string", "description": "What you want this agent to do, with all the context it needs: it cannot see your conversation."}},
                "required": ["task"],
                "additionalProperties": false,
            }),
        );
        spec.tags = vec!["agent".into()];
        spec.risk = Risk::Safe;
        Self {
            agent,
            spec,
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }

    /// How deep delegation may nest before the tool refuses (default 3).
    pub fn max_depth(mut self, depth: u64) -> Self {
        self.max_depth = depth;
        self
    }

    /// Adjust the spec: risk, permissions, timeout, tags.
    pub fn with_spec(mut self, f: impl FnOnce(&mut ToolSpec)) -> Self {
        f(&mut self.spec);
        self
    }
}

#[async_trait]
impl Tool for AgentTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        let task = input["task"]
            .as_str()
            .ok_or_else(|| ToolError::InvalidInput("`task` must be a string".into()))?
            .to_string();
        let depth = ctx
            .metadata
            .get("agent_depth")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if depth >= self.max_depth {
            return Err(ToolError::failed(format!(
                "agents are already nested {depth} levels deep; do this yourself instead of delegating"
            )));
        }
        let control = RunControl::new();
        let mut opts = RunOptions::new()
            .control(control.clone())
            .principal(ctx.principal.clone());
        opts.metadata = ctx.metadata.clone();
        opts.metadata.insert("agent_depth".into(), json!(depth + 1));
        // links the delegated run to the one that asked for it
        if let Some(parent) = ctx.metadata.get("run_id").cloned() {
            opts.metadata.insert("parent_run_id".into(), parent);
        }

        let run = self.agent.run_with(task, opts);
        tokio::pin!(run);
        // cancellation is checked first: a caller that is already cancelled must not start work
        let report = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => {
                control.cancel();
                run.await
            }
            r = &mut run => r,
        }
        .map_err(|e| ToolError::failed(e.to_string()))?;
        // the caller's budgets cover what its delegate spent, whatever the outcome
        ctx.spend.record(report.usage, report.state.cost);

        match report.status {
            RunStatus::Completed => Ok(ToolOutput::text(report.output.unwrap_or_default())),
            RunStatus::Cancelled => Err(ToolError::Cancelled),
            RunStatus::WaitingApproval => Err(ToolError::failed(
                "the agent needs a person's approval, which a delegated agent cannot ask for",
            )),
            other => Err(ToolError::failed(format!(
                "the agent did not finish its task ({other:?})"
            ))),
        }
    }
}
