use std::time::Duration;

use ruxiq_models::prompt::{AttachmentPolicy, Thinking};

/// Behaviour and limits of an agent run.
///
/// Change single settings with [`AgentBuilder::configure`](crate::AgentBuilder::configure), or start from
/// `AgentConfig::default()` and assign fields; new fields may be added in minor releases.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AgentConfig {
    /// The agent's name.
    pub name: String,
    /// The agent's instructions.
    pub system_prompt: String,
    /// Model round trips allowed per user turn.
    pub max_steps: usize,
    /// Tool calls allowed over the whole run.
    pub max_tool_calls: usize,
    /// More calls than this in one model reply are not executed.
    pub max_calls_per_step: usize,
    /// Run the tool calls of one step concurrently.
    pub parallel_tools: bool,
    /// Most tool calls at the same time.
    pub tool_concurrency: usize,
    /// Sampling temperature.
    pub temperature: Option<f64>,
    /// Longest reply, in tokens.
    pub max_output_tokens: Option<u32>,
    /// Per-attempt deadline for model calls.
    pub model_timeout: Option<Duration>,
    /// Extra attempts for retryable model errors.
    pub model_retries: u32,
    /// Stop when the run has used this many model tokens (prompt and completion).
    pub max_total_tokens: Option<u64>,
    /// Stop when tool costs add up to this much.
    pub max_cost: Option<f64>,
    /// Consecutive steps in which every tool call failed before the run gives up.
    pub max_consecutive_tool_errors: usize,
    /// The same call (tool and arguments) may be made this many times; further repeats are refused.
    pub max_identical_calls: usize,
    /// Stream tokens from the model and emit them as events.
    pub stream: bool,
    /// Context window available for the conversation; older turns are dropped to fit. `None` sends everything.
    pub context_tokens: Option<usize>,
    /// Tokens kept free for the model's reply when fitting the context.
    pub reserve_tokens: usize,
    /// Once the conversation exceeds this many tokens, older turns are summarised by the model.
    pub summarize_over: Option<usize>,
    /// Most recent user turns kept verbatim when summarising.
    pub keep_turns: usize,
    /// Tools offered to the model per run when no selector narrows them.
    pub max_tools: usize,
    /// Reasoning effort for models that support it; `None` keeps the provider default.
    pub thinking: Option<Thinking>,
    /// What attachments a run accepts with its input ([`RunOptions::attach`](crate::RunOptions::attach)); input
    /// that breaks it is refused before the model sees it.
    pub attachment_policy: AttachmentPolicy,
    /// Where a session runner keeps the final answer: the session state key it is written to.
    pub output_key: Option<String>,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            name: "agent".into(),
            system_prompt: String::new(),
            max_steps: 12,
            max_tool_calls: 64,
            max_calls_per_step: 8,
            parallel_tools: true,
            tool_concurrency: 4,
            temperature: None,
            max_output_tokens: None,
            model_timeout: Some(Duration::from_secs(120)),
            model_retries: 2,
            max_total_tokens: None,
            max_cost: None,
            max_consecutive_tool_errors: 3,
            max_identical_calls: 2,
            stream: false,
            context_tokens: None,
            reserve_tokens: 1024,
            summarize_over: None,
            keep_turns: 2,
            max_tools: 64,
            thinking: None,
            attachment_policy: AttachmentPolicy::default(),
            output_key: None,
        }
    }
}
