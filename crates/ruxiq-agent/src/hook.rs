//! Hooks: your code at six points of a run, able to change what happens there.
//!
//! | Point | Gets | `Replace(x)` means | Runs |
//! |---|---|---|---|
//! | [`before_agent`](Hook::before_agent) | the user's message, to edit | answer `x` without calling the model | once per turn |
//! | [`after_agent`](Hook::after_agent) | the final answer | answer `x` instead | once per completed turn |
//! | [`before_model`](Hook::before_model) | the request, to edit | use `x` as the model's reply, without calling it | every step |
//! | [`after_model`](Hook::after_model) | the model's reply | use `x` instead | every step |
//! | [`before_tool`](Hook::before_tool) | the arguments, to edit | do not run the tool; `x` is its result | every call |
//! | [`after_tool`](Hook::after_tool) | what became of the call | `x` is its result | every call that ran or was replaced |
//!
//! `Abort(reason)` at any point stops the run: it ends `Failed` with the reason.
//!
//! **Order.** Hooks run in the order they were added. At a *before* point the first `Replace` or `Abort` ends the
//! round, so later hooks are not asked; edits made by earlier hooks are seen by later ones. At an *after* point each
//! hook sees the result as the earlier hooks left it. Guards ([`Guard`](crate::Guard)) check what actually crosses into
//! or out of the model, so they run *after* the hooks have made their changes: on the edited input, the final
//! arguments, the final tool result and the final answer.

use async_trait::async_trait;
use ruxiq_models::prompt::Message;
use ruxiq_models::response::TokenUsage;
use ruxiq_models::tool::{ToolCall, ToolDefinition};
use ruxiq_tools::{Extensions, Principal};
use serde_json::{Map, Value};

use crate::state::CallOutcome;

/// What a hook wants to happen next.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum HookAction<T> {
    /// Carry on (with any edits the hook made).
    Continue,
    /// Use this instead; see the table in the [module docs](self).
    Replace(T),
    /// Stop the run: it fails with this reason.
    Abort(String),
}

/// What a hook knows about the run it is in.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct HookContext<'a> {
    /// The agent.
    pub agent: &'a str,
    /// The run.
    pub run_id: &'a str,
    /// Who the run is for.
    pub principal: &'a Principal,
    /// The step, for model and tool hooks.
    pub step: Option<usize>,
    /// The run's [`RunOptions::metadata`](crate::RunOptions::metadata).
    pub metadata: &'a Map<String, Value>,
    /// The run's [`RunOptions::extensions`](crate::RunOptions::extensions), for example a session.
    pub extensions: &'a Extensions,
}

impl<'a> HookContext<'a> {
    /// For code that runs hooks outside an agent (graph nodes, custom loops).
    pub fn new(
        agent: &'a str,
        run_id: &'a str,
        principal: &'a Principal,
        metadata: &'a Map<String, Value>,
        extensions: &'a Extensions,
    ) -> Self {
        Self {
            agent,
            run_id,
            principal,
            step: None,
            metadata,
            extensions,
        }
    }

    /// Sets the step.
    pub fn with_step(mut self, step: usize) -> Self {
        self.step = Some(step);
        self
    }
}

/// What is about to be sent to the model. Hooks may change any of it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ModelRequest {
    /// The system prompt.
    pub system: String,
    /// The conversation.
    pub messages: Vec<Message>,
    /// The tools offered.
    pub tools: Vec<ToolDefinition>,
}

/// A reply from the model, or one a hook made up.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct ModelResponse {
    /// The answer.
    pub text: String,
    /// Tools to call.
    pub tool_calls: Vec<ToolCall>,
    /// Tokens used.
    pub usage: TokenUsage,
}

impl ModelRequest {
    /// A request.
    pub fn new(
        system: impl Into<String>,
        messages: Vec<Message>,
        tools: Vec<ToolDefinition>,
    ) -> Self {
        Self {
            system: system.into(),
            messages,
            tools,
        }
    }
}

impl ModelResponse {
    /// Sets the usage.
    pub fn with_usage(mut self, usage: TokenUsage) -> Self {
        self.usage = usage;
        self
    }

    /// A plain answer.
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }

    /// A reply that calls tools.
    pub fn tool_calls(text: impl Into<String>, calls: Vec<ToolCall>) -> Self {
        Self {
            text: text.into(),
            tool_calls: calls,
            usage: TokenUsage::default(),
        }
    }
}

/// Code that runs at the six points of a run. Every method defaults to `Continue`, so implement only what you need.
/// Hooks are called inline and may run concurrently for different runs (and, for tool hooks, for calls of one step):
/// keep them quick and free of shared mutable state without locking.
///
/// For a hook made of plain functions use [`FnHook`].
#[async_trait]
pub trait Hook: Send + Sync {
    /// Before the run starts; may change the input, answer instead (`Replace`) or stop it.
    async fn before_agent(
        &self,
        _input: &mut String,
        _ctx: &HookContext<'_>,
    ) -> HookAction<String> {
        HookAction::Continue
    }

    /// After the run's answer; may replace it.
    async fn after_agent(&self, _output: &str, _ctx: &HookContext<'_>) -> HookAction<String> {
        HookAction::Continue
    }

    /// Before each model call; may change the request or answer instead of the model.
    async fn before_model(
        &self,
        _request: &mut ModelRequest,
        _ctx: &HookContext<'_>,
    ) -> HookAction<ModelResponse> {
        HookAction::Continue
    }

    /// After each model call; may replace the reply.
    async fn after_model(
        &self,
        _response: &ModelResponse,
        _ctx: &HookContext<'_>,
    ) -> HookAction<ModelResponse> {
        HookAction::Continue
    }

    /// Before each tool call; may change the arguments or give a result instead.
    async fn before_tool(
        &self,
        _tool: &str,
        _arguments: &mut Value,
        _ctx: &HookContext<'_>,
    ) -> HookAction<String> {
        HookAction::Continue
    }

    /// After each tool call; may replace the result.
    async fn after_tool(
        &self,
        _tool: &str,
        _arguments: &Value,
        _outcome: &CallOutcome,
        _ctx: &HookContext<'_>,
    ) -> HookAction<String> {
        HookAction::Continue
    }
}

type BeforeAgent = Box<dyn Fn(&mut String, &HookContext<'_>) -> HookAction<String> + Send + Sync>;
type AfterAgent = Box<dyn Fn(&str, &HookContext<'_>) -> HookAction<String> + Send + Sync>;
type BeforeModel =
    Box<dyn Fn(&mut ModelRequest, &HookContext<'_>) -> HookAction<ModelResponse> + Send + Sync>;
type AfterModel =
    Box<dyn Fn(&ModelResponse, &HookContext<'_>) -> HookAction<ModelResponse> + Send + Sync>;
type BeforeTool =
    Box<dyn Fn(&str, &mut Value, &HookContext<'_>) -> HookAction<String> + Send + Sync>;
type AfterTool =
    Box<dyn Fn(&str, &Value, &CallOutcome, &HookContext<'_>) -> HookAction<String> + Send + Sync>;

/// A hook made of functions, one per point you care about.
///
/// ```
/// use std::sync::Arc;
/// use ruxiq_agent::{FnHook, HookAction, ModelResponse};
///
/// let hook = FnHook::new()
///     // answer greetings without asking the model
///     .before_model(|req, _| match req.messages.last() {
///         Some(m) if m.content.trim().eq_ignore_ascii_case("hi") => HookAction::Replace(ModelResponse::text("Hello!")),
///         _ => HookAction::Continue,
///     })
///     // never let a tool be called with a production database name
///     .before_tool(|_, args, _| {
///         if args.to_string().contains("prod") {
///             HookAction::Replace("Refused: production databases are off limits.".into())
///         } else {
///             HookAction::Continue
///         }
///     });
/// let _ = Arc::new(hook);
/// ```
#[derive(Default)]
pub struct FnHook {
    before_agent: Option<BeforeAgent>,
    after_agent: Option<AfterAgent>,
    before_model: Option<BeforeModel>,
    after_model: Option<AfterModel>,
    before_tool: Option<BeforeTool>,
    after_tool: Option<AfterTool>,
}

impl FnHook {
    /// A hook that does nothing yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Runs `f` before the run starts.
    pub fn before_agent(
        mut self,
        f: impl Fn(&mut String, &HookContext<'_>) -> HookAction<String> + Send + Sync + 'static,
    ) -> Self {
        self.before_agent = Some(Box::new(f));
        self
    }

    /// Runs `f` after the run's answer.
    pub fn after_agent(
        mut self,
        f: impl Fn(&str, &HookContext<'_>) -> HookAction<String> + Send + Sync + 'static,
    ) -> Self {
        self.after_agent = Some(Box::new(f));
        self
    }

    /// Runs `f` before each model call.
    pub fn before_model(
        mut self,
        f: impl Fn(&mut ModelRequest, &HookContext<'_>) -> HookAction<ModelResponse>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.before_model = Some(Box::new(f));
        self
    }

    /// Runs `f` after each model call.
    pub fn after_model(
        mut self,
        f: impl Fn(&ModelResponse, &HookContext<'_>) -> HookAction<ModelResponse>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.after_model = Some(Box::new(f));
        self
    }

    /// Runs `f` before each tool call.
    pub fn before_tool(
        mut self,
        f: impl Fn(&str, &mut Value, &HookContext<'_>) -> HookAction<String> + Send + Sync + 'static,
    ) -> Self {
        self.before_tool = Some(Box::new(f));
        self
    }

    /// Runs `f` after each tool call.
    pub fn after_tool(
        mut self,
        f: impl Fn(&str, &Value, &CallOutcome, &HookContext<'_>) -> HookAction<String>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.after_tool = Some(Box::new(f));
        self
    }
}

#[async_trait]
impl Hook for FnHook {
    async fn before_agent(&self, input: &mut String, ctx: &HookContext<'_>) -> HookAction<String> {
        self.before_agent
            .as_ref()
            .map_or(HookAction::Continue, |f| f(input, ctx))
    }

    async fn after_agent(&self, output: &str, ctx: &HookContext<'_>) -> HookAction<String> {
        self.after_agent
            .as_ref()
            .map_or(HookAction::Continue, |f| f(output, ctx))
    }

    async fn before_model(
        &self,
        request: &mut ModelRequest,
        ctx: &HookContext<'_>,
    ) -> HookAction<ModelResponse> {
        self.before_model
            .as_ref()
            .map_or(HookAction::Continue, |f| f(request, ctx))
    }

    async fn after_model(
        &self,
        response: &ModelResponse,
        ctx: &HookContext<'_>,
    ) -> HookAction<ModelResponse> {
        self.after_model
            .as_ref()
            .map_or(HookAction::Continue, |f| f(response, ctx))
    }

    async fn before_tool(
        &self,
        tool: &str,
        arguments: &mut Value,
        ctx: &HookContext<'_>,
    ) -> HookAction<String> {
        self.before_tool
            .as_ref()
            .map_or(HookAction::Continue, |f| f(tool, arguments, ctx))
    }

    async fn after_tool(
        &self,
        tool: &str,
        arguments: &Value,
        outcome: &CallOutcome,
        ctx: &HookContext<'_>,
    ) -> HookAction<String> {
        self.after_tool
            .as_ref()
            .map_or(HookAction::Continue, |f| f(tool, arguments, outcome, ctx))
    }
}
