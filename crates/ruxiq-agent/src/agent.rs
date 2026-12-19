use std::collections::{HashMap, HashSet};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures_util::future::join_all;
use futures_util::{Stream, StreamExt};
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Attachment, Message, Prompt, PromptConfig, Reasoning, Thinking};
use ruxiq_models::reliability::with_retry;
use ruxiq_models::response::TokenUsage;
use ruxiq_models::tool::ToolCall;
use ruxiq_tools::{
    CancelToken, Extensions, Principal, SpendTotals, Tool, ToolContext, ToolError, ToolOutput,
    ToolRegistry, ToolRun, ToolSelector,
};
use serde_json::{Value, json};
use tokio::sync::{Semaphore, mpsc};
use tracing::Instrument;

use crate::approval::{ApprovalPolicy, ApprovalRequest, Approver, Decision, Verdict};
use crate::config::AgentConfig;
use crate::context::{ApproxCounter, ContextManager, TokenCounter};
use crate::error::{AgentError, Result};
use crate::event::{AgentEvent, Observer};
use crate::guard::{Guard, GuardContext, GuardVerdict};
use crate::hook::{Hook, HookAction, HookContext, ModelRequest, ModelResponse};
use crate::instruction::{InstructionVars, render_instructions};
use crate::provider::ContextProvider;
use crate::recovery::RecoveryPolicy;
use crate::state::{
    CallOutcome, CallRecord, Disposition, InFlight, Limit, PendingTool, PlannedCall, RunState,
    RunStatus, StepRecord, call_signature,
};
use crate::store::RunStore;

/// Where a run's events go: the caller's stream (if any) and the agent's observers.
#[derive(Clone)]
pub(crate) struct Sink {
    tx: Option<mpsc::UnboundedSender<AgentEvent>>,
    observers: Arc<Vec<Arc<dyn Observer>>>,
    agent: Arc<str>,
    /// The run the following events belong to; set when a run starts or continues.
    run_id: Arc<std::sync::Mutex<String>>,
}

impl Sink {
    pub(crate) fn set_run(&self, run_id: &str) {
        *self.run_id.lock().unwrap_or_else(|e| e.into_inner()) = run_id.to_string();
    }
}

pub(crate) fn emit(sink: &Sink, event: AgentEvent) {
    if let AgentEvent::RunStarted { run_id, .. } = &event {
        sink.set_run(run_id);
    }
    let run_id = sink
        .run_id
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    for o in sink.observers.iter() {
        // an observer that panics must not take the run down with it
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            o.on_run_event(&sink.agent, &run_id, &event)
        }));
    }
    if let Some(tx) = &sink.tx {
        let _ = tx.send(event); // a subscriber that went away must not stop the run
    }
}

/// Pause and cancel switches for a run in progress. Clones share state, so
/// keep one to control a run from elsewhere.
#[derive(Debug, Clone, Default)]
pub struct RunControl {
    cancel: CancelToken,
    paused: Arc<AtomicBool>,
}

impl RunControl {
    /// A control that is neither paused nor cancelled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Stops the run as soon as possible: running tools and the model call are abandoned.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Stops the run after the current step. Resume it with [`Agent::continue_run`].
    pub fn pause(&self) {
        self.paused.store(true, Ordering::SeqCst);
    }

    /// Clears a pause request, e.g. before reusing this control to continue a paused run.
    pub fn unpause(&self) {
        self.paused.store(false, Ordering::SeqCst);
    }

    /// Whether [`cancel`](Self::cancel) was called.
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    pub(crate) fn token(&self) -> &CancelToken {
        &self.cancel
    }

    /// Whether a pause was requested.
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }
}

/// Per-run settings that do not belong to the agent itself.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct RunOptions {
    /// Pause and cancel switches for the run.
    pub control: RunControl,
    /// Who the tools act for; defaults to the agent's principal.
    pub principal: Option<Principal>,
    /// Passed to tools in their [`ToolContext`].
    pub metadata: serde_json::Map<String, Value>,
    /// Images, audio or documents sent with the input, checked against the agent's
    /// [`attachment_policy`](crate::AgentConfig::attachment_policy).
    pub attachments: Vec<Attachment>,
    /// Typed values for tools ([`ToolContext::extension`]) and hooks, such as a session.
    pub extensions: Extensions,
    /// Values for `{placeholders}` in the agent's instructions. Without them the instructions are used as written.
    pub vars: Option<InstructionVars>,
}

impl RunOptions {
    /// The defaults: the agent's principal, no metadata, no attachments.
    pub fn new() -> Self {
        Self::default()
    }

    /// Uses `control` to pause or cancel the run.
    pub fn control(mut self, control: RunControl) -> Self {
        self.control = control;
        self
    }

    /// Runs for `principal` instead of the agent's own.
    pub fn principal(mut self, principal: Principal) -> Self {
        self.principal = Some(principal);
        self
    }

    /// Adds metadata.
    pub fn metadata(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Hands a typed value to the tools and hooks of the run.
    pub fn extension<T: Send + Sync + 'static>(mut self, value: T) -> Self {
        self.extensions.insert(value);
        self
    }

    /// Fills in the `{placeholders}` of the agent's instructions; see [`InstructionVars`].
    pub fn vars(mut self, vars: InstructionVars) -> Self {
        self.vars = Some(vars);
        self
    }

    /// Sends an image, audio clip or document with the input.
    pub fn attach(mut self, attachment: Attachment) -> Self {
        self.attachments.push(attachment);
        self
    }
}

/// What a run produced, with the state needed to carry on.
#[derive(Debug, Clone)]
pub struct RunReport {
    /// The run's id.
    pub run_id: String,
    /// How it stands.
    pub status: RunStatus,
    /// The final answer, once the run has completed.
    pub output: Option<String>,
    /// Calls that need a person's decision before the run can continue.
    pub pending_approvals: Vec<ApprovalRequest>,
    /// Tokens used by the whole run.
    pub usage: TokenUsage,
    /// Model round trips so far.
    pub steps: usize,
    /// Pass this back to [`Agent::resume`], [`Agent::continue_run`] or [`Agent::reply`].
    pub state: RunState,
}

impl RunReport {
    /// Long-running tool calls still to be completed with [`Agent::complete_tool`].
    pub fn pending_tools(&self) -> &[PendingTool] {
        &self.state.pending_tools
    }

    /// Whether the run finished with an answer.
    pub fn is_completed(&self) -> bool {
        self.status == RunStatus::Completed
    }

    /// The final answer, if any.
    pub fn text(&self) -> Option<&str> {
        self.output.as_deref()
    }
}

/// The outcome of a single [`Agent::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    /// More steps are needed.
    Continue,
    /// The run stopped; see its status.
    Stopped,
}

/// Events of a run in progress, as a stream; call [`finish`](Self::finish) for the final report.
pub struct RunStream {
    rx: mpsc::UnboundedReceiver<AgentEvent>,
    handle: tokio::task::JoinHandle<Result<RunReport>>,
}

impl Stream for RunStream {
    type Item = AgentEvent;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<AgentEvent>> {
        self.rx.poll_recv(cx)
    }
}

impl RunStream {
    /// Waits for the run to end (events not yet read are discarded).
    pub async fn finish(self) -> Result<RunReport> {
        drop(self.rx);
        self.handle
            .await
            .map_err(|e| AgentError::State(format!("the run task failed: {e}")))?
    }
}

static RUN_SEQ: AtomicU64 = AtomicU64::new(0);

fn new_run_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("run_{nanos:x}_{}", RUN_SEQ.fetch_add(1, Ordering::Relaxed))
}

/// How a failed tool call is explained to the model, in a way that helps it recover.
fn tool_error_text(e: &ToolError) -> String {
    match e {
        ToolError::InvalidInput(m) => {
            format!("Error: invalid arguments ({m}). Fix the arguments and call the tool again.")
        }
        ToolError::RateLimited { retry_after } => format!(
            "Error: rate limited. Try again in about {} seconds, or use a different approach.",
            retry_after.as_secs().max(1)
        ),
        ToolError::CircuitOpen { retry_after } => format!(
            "Error: this tool is temporarily unavailable. Do not call it again for at least {} seconds.",
            retry_after.as_secs().max(1)
        ),
        ToolError::NotFound(n) => {
            format!("Error: there is no tool named `{n}`. Use only the tools you were given.")
        }
        other => format!("Error: {other}"),
    }
}

/// An agent: a model, tools, and the rules for using them.
///
/// Build one with [`Agent::builder`]. A run is a loop of model calls and tool
/// executions that ends with an answer, or with a status explaining why not.
/// All progress lives in a plain [`RunState`], so runs can be paused for
/// approval, stopped, saved, inspected, rolled back, forked and resumed.
pub struct Agent {
    pub(crate) llm: Arc<dyn LLM>,
    pub(crate) tools: ToolRegistry,
    pub(crate) config: AgentConfig,
    pub(crate) policy: ApprovalPolicy,
    pub(crate) approver: Option<Arc<dyn Approver>>,
    pub(crate) selector: Option<(Arc<dyn ToolSelector>, usize)>,
    pub(crate) provider: Option<Arc<dyn ContextProvider>>,
    pub(crate) store: Option<Arc<dyn RunStore>>,
    pub(crate) observers: Arc<Vec<Arc<dyn Observer>>>,
    pub(crate) guards: Arc<Vec<Arc<dyn Guard>>>,
    pub(crate) hooks: Arc<Vec<Arc<dyn Hook>>>,
    pub(crate) recovery: Option<Arc<RecoveryPolicy>>,
    pub(crate) principal: Principal,
    pub(crate) context: ContextManager,
    pub(crate) model_limit: Option<ModelLimit>,
}

/// A shared budget of model calls.
#[derive(Clone)]
pub(crate) struct ModelLimit {
    key: String,
    limit: ruxiq_tools::RateLimit,
    backend: Arc<dyn ruxiq_tools::RateLimitBackend>,
}

/// Configures an [`Agent`].
pub struct AgentBuilder {
    llm: Arc<dyn LLM>,
    registry: Option<ToolRegistry>,
    tools: Vec<Arc<dyn Tool>>,
    config: AgentConfig,
    policy: ApprovalPolicy,
    approver: Option<Arc<dyn Approver>>,
    selector: Option<(Arc<dyn ToolSelector>, usize)>,
    provider: Option<Arc<dyn ContextProvider>>,
    store: Option<Arc<dyn RunStore>>,
    observers: Vec<Arc<dyn Observer>>,
    guards: Vec<Arc<dyn Guard>>,
    hooks: Vec<Arc<dyn Hook>>,
    recovery: Option<Arc<RecoveryPolicy>>,
    principal: Principal,
    counter: Option<Box<dyn TokenCounter>>,
    model_limit: Option<(String, ruxiq_tools::RateLimit)>,
    limits: Option<Arc<dyn ruxiq_tools::RateLimitBackend>>,
}

impl AgentBuilder {
    /// The agent's name, used in events, traces and handoffs.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.config.name = name.into();
        self
    }

    /// The agent's instructions; `{placeholders}` are filled from [`RunOptions::vars`].
    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.config.system_prompt = prompt.into();
        self
    }

    /// Uses an existing registry (shared with other agents). Tools added with
    /// [`tool`](Self::tool) are registered into it.
    pub fn registry(mut self, registry: ToolRegistry) -> Self {
        self.registry = Some(registry);
        self
    }

    /// Adds a tool.
    pub fn tool(mut self, tool: Arc<dyn Tool>) -> Self {
        self.tools.push(tool);
        self
    }

    /// Adds several tools, for example a toolset such as `ruxiq_tools::builtin::file_tools(..)`.
    pub fn tools(mut self, tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Self {
        self.tools.extend(tools);
        self
    }

    /// Replaces the whole configuration, including the name and system prompt set before it. To change single
    /// settings and keep the rest, use [`configure`](Self::configure).
    pub fn config(mut self, config: AgentConfig) -> Self {
        self.config = config;
        self
    }

    /// Changes settings in place, keeping everything else:
    /// `.configure(|c| { c.model_timeout = Some(Duration::from_secs(30)); c.model_retries = 1; })`.
    pub fn configure(mut self, change: impl FnOnce(&mut AgentConfig)) -> Self {
        change(&mut self.config);
        self
    }

    /// Model round trips allowed per user turn (at least 1).
    pub fn max_steps(mut self, n: usize) -> Self {
        self.config.max_steps = n.max(1);
        self
    }

    /// Sampling temperature.
    pub fn temperature(mut self, t: f64) -> Self {
        self.config.temperature = Some(t);
        self
    }

    /// How much the model may reason before answering (models that support it).
    pub fn thinking(mut self, thinking: Thinking) -> Self {
        self.config.thinking = Some(thinking);
        self
    }

    /// What attachments runs accept with their input (default: common images, PDFs and audio, no URLs).
    pub fn attachment_policy(mut self, policy: ruxiq_models::prompt::AttachmentPolicy) -> Self {
        self.config.attachment_policy = policy;
        self
    }

    /// Stream the model's reply and emit [`AgentEvent::TextDelta`]s.
    pub fn stream(mut self, stream: bool) -> Self {
        self.config.stream = stream;
        self
    }

    /// Summarise older turns once the conversation passes `tokens`.
    pub fn summarize_over(mut self, tokens: usize) -> Self {
        self.config.summarize_over = Some(tokens);
        self
    }

    /// Stops a run after this many tokens.
    pub fn max_total_tokens(mut self, n: u64) -> Self {
        self.config.max_total_tokens = Some(n);
        self
    }

    /// Stops a run when tool costs reach this.
    pub fn max_cost(mut self, cost: f64) -> Self {
        self.config.max_cost = Some(cost);
        self
    }

    /// Fits the conversation to this many tokens by dropping the oldest turns.
    pub fn context_tokens(mut self, n: usize) -> Self {
        self.config.context_tokens = Some(n);
        self
    }

    /// How tokens are estimated for the context window (default about four characters per token).
    pub fn token_counter(mut self, counter: Box<dyn TokenCounter>) -> Self {
        self.counter = Some(counter);
        self
    }

    /// Which calls need a person's approval, or are refused.
    pub fn approval_policy(mut self, policy: ApprovalPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Decides approvals inline. Without one, a run that needs approval stops
    /// with [`RunStatus::WaitingApproval`] and is resumed with [`Agent::resume`].
    pub fn approver(mut self, approver: Arc<dyn Approver>) -> Self {
        self.approver = Some(approver);
        self
    }

    /// Offers the model only the `limit` tools that best fit the task.
    pub fn tool_selector(mut self, selector: Arc<dyn ToolSelector>, limit: usize) -> Self {
        self.selector = Some((selector, limit.max(1)));
        self
    }

    /// Adds context to the system prompt at the start of every user turn (e.g. recalled memories).
    pub fn context_provider(mut self, provider: Arc<dyn ContextProvider>) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Receives every event of every run, for metrics, logs and audit. Observers run inline,
    /// so they must be quick and must not block.
    pub fn observer(mut self, observer: Arc<dyn Observer>) -> Self {
        self.observers.push(observer);
        self
    }

    /// How tool failures are recovered from: credentials refreshed, arguments repaired, alternates tried,
    /// rate limits waited out, and the rest escalated.
    pub fn recovery(mut self, policy: RecoveryPolicy) -> Self {
        self.recovery = Some(Arc::new(policy));
        self
    }

    /// Adds a guardrail. Guards check user input, tool arguments, tool output and the final answer.
    pub fn guard(mut self, guard: Arc<dyn Guard>) -> Self {
        self.guards.push(guard);
        self
    }

    /// Saves the run after every step and when it stops, so it can be resumed after a restart
    /// (see [`Agent::load_run`]). A failed save is logged and the run carries on.
    /// Adds a hook; hooks run in the order added. See [`Hook`].
    pub fn hook(mut self, hook: Arc<dyn Hook>) -> Self {
        self.hooks.push(hook);
        self
    }

    /// Writes the final answer to this key of the session state, when the agent runs in a session.
    pub fn output_key(mut self, key: impl Into<String>) -> Self {
        self.config.output_key = Some(key.into());
        self
    }

    /// Saves every step of every run here, so runs survive restarts.
    pub fn run_store(mut self, store: Arc<dyn RunStore>) -> Self {
        self.store = Some(store);
        self
    }

    /// The identity tools run as (their permissions are checked against it).
    /// The default has no permissions, so tools that require one are refused until you grant it.
    pub fn principal(mut self, principal: Principal) -> Self {
        self.principal = principal;
        self
    }

    /// At most `burst` model calls at once and `per_second` after that, counted in the bucket `key`: give agents
    /// that share a provider's quota the same key. A step that finds no call left waits for one (up to the model
    /// timeout, or a minute), so runs slow down instead of failing with the provider's rate-limit errors.
    pub fn model_rate_limit(mut self, key: impl Into<String>, per_second: f64, burst: u32) -> Self {
        self.model_limit = Some((
            key.into(),
            ruxiq_tools::RateLimit {
                per_second: per_second.max(1e-6),
                burst: burst.max(1),
            },
        ));
        self
    }

    /// Keeps the [`model_rate_limit`](Self::model_rate_limit) bucket in `backend`, shared by every process using
    /// it (for example `ruxiq-store-postgres`). Without it the bucket is this agent's own.
    pub fn limits(mut self, backend: Arc<dyn ruxiq_tools::RateLimitBackend>) -> Self {
        self.limits = Some(backend);
        self
    }

    /// Builds the agent; fails on an invalid configuration or a tool that cannot be registered.
    pub fn build(self) -> Result<Agent> {
        let registry = self.registry.unwrap_or_default();
        for tool in self.tools {
            registry.register(tool)?;
        }
        if self.config.max_steps == 0 {
            return Err(AgentError::Config("max_steps must be at least 1".into()));
        }
        Ok(Agent {
            llm: self.llm,
            tools: registry,
            config: self.config,
            policy: self.policy,
            approver: self.approver,
            selector: self.selector,
            provider: self.provider,
            store: self.store,
            observers: Arc::new(self.observers),
            guards: Arc::new(self.guards),
            hooks: Arc::new(self.hooks),
            recovery: self.recovery,
            principal: self.principal,
            context: ContextManager::new(self.counter.unwrap_or_else(|| Box::new(ApproxCounter))),
            model_limit: self.model_limit.map(|(key, limit)| ModelLimit {
                key: format!("model:{key}"),
                limit,
                backend: self
                    .limits
                    .unwrap_or_else(|| Arc::new(ruxiq_tools::LocalLimits::new())),
            }),
        })
    }
}

/// A model reply, however it was obtained.
struct ModelReply {
    text: String,
    tool_calls: Vec<ToolCall>,
    usage: TokenUsage,
    reasoning: Vec<Reasoning>,
    provider_data: Option<Value>,
}

impl From<ModelResponse> for ModelReply {
    fn from(r: ModelResponse) -> Self {
        Self {
            text: r.text,
            tool_calls: r.tool_calls,
            usage: r.usage,
            reasoning: vec![],
            provider_data: None,
        }
    }
}

/// How a turn begins, after the `before_agent` hooks and the input guards.
enum TurnStart {
    Go(String),
    /// A hook answered (the input, as edited, and the answer).
    Answer(String, String),
    Refuse(String),
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or_default()
}

enum ModelFailure {
    Cancelled,
    Failed(String),
}

impl Agent {
    /// Starts building an agent around `llm`.
    pub fn builder(llm: Arc<dyn LLM>) -> AgentBuilder {
        AgentBuilder {
            llm,
            registry: None,
            tools: vec![],
            config: AgentConfig::default(),
            policy: ApprovalPolicy::default(),
            approver: None,
            selector: None,
            provider: None,
            store: None,
            observers: vec![],
            guards: vec![],
            hooks: vec![],
            recovery: None,
            principal: Principal::anonymous(),
            counter: None,
            model_limit: None,
            limits: None,
        }
    }

    /// The agent's name.
    pub fn name(&self) -> &str {
        &self.config.name
    }

    fn sink(&self, tx: Option<mpsc::UnboundedSender<AgentEvent>>) -> Sink {
        Sink {
            tx,
            observers: self.observers.clone(),
            agent: self.config.name.as_str().into(),
            run_id: Arc::default(),
        }
    }

    /// Its configuration.
    pub fn config(&self) -> &AgentConfig {
        &self.config
    }

    /// The model the agent talks to (for example to let it judge evaluation runs).
    pub fn llm(&self) -> &Arc<dyn LLM> {
        &self.llm
    }

    /// Its tools.
    pub fn tools(&self) -> &ToolRegistry {
        &self.tools
    }

    // ------------------------------------------------------------ entry points

    /// Runs the agent on `input` from scratch.
    pub async fn run(&self, input: impl Into<String>) -> Result<RunReport> {
        self.run_with(input, RunOptions::default()).await
    }

    /// Runs the agent on `input` with per-run options.
    pub async fn run_with(&self, input: impl Into<String>, opts: RunOptions) -> Result<RunReport> {
        self.run_inner(input.into(), opts, self.sink(None)).await
    }

    /// Runs the agent in a background task and streams its events.
    pub fn stream(self: &Arc<Self>, input: impl Into<String>, opts: RunOptions) -> RunStream {
        let (tx, rx) = mpsc::unbounded_channel();
        let (agent, input) = (self.clone(), input.into());
        let handle = tokio::spawn(async move {
            {
                let sink = agent.sink(Some(tx));
                agent.run_inner(input, opts, sink)
            }
            .await
        });
        RunStream { rx, handle }
    }

    /// Like [`reply`](Self::reply) but in a background task, streaming events.
    pub fn stream_reply(
        self: &Arc<Self>,
        state: RunState,
        input: impl Into<String>,
        opts: RunOptions,
    ) -> RunStream {
        let (tx, rx) = mpsc::unbounded_channel();
        let (agent, input) = (self.clone(), input.into());
        let handle = tokio::spawn(async move {
            let sink = agent.sink(Some(tx));
            agent.reply_inner(state, input, opts, sink).await
        });
        RunStream { rx, handle }
    }

    /// Like [`resume`](Self::resume) but in a background task, streaming events.
    pub fn stream_resume(
        self: &Arc<Self>,
        state: RunState,
        decisions: Vec<(String, Decision)>,
        opts: RunOptions,
    ) -> RunStream {
        let (tx, rx) = mpsc::unbounded_channel();
        let agent = self.clone();
        let handle = tokio::spawn(async move {
            let sink = agent.sink(Some(tx));
            agent.resume_inner(state, decisions, opts, sink).await
        });
        RunStream { rx, handle }
    }

    /// Continues a conversation with a new user message, keeping everything said so far.
    pub async fn reply(
        &self,
        state: RunState,
        input: impl Into<String>,
        opts: RunOptions,
    ) -> Result<RunReport> {
        self.reply_inner(state, input.into(), opts, self.sink(None))
            .await
    }

    /// Answers the approval requests of a run that stopped in [`RunStatus::WaitingApproval`]
    /// (the call ids are those of the report's `pending_approvals`) and carries on.
    /// Requests left unanswered keep the run waiting.
    pub async fn resume(
        &self,
        state: RunState,
        decisions: Vec<(String, Decision)>,
        opts: RunOptions,
    ) -> Result<RunReport> {
        self.resume_inner(state, decisions, opts, self.sink(None))
            .await
    }

    /// Carries on a paused run, retries a failed one from where it stopped, or
    /// grants a fresh step allowance to one that hit its step limit.
    pub async fn continue_run(&self, state: RunState, opts: RunOptions) -> Result<RunReport> {
        self.continue_inner(state, opts, self.sink(None)).await
    }

    /// Delivers the final result of a long-running tool call (see [`ToolSpec::long_running`](ruxiq_tools::ToolSpec))
    /// and lets the agent carry on with it, like a reply. The result passes the agent's tool-output guards.
    pub async fn complete_tool(
        &self,
        state: RunState,
        call_id: &str,
        result: impl Into<String>,
        opts: RunOptions,
    ) -> Result<RunReport> {
        self.complete_tool_inner(state, call_id, result.into(), opts, self.sink(None))
            .await
    }

    async fn complete_tool_inner(
        &self,
        mut state: RunState,
        call_id: &str,
        result: String,
        opts: RunOptions,
        sink: Sink,
    ) -> Result<RunReport> {
        if state.in_flight.is_some() {
            return Err(AgentError::State(
                "a step is in progress; finish it before completing a tool call".into(),
            ));
        }
        let Some(at) = state
            .pending_tools
            .iter()
            .position(|p| p.call_id == call_id)
        else {
            return Err(AgentError::State(format!(
                "no long-running call `{call_id}` is waiting for its result"
            )));
        };
        let pending = state.pending_tools.remove(at);
        let principal = opts
            .principal
            .clone()
            .unwrap_or_else(|| self.principal.clone());
        let gctx = GuardContext {
            agent: &self.config.name,
            run_id: &state.run_id,
            principal: &principal,
        };
        let mut text = result;
        for g in self.guards.iter() {
            match g.check_tool_output(&pending.tool, &text, &gctx).await {
                GuardVerdict::Allow => {}
                GuardVerdict::Rewrite(t) => text = t,
                GuardVerdict::Block(reason) => {
                    text = format!("the result was withheld by a security policy ({reason})");
                    break;
                }
            }
        }
        state.messages.push(Message::user(format!(
            "The long-running `{}` call `{}` has finished. Its result:\n{text}",
            pending.tool, pending.call_id
        )));
        state.output = None;
        state.status = RunStatus::Running;
        state.turn_start = state.steps.len();
        state.consecutive_failed_steps = 0;
        state.empty_replies = 0;
        emit(
            &sink,
            AgentEvent::RunStarted {
                run_id: state.run_id.clone(),
                traceparent: None,
            },
        );
        Ok(self.drive(state, &opts, &sink).await)
    }

    /// Performs exactly one step (one model call and the tool calls it asks for),
    /// for debuggers and step-through tooling. Create the first state with [`start`](Self::start).
    pub async fn step(&self, state: &mut RunState, opts: &RunOptions) -> Result<StepOutcome> {
        if state.status.is_finished() {
            return Err(AgentError::State(format!(
                "the run is already finished ({:?})",
                state.status
            )));
        }
        let sink = self.sink(None);
        sink.set_run(&state.run_id);
        Ok(self.step_inner(state, opts, &sink).await)
    }

    /// A state ready to run on `input`, without running anything yet.
    pub fn start(&self, input: impl Into<String>) -> RunState {
        let mut state = RunState::new(new_run_id());
        state.owner = crate::RunOwner::of(&self.principal);
        let input = input.into();
        self.select_tools(&mut state, &input);
        state.messages.push(Message::user(input));
        state
    }

    // ---------------------------------------------------------------- internals

    async fn run_inner(&self, input: String, opts: RunOptions, sink: Sink) -> Result<RunReport> {
        let mut state = RunState::new(new_run_id());
        let principal = opts
            .principal
            .clone()
            .unwrap_or_else(|| self.principal.clone());
        state.owner = crate::RunOwner::of(&principal);
        let input = match self
            .start_turn(input, &principal, &state.run_id, &opts)
            .await
        {
            TurnStart::Go(t) => t,
            TurnStart::Answer(input, answer) => {
                return Ok(self.answered(state, input, answer, &principal, &sink).await);
            }
            TurnStart::Refuse(reason) => return Ok(self.refuse(state, reason, &sink)),
        };
        if let Err(reason) = self.check_attachments(&opts) {
            return Ok(self.refuse(state, format!("blocked by a guardrail: {reason}"), &sink));
        }
        self.select_tools(&mut state, &input);
        self.recall_context(&mut state, &input, &opts).await;
        state
            .messages
            .push(Message::user(input).with_attachments(opts.attachments.iter().cloned()));
        emit(
            &sink,
            AgentEvent::RunStarted {
                run_id: state.run_id.clone(),
                traceparent: opts
                    .metadata
                    .get("traceparent")
                    .and_then(|v| v.as_str())
                    .map(String::from),
            },
        );
        Ok(self.drive(state, &opts, &sink).await)
    }

    async fn reply_inner(
        &self,
        mut state: RunState,
        input: String,
        opts: RunOptions,
        sink: Sink,
    ) -> Result<RunReport> {
        if state.in_flight.is_some() {
            return Err(AgentError::State(
                "tool calls are still awaiting approval; resolve them before sending a new message"
                    .into(),
            ));
        }
        if state
            .messages
            .last()
            .is_some_and(|m| !m.tool_calls.is_empty())
        {
            return Err(AgentError::State(
                "the conversation ends in tool calls without results".into(),
            ));
        }
        let principal = opts
            .principal
            .clone()
            .unwrap_or_else(|| self.principal.clone());
        let input = match self
            .start_turn(input, &principal, &state.run_id, &opts)
            .await
        {
            TurnStart::Go(t) => t,
            TurnStart::Answer(input, answer) => {
                return Ok(self.answered(state, input, answer, &principal, &sink).await);
            }
            // the conversation so far is left as it was, so the user can simply try again
            TurnStart::Refuse(reason) => return Ok(self.refuse(state, reason, &sink)),
        };
        if let Err(reason) = self.check_attachments(&opts) {
            return Ok(self.refuse(state, format!("blocked by a guardrail: {reason}"), &sink));
        }
        self.select_tools(&mut state, &input);
        self.recall_context(&mut state, &input, &opts).await;
        state
            .messages
            .push(Message::user(input).with_attachments(opts.attachments.iter().cloned()));
        state.output = None;
        state.status = RunStatus::Running;
        state.turn_start = state.steps.len();
        state.consecutive_failed_steps = 0;
        state.empty_replies = 0;
        emit(
            &sink,
            AgentEvent::RunStarted {
                run_id: state.run_id.clone(),
                traceparent: opts
                    .metadata
                    .get("traceparent")
                    .and_then(|v| v.as_str())
                    .map(String::from),
            },
        );
        Ok(self.drive(state, &opts, &sink).await)
    }

    async fn resume_inner(
        &self,
        mut state: RunState,
        decisions: Vec<(String, Decision)>,
        opts: RunOptions,
        sink: Sink,
    ) -> Result<RunReport> {
        let Some(flight) = state
            .in_flight
            .as_mut()
            .filter(|_| state.status == RunStatus::WaitingApproval)
        else {
            return Err(AgentError::State(
                "this run is not waiting for approval".into(),
            ));
        };
        for (call_id, decision) in decisions {
            let Some(planned) = flight.calls.iter_mut().find(|c| {
                c.call.id == call_id && matches!(c.disposition, Disposition::NeedsApproval { .. })
            }) else {
                return Err(AgentError::State(format!(
                    "`{call_id}` is not awaiting approval"
                )));
            };
            planned.disposition = match &decision {
                Decision::Approve => Disposition::Ready,
                Decision::ApproveWith { arguments } => Disposition::ApprovedWith {
                    arguments: arguments.clone(),
                },
                Decision::Deny { reason } => Disposition::Denied {
                    reason: reason.clone(),
                },
            };
            emit(&sink, AgentEvent::ApprovalDecided { call_id, decision });
        }
        Ok(self.drive(state, &opts, &sink).await)
    }

    async fn continue_inner(
        &self,
        mut state: RunState,
        opts: RunOptions,
        sink: Sink,
    ) -> Result<RunReport> {
        match &state.status {
            RunStatus::Completed => {
                return Err(AgentError::State(
                    "the run is already complete; use `reply` to continue the conversation".into(),
                ));
            }
            RunStatus::WaitingApproval => {
                return Err(AgentError::State(
                    "the run is waiting for approval; use `resume`".into(),
                ));
            }
            RunStatus::Cancelled => return Err(AgentError::State("the run was cancelled".into())),
            RunStatus::LimitReached {
                limit: Limit::Steps,
            } => state.turn_start = state.steps.len(),
            _ => {}
        }
        state.status = RunStatus::Running;
        state.consecutive_failed_steps = 0;
        state.empty_replies = 0;
        Ok(self.drive(state, &opts, &sink).await)
    }

    /// Runs `text` through the guards for one checkpoint. `Ok` carries the (possibly rewritten) text.
    async fn run_guards<'a, F>(
        &'a self,
        text: &str,
        principal: &Principal,
        run_id: &str,
        check: F,
    ) -> std::result::Result<String, String>
    where
        F: for<'g> Fn(
            &'g dyn Guard,
            &'g str,
            &'g GuardContext<'g>,
        ) -> futures_util::future::BoxFuture<'g, GuardVerdict>,
    {
        let ctx = GuardContext {
            agent: &self.config.name,
            run_id,
            principal,
        };
        let mut current = text.to_string();
        for g in self.guards.iter() {
            match check(g.as_ref(), &current, &ctx).await {
                GuardVerdict::Allow => {}
                GuardVerdict::Rewrite(t) => current = t,
                GuardVerdict::Block(reason) => return Err(reason),
            }
        }
        Ok(current)
    }

    fn hook_ctx<'a>(
        &'a self,
        run_id: &'a str,
        principal: &'a Principal,
        step: Option<usize>,
        opts: &'a RunOptions,
    ) -> HookContext<'a> {
        HookContext {
            agent: &self.config.name,
            run_id,
            principal,
            step,
            metadata: &opts.metadata,
            extensions: &opts.extensions,
        }
    }

    /// `before_agent` hooks, then the input guards.
    async fn start_turn(
        &self,
        mut input: String,
        principal: &Principal,
        run_id: &str,
        opts: &RunOptions,
    ) -> TurnStart {
        let ctx = self.hook_ctx(run_id, principal, None, opts);
        for h in self.hooks.iter() {
            match h.before_agent(&mut input, &ctx).await {
                HookAction::Continue => {}
                HookAction::Replace(answer) => return TurnStart::Answer(input, answer),
                HookAction::Abort(reason) => {
                    return TurnStart::Refuse(format!("stopped by a hook: {reason}"));
                }
            }
        }
        match self.guard_input(input, principal, run_id).await {
            Ok(t) => TurnStart::Go(t),
            Err(reason) => TurnStart::Refuse(format!("blocked by a guardrail: {reason}")),
        }
    }

    /// Finishes a turn a `before_agent` hook answered without the model. The answer still passes the output guards.
    async fn answered(
        &self,
        mut state: RunState,
        input: String,
        answer: String,
        principal: &Principal,
        sink: &Sink,
    ) -> RunReport {
        emit(
            sink,
            AgentEvent::RunStarted {
                run_id: state.run_id.clone(),
                traceparent: None,
            },
        );
        state.messages.push(Message::user(input));
        match self.guard_output(answer, principal, &state.run_id).await {
            Ok(text) => {
                state.messages.push(Message::assistant(text.clone()));
                state.output = Some(text);
                state.status = RunStatus::Completed;
            }
            Err(reason) => {
                state.output = None;
                state.status = RunStatus::Failed {
                    reason: format!("the answer was blocked by a guardrail: {reason}"),
                };
            }
        }
        self.checkpoint(&state).await;
        emit(
            sink,
            AgentEvent::RunFinished {
                run_id: state.run_id.clone(),
                status: state.status.clone(),
                output: state.output.clone(),
            },
        );
        self.report(state)
    }

    async fn guard_input(
        &self,
        text: String,
        principal: &Principal,
        run_id: &str,
    ) -> std::result::Result<String, String> {
        if self.guards.is_empty() {
            return Ok(text);
        }
        self.run_guards(&text, principal, run_id, |g, t, c| g.check_input(t, c))
            .await
    }

    async fn guard_output(
        &self,
        text: String,
        principal: &Principal,
        run_id: &str,
    ) -> std::result::Result<String, String> {
        if self.guards.is_empty() {
            return Ok(text);
        }
        self.run_guards(&text, principal, run_id, |g, t, c| g.check_output(t, c))
            .await
    }

    /// Finishes a run that never started because its input was refused.
    /// Attachments come from callers and are untrusted: enforce the agent's policy before any model sees them.
    fn check_attachments(&self, opts: &RunOptions) -> std::result::Result<(), String> {
        for a in &opts.attachments {
            a.check(&self.config.attachment_policy)
                .map_err(|e| format!("the attachment was refused: {e}"))?;
        }
        Ok(())
    }

    fn refuse(&self, mut state: RunState, reason: String, sink: &Sink) -> RunReport {
        emit(
            sink,
            AgentEvent::RunStarted {
                run_id: state.run_id.clone(),
                traceparent: None,
            },
        );
        state.status = RunStatus::Failed { reason };
        emit(
            sink,
            AgentEvent::RunFinished {
                run_id: state.run_id.clone(),
                status: state.status.clone(),
                output: None,
            },
        );
        self.report(state)
    }

    /// Asks the context provider, if any, for what to add to this turn's system prompt.
    async fn recall_context(&self, state: &mut RunState, input: &str, opts: &RunOptions) {
        state.recalled = None;
        let Some(provider) = &self.provider else {
            return;
        };
        let principal = opts
            .principal
            .clone()
            .unwrap_or_else(|| self.principal.clone());
        match provider.provide(input, &principal, &state.run_id).await {
            Ok(text) => state.recalled = text,
            Err(e) => tracing::warn!(error = %e, "context provider failed; continuing without"),
        }
    }

    /// Chooses the tools offered for this turn: the selector's pick (or all, capped), plus any already in use.
    fn select_tools(&self, state: &mut RunState, task: &str) {
        let mut names = match &self.selector {
            Some((selector, limit)) => self.tools.select(selector.as_ref(), task, *limit),
            None => {
                let mut all: Vec<String> = self.tools.list().into_iter().map(|s| s.name).collect();
                all.truncate(self.config.max_tools);
                all
            }
        };
        for earlier in &state.active_tools {
            if !names.contains(earlier) && self.tools.is_enabled(earlier) {
                names.push(earlier.clone());
            }
        }
        state.active_tools = names;
    }

    fn report(&self, state: RunState) -> RunReport {
        let pending_approvals = state
            .awaiting_approval()
            .into_iter()
            .map(|p| ApprovalRequest {
                call_id: p.call.id.clone(),
                tool: p.call.name.clone(),
                arguments: p.call.arguments.clone(),
                reason: match &p.disposition {
                    Disposition::NeedsApproval { reason } => reason.clone(),
                    _ => String::new(),
                },
                risk: self
                    .tools
                    .spec(&p.call.name)
                    .map(|s| s.risk)
                    .unwrap_or_default(),
            })
            .collect();
        RunReport {
            run_id: state.run_id.clone(),
            status: state.status.clone(),
            output: state.output.clone(),
            pending_approvals,
            usage: state.usage,
            steps: state.steps.len(),
            state,
        }
    }

    async fn drive(&self, mut state: RunState, opts: &RunOptions, sink: &Sink) -> RunReport {
        sink.set_run(&state.run_id);
        let span =
            tracing::info_span!("agent.run", agent = %self.config.name, run_id = %state.run_id);
        // a cancel requested through the shared store (by another instance) reaches this run within ~0.5 s
        let _watch = self
            .store
            .clone()
            .map(|store| CancelWatch::start(store, state.run_id.clone(), opts.control.clone()));
        async {
            // saved up front, so the run is visible (and cancellable) from any instance sharing the store as soon as it starts
            self.checkpoint(&state).await;
            loop {
                if opts.control.is_cancelled() {
                    state.status = RunStatus::Cancelled;
                    break;
                }
                if opts.control.is_paused() {
                    state.status = RunStatus::Paused;
                    break;
                }
                let outcome = self.step_inner(&mut state, opts, sink).await;
                if outcome == StepOutcome::Stopped {
                    break;
                }
                self.checkpoint(&state).await;
            }
            self.checkpoint(&state).await;
            tracing::info!(status = ?state.status, steps = state.steps.len(), tokens = state.usage.total_tokens, "run stopped");
            emit(sink, AgentEvent::RunFinished { run_id: state.run_id.clone(), status: state.status.clone(), output: state.output.clone() });
            self.report(state)
        }
        .instrument(span)
        .await
    }

    /// Branches a copy of `state` from just before `step` under a new run id and runs it forward.
    /// The original is untouched, so the same past can be replayed again and again (with a different
    /// model, tools, prompt or temperature on this agent) and the outcomes compared.
    pub async fn replay_from(
        &self,
        state: &RunState,
        step: usize,
        opts: RunOptions,
    ) -> Result<RunReport> {
        let fork = state.fork_at(step, new_run_id())?;
        self.continue_run(fork, opts).await
    }

    /// Saves the state if a run store is configured.
    pub(crate) async fn checkpoint(&self, state: &RunState) {
        if let Some(store) = &self.store
            && let Err(e) = store.save(state).await
        {
            tracing::error!(run_id = %state.run_id, error = %e, "could not save the run");
        }
    }

    /// Asks the process running `run_id` — possibly another instance sharing this agent's run store — to cancel it.
    /// Returns `Ok(false)` when the run store cannot carry the request (it has no cancel support), and an error when the agent
    /// has no run store at all. The request takes effect within about half a second.
    pub async fn request_cancel(&self, run_id: &str) -> Result<bool> {
        match &self.store {
            Some(store) => store.request_cancel(run_id).await,
            None => Err(AgentError::Config(
                "this agent has no run store, so a cancel can only reach runs in this process"
                    .into(),
            )),
        }
    }

    /// A saved run by id, ready for [`resume`](Self::resume), [`continue_run`](Self::continue_run)
    /// or [`reply`](Self::reply). A run that was saved while a step was in progress carries on from
    /// that step; its tool calls may run again, so tools should be idempotent or guarded by approval.
    pub async fn load_run(&self, run_id: &str) -> Result<Option<RunState>> {
        match &self.store {
            Some(s) => s.load(run_id).await,
            None => Err(AgentError::Config("no run store is configured".into())),
        }
    }

    /// Saved runs that are waiting for a person's decision.
    pub async fn runs_awaiting_approval(&self) -> Result<Vec<RunState>> {
        let Some(store) = &self.store else {
            return Err(AgentError::Config("no run store is configured".into()));
        };
        let mut out = vec![];
        for id in store.list().await? {
            if let Some(s) = store.load(&id).await?
                && s.status == RunStatus::WaitingApproval
            {
                out.push(s);
            }
        }
        Ok(out)
    }

    fn limit_reached(&self, state: &RunState) -> Option<Limit> {
        if state.steps.len() - state.turn_start.min(state.steps.len()) >= self.config.max_steps {
            return Some(Limit::Steps);
        }
        if self
            .config
            .max_total_tokens
            .is_some_and(|m| state.usage.total_tokens >= m)
        {
            return Some(Limit::Tokens);
        }
        if self.config.max_cost.is_some_and(|m| state.cost >= m) {
            return Some(Limit::Cost);
        }
        None
    }

    async fn step_inner(
        &self,
        state: &mut RunState,
        opts: &RunOptions,
        sink: &Sink,
    ) -> StepOutcome {
        state.status = RunStatus::Running;

        // a step whose model reply is in but whose tool results are not
        if state.in_flight.is_some() {
            return self.complete_in_flight(state, opts, sink).await;
        }

        if let Some(limit) = self.limit_reached(state) {
            state.status = RunStatus::LimitReached { limit };
            return StepOutcome::Stopped;
        }

        let index = state.steps.len();
        let span = tracing::info_span!("agent.step", step = index);
        async {
            emit(sink, AgentEvent::StepStarted { step: index });
            if let Err(e) = self.compact_if_needed(state).await {
                tracing::warn!(error = %e, "summarising the conversation failed; continuing without");
            }
            let reply = match self.call_model(state, opts, sink, index).await {
                Ok(r) => r,
                Err(ModelFailure::Cancelled) => {
                    state.status = RunStatus::Cancelled;
                    return StepOutcome::Stopped;
                }
                Err(ModelFailure::Failed(reason)) => {
                    state.status = RunStatus::Failed { reason };
                    return StepOutcome::Stopped;
                }
            };

            let messages_before = state.messages.len();
            state.usage.add(reply.usage);

            // keep the provider's id when it is usable (some providers check that replayed turns are unchanged);
            // otherwise assign our own, since providers differ and some reuse or omit ids
            let mut used: HashSet<String> = state
                .messages
                .iter()
                .flat_map(|m| m.tool_calls.iter().map(|c| c.id.clone()))
                .collect();
            let calls: Vec<ToolCall> = reply
                .tool_calls
                .into_iter()
                .map(|c| {
                    let arguments = if c.arguments.is_null() {
                        json!({})
                    } else {
                        c.arguments
                    };
                    let id = if usable_call_id(&c.id) && used.insert(c.id.clone()) {
                        c.id
                    } else {
                        loop {
                            state.next_call_seq += 1;
                            let id = format!("call_{}", state.next_call_seq);
                            if used.insert(id.clone()) {
                                break id;
                            }
                        }
                    };
                    let call = ToolCall::new(id, c.name, arguments);
                    // provider data (such as a thought signature) must travel with the call
                    match c.meta {
                        Some(meta) => call.with_meta(meta),
                        None => call,
                    }
                })
                .collect();
            emit(
                sink,
                AgentEvent::ModelReplied {
                    step: index,
                    text: reply.text.clone(),
                    tool_calls: calls.iter().map(|c| c.name.clone()).collect(),
                    usage: reply.usage,
                },
            );

            let mut record = StepRecord {
                index,
                messages_before,
                text: reply.text.clone(),
                calls: vec![],
                usage: reply.usage,
            };

            if calls.is_empty() {
                if reply.text.trim().is_empty() {
                    state.steps.push(record);
                    state.empty_replies += 1;
                    if state.empty_replies > 1 {
                        state.status = RunStatus::Failed {
                            reason: "the model returned empty replies".into(),
                        };
                        return StepOutcome::Stopped;
                    }
                    state.messages.push(Message::user(
                        "Your reply was empty. Please answer, or call a tool if you need one.",
                    ));
                    return StepOutcome::Continue;
                }
                let principal = opts.principal.clone().unwrap_or_else(|| self.principal.clone());
                let mut text = reply.text;
                let hctx = self.hook_ctx(&state.run_id, &principal, None, opts);
                for h in self.hooks.iter() {
                    match h.after_agent(&text, &hctx).await {
                        HookAction::Continue => {}
                        HookAction::Replace(t) => text = t,
                        HookAction::Abort(reason) => {
                            state.steps.push(record);
                            state.status = RunStatus::Failed { reason: format!("stopped by a hook: {reason}") };
                            return StepOutcome::Stopped;
                        }
                    }
                }
                let text = match self.guard_output(text, &principal, &state.run_id).await {
                    Ok(t) => t,
                    Err(reason) => {
                        state.steps.push(record);
                        state.status = RunStatus::Failed { reason: format!("the answer was blocked by a guardrail: {reason}") };
                        return StepOutcome::Stopped;
                    }
                };
                state
                    .messages
                    .push(Message::assistant(text.clone()).with_reasoning(reply.reasoning).with_provider_data(reply.provider_data));
                state.steps.push(record);
                state.output = Some(text);
                state.status = RunStatus::Completed;
                return StepOutcome::Stopped;
            }

            state.messages.push(
                Message::assistant_tool_calls(reply.text, calls.clone())
                    .with_reasoning(reply.reasoning)
                    .with_provider_data(reply.provider_data),
            );
            let mut planned = self.plan_calls(state, calls);
            record.calls = planned
                .iter()
                .map(|p| CallRecord {
                    id: p.call.id.clone(),
                    name: p.call.name.clone(),
                    arguments: p.call.arguments.clone(),
                    outcome: CallOutcome::Pending,
                    duration_ms: 0,
                    attempts: 0,
                })
                .collect();
            state.steps.push(record);

            // approvals: ask inline if we can, otherwise stop and wait
            let needs_approval = planned
                .iter()
                .any(|p| matches!(p.disposition, Disposition::NeedsApproval { .. }));
            if let (true, Some(approver)) = (needs_approval, &self.approver) {
                self.ask_approver(approver.as_ref(), &mut planned, sink)
                    .await;
            }
            state.in_flight = Some(InFlight {
                step: index,
                calls: planned,
            });
            self.complete_in_flight(state, opts, sink).await
        }
        .instrument(span)
        .await
    }

    /// Decides what may be done with each requested call before anything runs.
    fn plan_calls(&self, state: &mut RunState, calls: Vec<ToolCall>) -> Vec<PlannedCall> {
        let mut allowed = self.config.max_tool_calls.saturating_sub(state.tool_calls);
        calls
            .into_iter()
            .enumerate()
            .map(|(i, call)| {
                let sig = call_signature(&call.name, &call.arguments);
                let repeats = state.call_counts.get(&sig).copied().unwrap_or(0);
                let disposition = if i >= self.config.max_calls_per_step {
                    Disposition::Skipped { reason: format!("Not run: at most {} tool calls are allowed per step. Make the remaining calls in a later step.", self.config.max_calls_per_step) }
                } else if allowed == 0 {
                    Disposition::Skipped { reason: "Not run: the tool call limit for this run has been reached. Give your final answer with what you have.".into() }
                } else if repeats >= self.config.max_identical_calls {
                    Disposition::Skipped { reason: format!("Not run: you already made this exact call {repeats} times. Repeating it will not give a different result; try another approach or give your final answer.") }
                } else {
                    match self.tools.spec(&call.name) {
                        None => Disposition::Ready, // the registry reports the unknown tool in terms the model can act on
                        Some(spec) => match self.policy.evaluate(&spec, &call.arguments) {
                            Verdict::Allow => Disposition::Ready,
                            Verdict::RequireApproval(reason) => Disposition::NeedsApproval { reason },
                            Verdict::Deny(reason) => Disposition::Denied { reason },
                        },
                    }
                };
                if !matches!(disposition, Disposition::Skipped { .. }) {
                    *state.call_counts.entry(sig).or_insert(0) += 1;
                    allowed = allowed.saturating_sub(1);
                }
                PlannedCall { call, disposition }
            })
            .collect()
    }

    async fn ask_approver(
        &self,
        approver: &dyn Approver,
        planned: &mut [PlannedCall],
        sink: &Sink,
    ) {
        let requests: Vec<(usize, ApprovalRequest)> = planned
            .iter()
            .enumerate()
            .filter_map(|(i, p)| match &p.disposition {
                Disposition::NeedsApproval { reason } => Some((
                    i,
                    ApprovalRequest {
                        call_id: p.call.id.clone(),
                        tool: p.call.name.clone(),
                        arguments: p.call.arguments.clone(),
                        reason: reason.clone(),
                        risk: self
                            .tools
                            .spec(&p.call.name)
                            .map(|s| s.risk)
                            .unwrap_or_default(),
                    },
                )),
                _ => None,
            })
            .collect();
        emit(
            sink,
            AgentEvent::ApprovalRequired {
                requests: requests.iter().map(|(_, r)| r.clone()).collect(),
            },
        );
        let decisions = join_all(requests.iter().map(|(_, r)| approver.decide(r))).await;
        for ((i, request), decision) in requests.into_iter().zip(decisions) {
            planned[i].disposition = match &decision {
                Decision::Approve => Disposition::Ready,
                Decision::ApproveWith { arguments } => Disposition::ApprovedWith {
                    arguments: arguments.clone(),
                },
                Decision::Deny { reason } => Disposition::Denied {
                    reason: reason.clone(),
                },
            };
            emit(
                sink,
                AgentEvent::ApprovalDecided {
                    call_id: request.call_id,
                    decision,
                },
            );
        }
    }

    /// Finishes the step in progress: waits for approvals, runs the allowed calls, records results.
    async fn complete_in_flight(
        &self,
        state: &mut RunState,
        opts: &RunOptions,
        sink: &Sink,
    ) -> StepOutcome {
        let Some(flight) = state.in_flight.clone() else {
            return StepOutcome::Continue;
        };
        if flight
            .calls
            .iter()
            .any(|c| matches!(c.disposition, Disposition::NeedsApproval { .. }))
        {
            let requests = self.report(state.clone()).pending_approvals;
            emit(sink, AgentEvent::ApprovalRequired { requests });
            state.status = RunStatus::WaitingApproval;
            return StepOutcome::Stopped;
        }

        let principal = opts
            .principal
            .clone()
            .unwrap_or_else(|| self.principal.clone());
        let permits = Arc::new(Semaphore::new(if self.config.parallel_tools {
            self.config.tool_concurrency.max(1)
        } else {
            1
        }));
        let step = flight.step;
        let run_id = state.run_id.clone();
        let abort: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        let abort = &abort;
        let executions = flight.calls.iter().map(|planned| {
            let (permits, principal, run_id) = (permits.clone(), principal.clone(), run_id.clone());
            async move {
                let call = &planned.call;
                let arguments = match &planned.disposition {
                    Disposition::ApprovedWith { arguments } => arguments.clone(),
                    _ => call.arguments.clone(),
                };
                match &planned.disposition {
                    Disposition::Denied { reason } => {
                        return (
                            CallOutcome::Denied {
                                reason: reason.clone(),
                            },
                            0u64,
                            0u32,
                            0.0,
                            SpendTotals::default(),
                        );
                    }
                    Disposition::Skipped { reason } => {
                        return (
                            CallOutcome::Skipped {
                                reason: reason.clone(),
                            },
                            0,
                            0,
                            0.0,
                            SpendTotals::default(),
                        );
                    }
                    _ => {}
                }
                let mut arguments = arguments;
                let mut replaced = None;
                let hctx = self.hook_ctx(&run_id, &principal, Some(step), opts);
                for h in self.hooks.iter() {
                    match h.before_tool(&call.name, &mut arguments, &hctx).await {
                        HookAction::Continue => {}
                        HookAction::Replace(text) => {
                            replaced = Some(text);
                            break;
                        }
                        HookAction::Abort(reason) => {
                            *abort.lock().unwrap_or_else(|e| e.into_inner()) = Some(format!("stopped by a hook: {reason}"));
                            return (CallOutcome::Denied { reason }, 0u64, 0u32, 0.0, SpendTotals::default());
                        }
                    }
                }
                if replaced.is_none() && !self.guards.is_empty() {
                    let gctx = GuardContext { agent: &self.config.name, run_id: &run_id, principal: &principal };
                    for g in self.guards.iter() {
                        if let GuardVerdict::Block(reason) = g.check_tool_call(&call.name, &arguments, &gctx).await {
                            return (CallOutcome::Denied { reason }, 0u64, 0u32, 0.0, SpendTotals::default());
                        }
                    }
                }
                let _permit = permits.acquire().await.ok();
                emit(
                    sink,
                    AgentEvent::ToolCallStarted {
                        step,
                        call_id: call.id.clone(),
                        tool: call.name.clone(),
                        arguments: arguments.clone(),
                    },
                );
                let mut metadata = opts.metadata.clone();
                metadata.insert("run_id".into(), json!(run_id));
                let ctx = ToolContext::new(call.id.clone())
                    .with_cancel(opts.control.cancel.clone())
                    .with_principal(principal.clone())
                    .with_metadata(metadata)
                    .with_extensions(opts.extensions.clone());
                let spend = ctx.spend.clone();
                let started = Instant::now();
                let result = match replaced {
                    Some(text) => Ok(ToolRun {
                        output: ToolOutput::text(text.clone()),
                        text,
                        truncated: false,
                        attempts: 0,
                        elapsed: Duration::ZERO,
                        cost: 0.0,
                    }),
                    None => self.execute_with_recovery(&call.name, arguments.clone(), &ctx, step, sink, abort).await,
                };
                let ms = started.elapsed().as_millis() as u64;
                let (mut outcome, attempts, cost) = match result {
                    Ok(run) => {
                        let output = if run.text.is_empty() { "(no output)".to_string() } else { run.text.clone() };
                        (CallOutcome::Ok { output }, run.attempts, run.cost)
                    }
                    Err(e) => (CallOutcome::Error { message: tool_error_text(&e) }, 1, 0.0),
                };
                for h in self.hooks.iter() {
                    match h.after_tool(&call.name, &arguments, &outcome, &hctx).await {
                        HookAction::Continue => {}
                        HookAction::Replace(output) => outcome = CallOutcome::Ok { output },
                        HookAction::Abort(reason) => {
                            *abort.lock().unwrap_or_else(|e| e.into_inner()) = Some(format!("stopped by a hook: {reason}"));
                            break;
                        }
                    }
                }
                if let CallOutcome::Ok { output } = &mut outcome {
                    let gctx = GuardContext { agent: &self.config.name, run_id: &run_id, principal: &ctx.principal };
                    for g in self.guards.iter() {
                        match g.check_tool_output(&call.name, output, &gctx).await {
                            GuardVerdict::Allow => {}
                            GuardVerdict::Rewrite(t) => *output = t,
                            GuardVerdict::Block(reason) => {
                                outcome = CallOutcome::Error { message: format!("Error: the result of this tool was withheld by a security policy ({reason}).") };
                                break;
                            }
                        }
                    }
                }
                emit(
                    sink,
                    AgentEvent::ToolCallFinished {
                        step,
                        call_id: call.id.clone(),
                        tool: call.name.clone(),
                        outcome: outcome.clone(),
                        duration_ms: ms,
                        cost,
                    },
                );
                // what the tool spent for us (a delegated agent's tokens and costs), counted even when it failed
                (outcome, ms, attempts, cost, spend.totals())
            }
        });
        let results = join_all(executions).await;
        let aborted = abort.lock().unwrap_or_else(|e| e.into_inner()).take();

        // results go back to the model in the order it asked
        let mut executed = 0;
        for (planned, (outcome, ms, attempts, cost, spent)) in flight.calls.iter().zip(&results) {
            let long_running = self
                .tools
                .spec(&planned.call.name)
                .is_some_and(|s| s.long_running);
            let text = match outcome {
                CallOutcome::Ok { output } if long_running => {
                    state.pending_tools.push(PendingTool {
                        call_id: planned.call.id.clone(),
                        tool: planned.call.name.clone(),
                        arguments: planned.call.arguments.clone(),
                        interim: output.clone(),
                        started_ms: now_ms(),
                    });
                    format!(
                        "{output}\n\n(This has started and is still running. Its final result will arrive in a later message; until then tell the user it is in progress and do not call it again.)"
                    )
                }
                CallOutcome::Ok { output } => output.clone(),
                CallOutcome::Error { message } => message.clone(),
                CallOutcome::Denied { reason } => format!(
                    "Denied: {reason}. Do not repeat this call; choose another approach or explain the limitation."
                ),
                CallOutcome::Skipped { reason } => reason.clone(),
                CallOutcome::Pending => String::new(),
            };
            state
                .messages
                .push(Message::tool_result(planned.call.id.clone(), text));
            if matches!(outcome, CallOutcome::Ok { .. } | CallOutcome::Error { .. }) {
                executed += 1;
            }
            state.cost += cost + spent.cost;
            state.usage.add(spent.usage);
            if let Some(rec) = state
                .steps
                .get_mut(step)
                .and_then(|s| s.calls.iter_mut().find(|c| c.id == planned.call.id))
            {
                rec.outcome = outcome.clone();
                rec.duration_ms = *ms;
                rec.attempts = *attempts;
            }
        }
        state.tool_calls += executed;
        state.in_flight = None;

        if opts.control.is_cancelled() {
            state.status = RunStatus::Cancelled;
            return StepOutcome::Stopped;
        }
        if let Some(reason) = aborted {
            state.status = RunStatus::Failed { reason };
            return StepOutcome::Stopped;
        }

        // all calls failed: the model gets another chance to adapt, but not forever
        if !results.is_empty() && results.iter().all(|(o, ..)| o.is_failure()) {
            state.consecutive_failed_steps += 1;
            if state.consecutive_failed_steps >= self.config.max_consecutive_tool_errors {
                let last = results
                    .iter()
                    .rev()
                    .find_map(|(o, ..)| match o {
                        CallOutcome::Error { message }
                        | CallOutcome::Denied { reason: message }
                        | CallOutcome::Skipped { reason: message } => Some(message.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                state.status = RunStatus::Failed {
                    reason: format!(
                        "the last {} steps ended in failed tool calls; the latest was: {last}",
                        state.consecutive_failed_steps
                    ),
                };
                return StepOutcome::Stopped;
            }
        } else {
            state.consecutive_failed_steps = 0;
        }
        StepOutcome::Continue
    }

    /// Waits until the model limit grants a call.
    async fn wait_for_model_call(
        &self,
        limit: &ModelLimit,
        cancel: &CancelToken,
    ) -> std::result::Result<(), ModelFailure> {
        let patience = self.config.model_timeout.unwrap_or(Duration::from_secs(60));
        let started = tokio::time::Instant::now();
        loop {
            match ruxiq_tools::limit::acquire_or_grant(
                limit.backend.as_ref(),
                &limit.key,
                limit.limit,
            )
            .await
            {
                ruxiq_tools::Admission::Granted => return Ok(()),
                ruxiq_tools::Admission::Wait(wait) => {
                    if started.elapsed() + wait > patience {
                        return Err(ModelFailure::Failed(format!(
                            "model rate limit `{}`: no call available within {} seconds",
                            limit.key.trim_start_matches("model:"),
                            patience.as_secs()
                        )));
                    }
                    tokio::select! {
                        biased;
                        _ = cancel.cancelled() => return Err(ModelFailure::Cancelled),
                        _ = tokio::time::sleep(wait) => {}
                    }
                }
            }
        }
    }

    async fn call_model(
        &self,
        state: &RunState,
        opts: &RunOptions,
        sink: &Sink,
        step: usize,
    ) -> std::result::Result<ModelReply, ModelFailure> {
        // on the last allowed step, or once the tool budget is spent, withhold tools so the model has to answer
        let in_turn = state.steps.len() - state.turn_start.min(state.steps.len());
        let last_step = in_turn + 1 >= self.config.max_steps;
        let out_of_tools = state.tool_calls >= self.config.max_tool_calls;
        let tools = if last_step || out_of_tools {
            vec![]
        } else {
            self.tools.definitions(&state.active_tools)
        };

        let instructions = match &opts.vars {
            Some(vars) => render_instructions(&self.config.system_prompt, vars)
                .map_err(ModelFailure::Failed)?,
            None => self.config.system_prompt.clone(),
        };
        let base = match &state.recalled {
            Some(r) => format!("{instructions}\n\n{r}"),
            None => instructions,
        };
        let (system, visible) = match &state.summary {
            Some(sum) => (
                format!(
                    "{base}\n\nSummary of the earlier conversation:\n{}",
                    sum.text
                ),
                &state.messages[sum.covers.min(state.messages.len())..],
            ),
            None => (base, &state.messages[..]),
        };
        let history = match self.config.context_tokens {
            Some(max) => {
                let fixed = self.context.fixed_tokens(&system, &tools);
                let reserve = self.config.reserve_tokens;
                let budget = max.saturating_sub(fixed + reserve);
                let history = self.context.fit(visible, budget);
                // `fit` never drops the newest user turn; if that alone is too big, a model would silently cut it
                // (Ollama does) or reject it, so stop here with the numbers instead
                let used = self.context.count_messages(&history);
                if used > budget {
                    return Err(ModelFailure::Failed(format!(
                        "the input does not fit the context window: the newest turn needs about {used} tokens, but \
                         only {budget} of the {max} are left after the instructions and tools ({fixed}) and the \
                         {reserve} kept for the reply"
                    )));
                }
                history
            }
            None => visible.to_vec(),
        };
        let mut request = ModelRequest {
            system,
            messages: history,
            tools,
        };
        let principal = opts
            .principal
            .clone()
            .unwrap_or_else(|| self.principal.clone());
        let hctx = self.hook_ctx(&state.run_id, &principal, Some(step), opts);
        for h in self.hooks.iter() {
            match h.before_model(&mut request, &hctx).await {
                HookAction::Continue => {}
                HookAction::Replace(r) => return Ok(ModelReply::from(r)),
                HookAction::Abort(reason) => {
                    return Err(ModelFailure::Failed(format!("stopped by a hook: {reason}")));
                }
            }
        }
        let mut reply = self.invoke_model(request, opts, sink, step).await?;
        if !self.hooks.is_empty() {
            let mut response = ModelResponse {
                text: reply.text.clone(),
                tool_calls: reply.tool_calls.clone(),
                usage: reply.usage,
            };
            let mut changed = false;
            for h in self.hooks.iter() {
                match h.after_model(&response, &hctx).await {
                    HookAction::Continue => {}
                    HookAction::Replace(r) => {
                        response = r;
                        changed = true;
                    }
                    HookAction::Abort(reason) => {
                        return Err(ModelFailure::Failed(format!("stopped by a hook: {reason}")));
                    }
                }
            }
            if changed {
                // reasoning and provider data belong to the reply that was replaced
                let usage = reply.usage;
                reply = ModelReply::from(response);
                reply.usage = usage;
            }
        }
        Ok(reply)
    }

    /// One call to the model, streaming or not.
    async fn invoke_model(
        &self,
        request: ModelRequest,
        opts: &RunOptions,
        sink: &Sink,
        step: usize,
    ) -> std::result::Result<ModelReply, ModelFailure> {
        let ModelRequest {
            system,
            messages: history,
            tools,
        } = request;
        // The agent applies `model_timeout` and `model_retries` itself (below), so every model, built in or your
        // own, gets the same deadline and retries; the provider makes a single attempt.
        let mut pc = PromptConfig::builder()
            .system_prompt(system)
            .max_retries(0)
            .no_timeout();
        if let Some(t) = self.config.temperature {
            pc = pc.temperature(t);
        }
        if let Some(n) = self.config.max_output_tokens {
            pc = pc.max_tokens(n);
        }
        if let Some(t) = self.config.thinking {
            pc = pc.thinking(t);
        }
        let prompt = Prompt::new("", pc.build())
            .with_history(history)
            .with_tools(tools);
        let cancel = &opts.control.cancel;
        if let Some(limit) = &self.model_limit {
            self.wait_for_model_call(limit, cancel).await?;
        }

        if self.config.stream {
            let mut stream = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(ModelFailure::Cancelled),
                s = with_retry(self.config.model_timeout, self.config.model_retries, || self.llm.stream(prompt.clone())) =>
                    s.map_err(|e| ModelFailure::Failed(format!("model error: {e}")))?,
            };
            let mut reply = ModelReply {
                text: String::new(),
                tool_calls: vec![],
                usage: TokenUsage::default(),
                reasoning: vec![],
                provider_data: None,
            };
            loop {
                let chunk = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Err(ModelFailure::Cancelled),
                    c = stream.next() => c,
                };
                let Some(chunk) = chunk else { break };
                let chunk =
                    chunk.map_err(|e| ModelFailure::Failed(format!("model stream error: {e}")))?;
                if !chunk.delta.is_empty() {
                    reply.text.push_str(&chunk.delta);
                    emit(
                        sink,
                        AgentEvent::TextDelta {
                            step,
                            delta: chunk.delta,
                        },
                    );
                }
                if !chunk.reasoning_delta.is_empty() {
                    emit(
                        sink,
                        AgentEvent::ReasoningDelta {
                            step,
                            delta: chunk.reasoning_delta,
                        },
                    );
                }
                reply.tool_calls.extend(chunk.tool_calls);
                reply.reasoning.extend(chunk.reasoning);
                if chunk.provider_data.is_some() {
                    reply.provider_data = chunk.provider_data;
                }
                if let Some(u) = chunk.usage {
                    reply.usage = u;
                }
            }
            return Ok(reply);
        }

        let response = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(ModelFailure::Cancelled),
            r = with_retry(self.config.model_timeout, self.config.model_retries, || self.llm.run(prompt.clone())) =>
                r.map_err(|e| ModelFailure::Failed(format!("model error: {e}")))?,
        };
        Ok(ModelReply {
            text: response.text,
            tool_calls: response.tool_calls,
            usage: response.usage,
            reasoning: response.reasoning,
            provider_data: response.provider_data,
        })
    }
}

#[allow(dead_code)]
fn _assert_send_sync() {
    fn is<T: Send + Sync>() {}
    is::<Agent>();
    is::<RunReport>();
    let _ = Duration::ZERO;
    let _: HashMap<String, usize> = HashMap::new();
}

/// Polls the run store for a cancel request while a run is executing.
struct CancelWatch(tokio::task::JoinHandle<()>, Arc<dyn RunStore>, String);

impl CancelWatch {
    fn start(store: Arc<dyn RunStore>, run_id: String, control: RunControl) -> Self {
        let (s, id) = (store.clone(), run_id.clone());
        let task = tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                match s.take_cancel_request(&id).await {
                    Ok(true) => {
                        control.cancel();
                        return;
                    }
                    Ok(false) => {}
                    Err(e) => {
                        tracing::warn!(run_id = %id, error = %e, "could not check for a cancel request")
                    }
                }
            }
        });
        Self(task, store, run_id)
    }
}

impl Drop for CancelWatch {
    fn drop(&mut self) {
        self.0.abort();
        // a request that arrived too late must not cancel a later continuation of the run
        let (store, id) = (self.1.clone(), self.2.clone());
        tokio::spawn(async move {
            let _ = store.take_cancel_request(&id).await;
        });
    }
}

/// A provider's tool call id we can keep: non-empty, short, and safe in every provider's id format.
fn usable_call_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}
