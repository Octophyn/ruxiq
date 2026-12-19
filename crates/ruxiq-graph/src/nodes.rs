//! Built-in nodes: agents, models, tools and subgraphs.

use std::collections::{BTreeSet, HashMap};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures_util::StreamExt;
use futures_util::future::join_all;
use ruxiq_agent::{
    Agent, AgentEvent, ApprovalPolicy, ApprovalRequest, CallOutcome, Decision, Hook, HookAction,
    HookContext, InstructionVars, ModelRequest, ModelResponse, RunControl, RunOptions, RunReport,
    RunState, RunStatus, Verdict,
};
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Attachment, Message, Prompt, PromptConfig, Role};
use ruxiq_models::response::ChatResponse;
use ruxiq_tools::{Principal, ToolContext, ToolRegistry};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::checkpoint::new_id;
use crate::error::NodeResult;
use crate::event::{EventData, StreamMode};
use crate::graph::Graph;
use crate::node::{Node, NodeCtx};
use crate::run::run_nested;
use crate::state::{Command, GraphState, HasMessages, IntoCommand, JsonState, JsonUpdate};

// ------------------------------------------------------------------ agents

/// What an agent in a node is given.
#[derive(Debug, Clone, Default)]
pub(crate) struct AgentInput {
    pub text: String,
    pub attachments: Vec<Attachment>,
    pub history: Vec<Message>,
}

impl AgentInput {
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }

    /// The last message is what the agent answers; the ones before are the history.
    pub fn conversation(messages: &[Message]) -> NodeResult<Self> {
        match messages.split_last() {
            Some((last, history)) if last.role != Role::Tool && last.tool_calls.is_empty() => {
                Ok(Self {
                    text: last.content.clone(),
                    attachments: last.attachments.clone(),
                    history: history.to_vec(),
                })
            }
            Some(_) => Err(
                "the conversation ends in a tool call or result, which an agent cannot answer"
                    .into(),
            ),
            None => Err("the conversation is empty".into()),
        }
    }
}

/// Which agents a run asked to hand over to, and what it told them: filled by `transfer_to_*` tools.
#[derive(Clone, Default)]
pub(crate) struct Handoffs(Arc<Mutex<HashMap<String, PendingHandoffs>>>);

type PendingHandoffs = (RunControl, Vec<Handoff>);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Handoff {
    pub to: String,
    pub context: String,
}

const HANDOFF_KEY: &str = "ruxiq_handoff";

impl Handoffs {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, (RunControl, Vec<Handoff>)>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Called by a transfer tool: notes the handoff and stops the agent after its current step.
    pub fn hand_over(&self, ctx: &ToolContext, handoff: Handoff) {
        let mut open = self.lock();
        let key = ctx.metadata.get(HANDOFF_KEY).and_then(Value::as_str);
        if let Some((control, list)) = key.and_then(|k| open.get_mut(k)) {
            control.pause();
            list.push(handoff);
        }
    }
}

/// An agent run that stopped for approvals.
#[derive(Serialize, Deserialize)]
struct Waiting {
    state: RunState,
    requests: Vec<ApprovalRequest>,
    handoffs: Vec<Handoff>,
    round: usize,
}

/// Cancels the agent when the node is dropped, since a streamed agent runs in a task of its own.
struct CancelOnDrop(RunControl);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Runs an agent inside a node: streams its tokens, and turns approval requests into interrupts. Returns the finished
/// report and the handoffs it asked for.
pub(crate) async fn run_agent(
    agent: &Arc<Agent>,
    ctx: &NodeCtx,
    input: impl FnOnce() -> NodeResult<AgentInput>,
    handoffs: Option<&Handoffs>,
) -> NodeResult<(RunReport, Vec<Handoff>)> {
    run_agent_with(agent, ctx, input, handoffs, None).await
}

/// [`run_agent`] with values for the agent's instruction placeholders.
pub(crate) async fn run_agent_with(
    agent: &Arc<Agent>,
    ctx: &NodeCtx,
    input: impl FnOnce() -> NodeResult<AgentInput>,
    handoffs: Option<&Handoffs>,
    vars: Option<InstructionVars>,
) -> NodeResult<(RunReport, Vec<Handoff>)> {
    const SAVED: &str = "__agent";
    let mut waiting: Option<Waiting> = ctx.saved(SAVED)?;
    let mut input = Some(input);
    let mut found = vec![];
    loop {
        let control = RunControl::new();
        let _cancel = CancelOnDrop(control.clone());
        let key = new_id("handoff");
        let mut opts = RunOptions::new().control(control.clone());
        opts.metadata = ctx.metadata().clone();
        opts.extensions = ctx.extensions().clone();
        opts.vars = vars.clone();
        if let Some(p) = ctx.principal() {
            opts.principal = Some(p.clone());
        }
        if let Some(h) = handoffs {
            opts.metadata.insert(HANDOFF_KEY.into(), json!(key));
            h.lock().insert(key.clone(), (control, vec![]));
        }
        let mut round = 0;
        let mut run = match waiting.take() {
            Some(w) => {
                let decisions = ctx.ask(
                    &format!("approval-{}", w.round),
                    json!({"kind": "approval", "agent": agent.name(), "requests": w.requests}),
                    |answer| approval_decisions(&answer, &w.requests),
                )?;
                round = w.round + 1;
                found = w.handoffs;
                agent.stream_resume(w.state, decisions, opts)
            }
            None => {
                let input = input.take().ok_or("the agent was started twice")?()?;
                opts.attachments = input.attachments;
                let mut state = RunState::new(new_id("run"));
                state.owner = opts.principal.as_ref().and_then(ruxiq_agent::RunOwner::of);
                // ids the agent makes up continue after the ones in the history
                state.next_call_seq = input.history.iter().map(|m| m.tool_calls.len()).sum();
                state.messages = input.history;
                agent.stream_reply(state, input.text, opts)
            }
        };
        let streams_text = agent.config().stream;
        while let Some(event) = run.next().await {
            let node = ctx.node().to_string();
            match &event {
                AgentEvent::TextDelta { delta, .. } => ctx.emit_text(delta.clone()),
                AgentEvent::ReasoningDelta { delta, .. } => ctx.event(EventData::Reasoning {
                    node: node.clone(),
                    delta: delta.clone(),
                }),
                AgentEvent::ModelReplied { text, .. } if !streams_text && !text.is_empty() => {
                    ctx.emit_text(text.clone());
                }
                _ => {}
            }
            ctx.event(EventData::Agent {
                node,
                detail: event,
            });
        }
        let report = run.finish().await;
        if let Some(h) = handoffs
            && let Some((_, list)) = h.lock().remove(&key)
        {
            found.extend(list);
        }
        let report = report?;
        match &report.status {
            RunStatus::Completed => return Ok((report, found)),
            RunStatus::Paused if !found.is_empty() => return Ok((report, found)),
            RunStatus::WaitingApproval => {
                let w = Waiting {
                    state: report.state,
                    requests: report.pending_approvals,
                    handoffs: std::mem::take(&mut found),
                    round,
                };
                ctx.save(SAVED, &w).await?;
                waiting = Some(w);
            }
            RunStatus::Failed { reason } => return Err(reason.clone().into()),
            RunStatus::LimitReached { limit } => {
                return Err(format!("the agent reached its {limit:?} limit").into());
            }
            other => return Err(format!("the agent stopped: {}", other.as_str()).into()),
        }
    }
}

/// Reads the answer to an approval interrupt, as raised by [`AgentNode`] and [`ToolsNode`].
///
/// `true` or `"approve"` approves every request, `false` or `"deny"` denies them, and an object such as
/// `{"decision": "deny", "reason": "too expensive"}` applies to all of them. To decide one by one, send an array of such
/// objects with a `call_id` each; every request must be covered.
pub fn approval_decisions(
    answer: &Value,
    requests: &[ApprovalRequest],
) -> Result<Vec<(String, Decision)>, String> {
    const HINT: &str = "answer with true, false, {\"decision\": \"approve\" | \"deny\", \"reason\": ...} or an array of those with a `call_id` each";
    let deny = || Decision::Deny {
        reason: "denied by a person".into(),
    };
    let all = |d: Decision| {
        Ok(requests
            .iter()
            .map(|r| (r.call_id.clone(), d.clone()))
            .collect())
    };
    let one = |v: &Value| -> Result<Decision, String> {
        let mut v = v.clone();
        if let Some(m) = v.as_object_mut()
            && m.get("decision") == Some(&json!("deny"))
        {
            m.entry("reason").or_insert(json!("denied by a person"));
        }
        serde_json::from_value(v).map_err(|e| format!("{e}; {HINT}"))
    };
    match answer {
        Value::Bool(true) => all(Decision::Approve),
        Value::Bool(false) => all(deny()),
        Value::String(s) if s == "approve" => all(Decision::Approve),
        Value::String(s) if s == "deny" => all(deny()),
        Value::Object(_) => match one(answer)? {
            Decision::ApproveWith { .. } if requests.len() > 1 => {
                Err("changed arguments need a `call_id`".into())
            }
            d => all(d),
        },
        Value::Array(items) => {
            let mut out: Vec<(String, Decision)> = vec![];
            for i in items {
                let id = i["call_id"]
                    .as_str()
                    .ok_or_else(|| format!("a `call_id` is missing; {HINT}"))?;
                if !requests.iter().any(|r| r.call_id == id) {
                    return Err(format!("`{id}` is not awaiting approval"));
                }
                if out.iter().any(|(o, _)| o == id) {
                    return Err(format!("`{id}` is decided twice"));
                }
                out.push((id.into(), one(i)?));
            }
            match requests
                .iter()
                .find(|r| !out.iter().any(|(id, _)| *id == r.call_id))
            {
                Some(r) => Err(format!("`{}` is not decided", r.call_id)),
                None => Ok(out),
            }
        }
        _ => Err(HINT.into()),
    }
}

type InputFn<S, I> = Arc<dyn Fn(&S, &NodeCtx) -> NodeResult<I> + Send + Sync>;
type OutputFn<S, O> = Arc<dyn Fn(&S, O) -> NodeResult<Command<S>> + Send + Sync>;

/// An agent as a node.
///
/// Its tokens go to streams in mode `messages`, the run's principal and metadata are passed on, and tool calls that need
/// approval interrupt the graph (see [`approval_decisions`] for the answers). A run that fails or hits a limit fails
/// the node.
pub struct AgentNode<S: GraphState> {
    agent: Arc<Agent>,
    input: InputFn<S, AgentInput>,
    output: OutputFn<S, (RunReport, usize)>,
}

impl<S: GraphState> AgentNode<S> {
    /// `input` makes the agent's input from the state, `output` the node's update from its report.
    ///
    /// ```
    /// # use ruxiq_graph::*;
    /// # #[derive(Clone, Default, serde::Serialize, serde::Deserialize, GraphState)]
    /// # struct Review { topic: String, draft: String, good: bool }
    /// # fn f(writer: std::sync::Arc<ruxiq_agent::Agent>) -> AgentNode<Review> {
    /// AgentNode::new(writer, |s: &Review, _| Ok(format!("Write about {}", s.topic)), |_, r| {
    ///     Ok(Review::update().draft(r.output.unwrap_or_default()))
    /// })
    /// # }
    /// ```
    pub fn new<R: IntoCommand<S>>(
        agent: Arc<Agent>,
        input: impl Fn(&S, &NodeCtx) -> NodeResult<String> + Send + Sync + 'static,
        output: impl Fn(&S, RunReport) -> NodeResult<R> + Send + Sync + 'static,
    ) -> Self {
        Self {
            agent,
            input: Arc::new(move |s, ctx| input(s, ctx).map(AgentInput::text)),
            output: Arc::new(move |s, (report, _)| {
                output(s, report).map(IntoCommand::into_command)
            }),
        }
    }
}

impl<S: HasMessages> AgentNode<S> {
    /// Continues the state's conversation: the agent answers its last message (another agent's answer counts as one) and
    /// what it adds, tool calls included, is appended. Reached by [`Next::send`](crate::Next::send) with a string, it
    /// answers that instead.
    pub fn chat(agent: Arc<Agent>) -> Self {
        Self {
            agent,
            input: Arc::new(|s, ctx| match &ctx.0.item {
                Some(Value::String(task)) => Ok(AgentInput {
                    history: s.messages().to_vec(),
                    ..AgentInput::text(task.clone())
                }),
                _ => AgentInput::conversation(s.messages()),
            }),
            output: Arc::new(|_, (report, history)| {
                // skip the history and the message the agent answered
                let new = report.state.messages.into_iter().skip(history + 1);
                Ok(Command::update(S::add_messages(new.collect())))
            }),
        }
    }
}

impl AgentNode<JsonState> {
    /// [`chat`](AgentNode::chat) for a [`JsonState`]: the conversation is in `field`, an array of messages
    /// (`{"role": "user", "content": "..."}`) with [`Reducer::Append`](crate::Reducer::Append).
    pub fn chat_field(agent: Arc<Agent>, field: impl Into<String>) -> Self {
        let field: String = field.into();
        let from = field.clone();
        Self {
            agent,
            input: Arc::new(move |s, _| {
                let messages: Vec<Message> = match s.get(&from) {
                    Value::Null => vec![],
                    v => serde_json::from_value(v.clone())
                        .map_err(|e| format!("`{from}` is not a list of messages: {e}"))?,
                };
                AgentInput::conversation(&messages)
            }),
            output: Arc::new(move |_, (report, history)| {
                let new: Vec<Message> = report
                    .state
                    .messages
                    .into_iter()
                    .skip(history + 1)
                    .collect();
                let new = serde_json::to_value(new)?;
                Ok(Command::update(
                    JsonUpdate::default().set(field.clone(), new),
                ))
            }),
        }
    }
}

#[async_trait]
impl<S: GraphState> Node<S> for AgentNode<S> {
    async fn run(&self, state: Arc<S>, ctx: NodeCtx) -> NodeResult<Command<S>> {
        // made from the state alone, so it is the same when the node runs again after an approval
        let input = (self.input)(&state, &ctx)?;
        let history = input.history.len();
        let (report, _) = run_agent(&self.agent, &ctx, || Ok(input), None).await?;
        (self.output)(&state, (report, history))
    }
}

// ------------------------------------------------------------------ models and tools

type PromptFn<S> = Arc<dyn Fn(&S) -> String + Send + Sync>;

/// One model call on the state's conversation, as a node. The reply is appended; if it asks for tools, route to a
/// [`ToolsNode`] (see [`prebuilt::react_agent`](crate::prebuilt::react_agent)).
///
/// [`Hook`]s added with [`hook`](Self::hook) run around the model call exactly as in an agent (`before_model` may
/// edit the request or answer instead of the model, `after_model` may replace the reply, either may abort, which
/// fails the node). Their context names the node as the agent and the thread (or task) as the run.
pub struct ModelNode<S> {
    llm: Arc<dyn LLM>,
    config: PromptConfig,
    system: Option<PromptFn<S>>,
    tools: Option<ToolRegistry>,
    hooks: Vec<Arc<dyn Hook>>,
}

impl<S: HasMessages> ModelNode<S> {
    /// A node that calls `llm` with the conversation and appends its reply.
    pub fn new(llm: Arc<dyn LLM>) -> Self {
        Self {
            llm,
            config: PromptConfig::default(),
            system: None,
            tools: None,
            hooks: vec![],
        }
    }

    /// Runs `hook`'s model points around every call (after the hooks added before it).
    pub fn hook(mut self, hook: Arc<dyn Hook>) -> Self {
        self.hooks.push(hook);
        self
    }

    /// A fixed system prompt.
    pub fn system_prompt(self, prompt: impl Into<String>) -> Self {
        let prompt = prompt.into();
        self.system_prompt_with(move |_| prompt.clone())
    }

    /// A system prompt made from the state, each time.
    pub fn system_prompt_with(mut self, f: impl Fn(&S) -> String + Send + Sync + 'static) -> Self {
        self.system = Some(Arc::new(f));
        self
    }

    /// Temperature, token limit, timeout and so on.
    pub fn config(mut self, config: PromptConfig) -> Self {
        self.config = config;
        self
    }

    /// Offers these tools to the model.
    pub fn tools(mut self, tools: ToolRegistry) -> Self {
        self.tools = Some(tools);
        self
    }
}

#[async_trait]
impl<S: HasMessages> Node<S> for ModelNode<S> {
    async fn run(&self, state: Arc<S>, ctx: NodeCtx) -> NodeResult<Command<S>> {
        let history = state.messages();
        let mut config = self.config.clone();
        if let Some(f) = &self.system {
            config.system_prompt = f(&state);
        }
        let tools = self
            .tools
            .as_ref()
            .map(|t| t.all_definitions())
            .unwrap_or_default();
        let anonymous = Principal::anonymous();
        let run_id = ctx.thread_id().unwrap_or(ctx.task_id()).to_string();
        let hctx = HookContext::new(
            ctx.node(),
            &run_id,
            ctx.principal().unwrap_or(&anonymous),
            ctx.metadata(),
            ctx.extensions(),
        )
        .with_step(ctx.step() as usize);
        let mut request = ModelRequest::new(config.system_prompt.clone(), history.to_vec(), tools);
        let mut answered = None;
        for h in &self.hooks {
            match h.before_model(&mut request, &hctx).await {
                HookAction::Replace(r) => {
                    answered = Some(r);
                    break;
                }
                HookAction::Abort(reason) => {
                    return Err(format!("stopped by a hook: {reason}").into());
                }
                // `Continue`, and anything added later
                _ => {}
            }
        }
        let mut reply = match answered {
            Some(r) => response_from(r, self.llm.model()),
            None => self.call(request, config, &ctx).await?,
        };
        if !self.hooks.is_empty() {
            let mut current =
                ModelResponse::tool_calls(reply.text.clone(), reply.tool_calls.clone())
                    .with_usage(reply.usage);
            let mut replaced = false;
            for h in &self.hooks {
                match h.after_model(&current, &hctx).await {
                    HookAction::Replace(r) => {
                        current = r;
                        replaced = true;
                    }
                    HookAction::Abort(reason) => {
                        return Err(format!("stopped by a hook: {reason}").into());
                    }
                    // `Continue`, and anything added later
                    _ => {}
                }
            }
            if replaced {
                // the real usage stays; reasoning and provider data belonged to the discarded reply
                let usage = reply.usage;
                reply = response_from(current, self.llm.model());
                reply.usage = usage;
            }
        }
        // results are matched to calls by id, so every call needs one of its own
        let mut used: BTreeSet<String> = history
            .iter()
            .flat_map(|m| m.tool_calls.iter().map(|c| c.id.clone()))
            .collect();
        let mut n = used.len();
        for call in &mut reply.tool_calls {
            while call.id.is_empty() || !used.insert(call.id.clone()) {
                call.id = format!("call_{n}");
                n += 1;
            }
        }
        Ok(Command::update(S::add_messages(vec![reply.to_message()])))
    }
}

fn response_from(r: ModelResponse, model: &str) -> ChatResponse {
    let mut c = ChatResponse::new(r.text, model);
    c.tool_calls = r.tool_calls;
    c.usage = r.usage;
    c
}

impl<S: HasMessages> ModelNode<S> {
    async fn call(
        &self,
        request: ModelRequest,
        mut config: PromptConfig,
        ctx: &NodeCtx,
    ) -> NodeResult<ChatResponse> {
        config.system_prompt = request.system;
        let mut prompt = Prompt::new("", config).with_history(request.messages);
        if self.tools.is_some() || !request.tools.is_empty() {
            prompt = prompt.with_tools(request.tools);
        }
        let reply = if ctx.0.events.wants(StreamMode::Messages) {
            let mut stream = self.llm.stream(prompt).await?;
            let mut reply = ChatResponse::new("", self.llm.model());
            while let Some(chunk) = stream.next().await {
                let chunk = chunk?;
                if !chunk.delta.is_empty() {
                    reply.text.push_str(&chunk.delta);
                    ctx.emit_text(chunk.delta);
                }
                if !chunk.reasoning_delta.is_empty() {
                    ctx.event(EventData::Reasoning {
                        node: ctx.node().into(),
                        delta: chunk.reasoning_delta,
                    });
                }
                reply.tool_calls.extend(chunk.tool_calls);
                reply.reasoning.extend(chunk.reasoning);
                if chunk.provider_data.is_some() {
                    reply.provider_data = chunk.provider_data;
                }
            }
            reply
        } else {
            self.llm.run(prompt).await?
        };
        Ok(reply)
    }
}

/// Runs the tool calls the conversation ends in, at the same time, and appends the results.
///
/// Calls the [`ApprovalPolicy`] holds back (by default those of `Dangerous` tools) interrupt the graph before anything
/// runs; see [`approval_decisions`] for the answers. A failing tool is reported to the model rather than failing the node.
/// Each call runs once, even if the node is run again.
///
/// [`Hook`]s added with [`hook`](Self::hook) run around each call as in an agent: `before_tool` may edit the
/// arguments or answer instead of the tool, `after_tool` may replace the result, and either may abort, which fails the
/// node. They run inside the once-only block, so a re-run node does not repeat them.
pub struct ToolsNode<S> {
    tools: ToolRegistry,
    policy: ApprovalPolicy,
    principal: Principal,
    hooks: Vec<Arc<dyn Hook>>,
    _state: PhantomData<fn(S)>,
}

impl<S: HasMessages> ToolsNode<S> {
    /// A node that runs the tool calls of the last reply with `tools`.
    pub fn new(tools: ToolRegistry) -> Self {
        Self {
            tools,
            policy: ApprovalPolicy::default(),
            principal: Principal::anonymous(),
            hooks: vec![],
            _state: PhantomData,
        }
    }

    /// Runs `hook`'s tool points around every call (after the hooks added before it).
    pub fn hook(mut self, hook: Arc<dyn Hook>) -> Self {
        self.hooks.push(hook);
        self
    }

    /// Which calls need a person's approval first.
    pub fn approval_policy(mut self, policy: ApprovalPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Who tools act for when the run does not say. The default has no permissions.
    pub fn principal(mut self, principal: Principal) -> Self {
        self.principal = principal;
        self
    }

    /// The tools.
    pub fn registry(&self) -> &ToolRegistry {
        &self.tools
    }

    async fn run_call(
        &self,
        ctx: &NodeCtx,
        t: &ToolContext,
        tool: &str,
        mut args: Value,
    ) -> NodeResult<String> {
        let principal = t.principal.clone();
        let run_id = ctx.thread_id().unwrap_or(ctx.task_id()).to_string();
        let hctx = HookContext::new(
            ctx.node(),
            &run_id,
            &principal,
            ctx.metadata(),
            ctx.extensions(),
        )
        .with_step(ctx.step() as usize);
        for h in &self.hooks {
            match h.before_tool(tool, &mut args, &hctx).await {
                HookAction::Replace(text) => return Ok(text),
                HookAction::Abort(reason) => {
                    return Err(format!("stopped by a hook: {reason}").into());
                }
                // `Continue`, and anything added later
                _ => {}
            }
        }
        let outcome = match self.tools.execute(tool, args.clone(), t).await {
            Ok(run) => CallOutcome::Ok { output: run.text },
            Err(e) => CallOutcome::Error {
                message: e.to_string(),
            },
        };
        let mut text = match &outcome {
            CallOutcome::Ok { output } => output.clone(),
            CallOutcome::Error { message } => format!("Error: {message}"),
            _ => String::new(),
        };
        for h in &self.hooks {
            match h.after_tool(tool, &args, &outcome, &hctx).await {
                HookAction::Replace(t) => text = t,
                HookAction::Abort(reason) => {
                    return Err(format!("stopped by a hook: {reason}").into());
                }
                // `Continue`, and anything added later
                _ => {}
            }
        }
        Ok(text)
    }
}

fn tool_context(ctx: &NodeCtx, call_id: &str, fallback: &Principal) -> ToolContext {
    let mut t = ToolContext::new(call_id)
        .with_principal(ctx.principal().unwrap_or(fallback).clone())
        .with_cancel(ctx.cancel_token().clone());
    t.metadata = ctx.metadata().clone();
    t.with_extensions(ctx.extensions().clone())
}

#[async_trait]
impl<S: HasMessages> Node<S> for ToolsNode<S> {
    async fn run(&self, state: Arc<S>, ctx: NodeCtx) -> NodeResult<Command<S>> {
        let calls = state
            .messages()
            .last()
            .map(|m| m.tool_calls.clone())
            .filter(|c| !c.is_empty())
            .ok_or("the conversation does not end in tool calls")?;
        let mut refused: HashMap<String, String> = HashMap::new();
        let mut requests = vec![];
        for call in &calls {
            let Some(spec) = self.tools.spec(&call.name) else {
                continue; // running it reports that there is no such tool
            };
            match self.policy.evaluate(&spec, &call.arguments) {
                Verdict::Allow => {}
                Verdict::RequireApproval(reason) => requests.push(ApprovalRequest {
                    call_id: call.id.clone(),
                    tool: call.name.clone(),
                    arguments: call.arguments.clone(),
                    reason,
                    risk: spec.risk,
                }),
                Verdict::Deny(reason) => {
                    refused.insert(call.id.clone(), reason);
                }
                _ => {
                    refused.insert(call.id.clone(), "not allowed".into());
                }
            }
        }
        let mut changed: HashMap<String, Value> = HashMap::new();
        if !requests.is_empty() {
            let decisions = ctx.ask(
                "approval",
                json!({"kind": "approval", "requests": requests}),
                |a| approval_decisions(&a, &requests),
            )?;
            for (id, d) in decisions {
                match d {
                    Decision::Approve => {}
                    Decision::ApproveWith { arguments } => {
                        changed.insert(id, arguments);
                    }
                    Decision::Deny { reason } => {
                        refused.insert(id, reason);
                    }
                    _ => {
                        refused.insert(id, "not approved".into());
                    }
                }
            }
        }
        let results = join_all(calls.iter().map(|call| {
            let (ctx, refused) = (&ctx, refused.get(&call.id));
            let args = changed
                .get(&call.id)
                .cloned()
                .unwrap_or_else(|| call.arguments.clone());
            async move {
                if let Some(reason) = refused {
                    return Ok(Message::tool_result(
                        &call.id,
                        format!("Error: this call was refused: {reason}"),
                    ));
                }
                let text = ctx
                    .once(&format!("tool-{}", call.id), async {
                        let t = tool_context(ctx, &call.id, &self.principal);
                        self.run_call(ctx, &t, &call.name, args).await
                    })
                    .await?;
                Ok::<_, crate::BoxError>(Message::tool_result(&call.id, text))
            }
        }))
        .await
        .into_iter()
        .collect::<NodeResult<Vec<_>>>()?;
        Ok(Command::update(S::add_messages(results)))
    }
}

/// One tool as a node, without a model: arguments come from the state. The registry's checks (permissions, validation,
/// timeout, retries) apply, and a failing tool fails the node.
pub struct ToolNode<S: GraphState> {
    tools: ToolRegistry,
    name: String,
    args: InputFn<S, Value>,
    output: OutputFn<S, Value>,
    principal: Principal,
}

impl<S: GraphState> ToolNode<S> {
    /// Calls `name` with arguments made by `args` and turns its result into an update with `output`.
    pub fn new<R: IntoCommand<S>>(
        tools: ToolRegistry,
        name: impl Into<String>,
        args: impl Fn(&S, &NodeCtx) -> NodeResult<Value> + Send + Sync + 'static,
        output: impl Fn(&S, Value) -> NodeResult<R> + Send + Sync + 'static,
    ) -> Self {
        Self {
            tools,
            name: name.into(),
            args: Arc::new(args),
            output: Arc::new(move |s, v| output(s, v).map(IntoCommand::into_command)),
            principal: Principal::anonymous(),
        }
    }

    /// Who the tool acts for when the run does not say. The default has no permissions.
    pub fn principal(mut self, principal: Principal) -> Self {
        self.principal = principal;
        self
    }
}

#[async_trait]
impl<S: GraphState> Node<S> for ToolNode<S> {
    async fn run(&self, state: Arc<S>, ctx: NodeCtx) -> NodeResult<Command<S>> {
        let args = (self.args)(&state, &ctx)?;
        let t = tool_context(&ctx, ctx.task_id(), &self.principal);
        let run = self.tools.execute(&self.name, args, &t).await?;
        (self.output)(&state, run.output.value)
    }
}

// ------------------------------------------------------------------ subgraphs

/// Another graph as a node.
///
/// The subgraph's progress is saved with this node's, in the outer thread: interrupts inside it stop the outer run and are
/// answered through it, and after a failure or a crash it carries on where it was. It starts afresh each time the node is
/// reached. Its own checkpoint store is not used. Events carry the node's name in
/// [`GraphEvent::path`](crate::GraphEvent::path).
pub struct Subgraph<S: GraphState, C: GraphState> {
    graph: Graph<C>,
    input: InputFn<S, C::Update>,
    output: OutputFn<S, C>,
}

impl<S: GraphState, C: GraphState> Subgraph<S, C> {
    /// `input` makes the subgraph's input from the outer state, `output` the node's update (or command) from the
    /// subgraph's final state.
    pub fn new<R: IntoCommand<S>>(
        graph: Graph<C>,
        input: impl Fn(&S, &NodeCtx) -> NodeResult<C::Update> + Send + Sync + 'static,
        output: impl Fn(&S, C) -> NodeResult<R> + Send + Sync + 'static,
    ) -> Self {
        Self {
            graph,
            input: Arc::new(input),
            output: Arc::new(move |s, c| output(s, c).map(IntoCommand::into_command)),
        }
    }
}

impl<S: GraphState> Subgraph<S, S> {
    /// A subgraph on the same state: it starts from the outer state, and its final state replaces it. Because it
    /// writes every field, nothing else that changes the state can run in the same step.
    pub fn shared(graph: Graph<S>) -> Self {
        Self {
            graph,
            input: Arc::new(|s: &S, _| Ok(s.clone().into_update())),
            output: Arc::new(|_, c: S| Ok(Command::update(c.into_update()))),
        }
    }
}

#[async_trait]
impl<S: GraphState, C: GraphState> Node<S> for Subgraph<S, C> {
    async fn run(&self, state: Arc<S>, ctx: NodeCtx) -> NodeResult<Command<S>> {
        let run = run_nested(&self.graph, || (self.input)(&state, &ctx), &ctx).await?;
        (self.output)(&state, run.state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruxiq_tools::Risk;

    fn requests(ids: &[&str]) -> Vec<ApprovalRequest> {
        ids.iter()
            .map(|id| ApprovalRequest {
                call_id: id.to_string(),
                tool: "t".into(),
                arguments: json!({}),
                reason: String::new(),
                risk: Risk::Dangerous,
            })
            .collect()
    }

    #[test]
    fn approval_answers_come_in_short_and_long_forms() {
        let two = requests(&["a", "b"]);
        for yes in [
            json!(true),
            json!("approve"),
            json!({"decision": "approve"}),
        ] {
            let d = approval_decisions(&yes, &two).unwrap();
            assert!(d.len() == 2 && d.iter().all(|(_, d)| *d == Decision::Approve));
        }
        let d = approval_decisions(&json!(false), &two).unwrap();
        assert!(d.iter().all(|(_, d)| matches!(d, Decision::Deny { .. })));
        let mixed = json!([{"call_id": "b", "decision": "deny"}, {"call_id": "a", "decision": "approve_with", "arguments": {"x": 1}}]);
        let d = approval_decisions(&mixed, &two).unwrap();
        assert!(matches!(&d[0], (id, Decision::Deny { .. }) if id == "b"));
        assert!(
            matches!(&d[1], (id, Decision::ApproveWith { arguments }) if id == "a" && arguments["x"] == 1)
        );
    }

    #[test]
    fn unclear_approval_answers_are_refused_never_approved() {
        let two = requests(&["a", "b"]);
        for bad in [
            json!(null),
            json!("yes"),
            json!(1),
            json!({}),
            json!([]),
            json!([{"call_id": "a", "decision": "approve"}]),
            json!([{"call_id": "a", "decision": "approve"}, {"call_id": "a", "decision": "approve"}]),
            json!([{"call_id": "z", "decision": "approve"}]),
            json!([{"decision": "approve"}]),
            json!({"decision": "approve_with", "arguments": {}}),
        ] {
            assert!(approval_decisions(&bad, &two).is_err(), "{bad}");
        }
    }
}
