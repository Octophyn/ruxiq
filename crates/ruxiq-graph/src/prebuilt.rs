//! Ready-made graphs for common agent arrangements. Each returns a [`StateGraph`], so you can add a checkpoint store,
//! interrupts or more nodes before compiling it.

use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_agent::{Agent, AgentBuilder};
use ruxiq_models::prompt::{Message, Role};
use ruxiq_tools::{FnTool, Tool, ToolContext, ToolError, ToolSpec};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{GraphError, NodeResult, Result};
use crate::graph::{END, Next, START, StateGraph};
use crate::node::{Node, NodeCtx, NodeOptions};
use crate::nodes::{
    AgentInput, Handoff, Handoffs, ModelNode, ToolsNode, run_agent, run_agent_with,
};
use crate::state::{Command, GraphState, HasMessages};
use ruxiq_macros::GraphState;

/// A conversation. Enough for chat graphs; make your own state with a `#[graph(messages)]` field when you need more.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, GraphState)]
#[graph(crate = "crate")]
#[non_exhaustive]
pub struct ChatState {
    /// The conversation.
    #[reducer(append)]
    #[graph(messages)]
    pub messages: Vec<Message>,
    /// In a [`Swarm`], the member that has the conversation.
    #[serde(default)]
    pub active: Option<String>,
}

impl ChatState {
    /// The input for a user's message.
    pub fn say(text: impl Into<String>) -> ChatStateUpdate {
        Self::update().messages(vec![Message::user(text)])
    }

    /// The last answer.
    pub fn answer(&self) -> Option<&str> {
        self.messages
            .iter()
            .rev()
            .find(|m| m.role == Role::Assistant && m.tool_calls.is_empty())
            .map(|m| m.content.as_str())
    }
}

/// Whether the conversation ends in tool calls that still have to run. For routing from a [`ModelNode`] to a
/// [`ToolsNode`].
pub fn wants_tools<S: HasMessages>(state: &S) -> bool {
    state
        .messages()
        .last()
        .is_some_and(|m| !m.tool_calls.is_empty())
}

/// A model that calls tools until it has an answer, with every model call and every round of tools as a step of its
/// own: nodes `model` and `tools`.
///
/// ```
/// # use std::sync::Arc;
/// # use ruxiq_graph::{prebuilt::*, *};
/// # async fn f(llm: Arc<dyn ruxiq_models::llm::LLM>, registry: ruxiq_tools::ToolRegistry, store: Arc<dyn CheckpointStore>) -> Result<()> {
/// let graph = react_agent::<ChatState>("helper", ModelNode::new(llm), ToolsNode::new(registry))
///     .checkpoints(store)
///     .compile()?;
/// let run = graph.invoke_with(ChatState::say("What is 2 + 2?"), RunConfig::thread("t1")).await?;
/// println!("{:?}", run.state.answer());
/// # Ok(()) }
/// ```
///
/// For guards, recovery, budgets and summarising put an [`Agent`] in an [`AgentNode`](crate::AgentNode) instead.
pub fn react_agent<S: HasMessages + Default>(
    name: impl Into<String>,
    model: ModelNode<S>,
    tools: ToolsNode<S>,
) -> StateGraph<S> {
    StateGraph::new(name)
        .add_node("model", model.tools(tools.registry().clone()))
        .add_node("tools", tools)
        .edge(START, "model")
        .route_to("model", ["tools", END], |s: &S| {
            if wants_tools(s) { "tools" } else { END }
        })
        .edge("tools", "model")
}

#[derive(Deserialize, JsonSchema)]
struct TransferArgs {
    /// Everything the other agent needs to know: the goal, what has been done, what is expected back.
    context: String,
}

fn transfer_tool(to: &str, description: String, handoffs: &Handoffs) -> Result<Arc<dyn Tool>> {
    let name = format!("transfer_to_{to}");
    if !ToolSpec::validate_name(&name) {
        return Err(GraphError::Invalid(format!(
            "`{to}` cannot be used as an agent name: letters, digits, `_` and `-` only"
        )));
    }
    let (to, handoffs) = (to.to_string(), handoffs.clone());
    Ok(Arc::new(FnTool::with_context(
        name,
        description,
        move |ctx: ToolContext, args: TransferArgs| {
            let reply = format!("Transferring to {to}.");
            handoffs.hand_over(
                &ctx,
                Handoff {
                    to: to.clone(),
                    context: args.context,
                },
            );
            async move { Ok::<_, ToolError>(reply) }
        },
    )))
}

fn build(builder: AgentBuilder, name: &str) -> Result<Arc<Agent>> {
    builder
        .name(name)
        .build()
        .map(Arc::new)
        .map_err(|e| GraphError::Invalid(format!("agent `{name}`: {e}")))
}

// ------------------------------------------------------------------ supervisor

/// An agent that delegates to others. It gets a `transfer_to_<worker>` tool for each worker; workers it calls in one
/// turn work at the same time, report back, and it goes on until it answers itself.
///
/// Workers see only what the supervisor tells them, and only their answers enter the conversation.
pub struct Supervisor {
    name: String,
    builder: AgentBuilder,
    workers: Vec<(String, String, Arc<Agent>)>,
}

impl Supervisor {
    /// The supervisor's node is called `supervisor`.
    pub fn new(name: impl Into<String>, builder: AgentBuilder) -> Self {
        Self {
            name: name.into(),
            builder,
            workers: vec![],
        }
    }

    /// `description` tells the supervisor what the worker is good at.
    pub fn worker(
        mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        agent: Arc<Agent>,
    ) -> Self {
        self.workers.push((name.into(), description.into(), agent));
        self
    }

    /// Builds the graph.
    pub fn graph(self) -> Result<StateGraph<ChatState>> {
        if self.workers.is_empty() {
            return Err(GraphError::Invalid("a supervisor needs workers".into()));
        }
        let handoffs = Handoffs::default();
        let mut builder = self.builder;
        for (name, description, _) in &self.workers {
            let text = format!(
                "Give a task to {name}: {description}. Its answer comes back to you. Call several transfer tools at once for independent tasks."
            );
            builder = builder.tool(transfer_tool(name, text, &handoffs)?);
        }
        let agent = build(builder, "supervisor")?;
        let mut g = StateGraph::new(self.name)
            .add_node("supervisor", SupervisorNode { agent, handoffs })
            .options(
                "supervisor",
                NodeOptions::new()
                    .leads_to(self.workers.iter().map(|w| w.0.clone()).chain([END.into()])),
            )
            .edge(START, "supervisor");
        for (name, _, agent) in self.workers {
            g = g
                .add_node(name.clone(), WorkerNode(agent))
                .edge(name, "supervisor");
        }
        Ok(g)
    }
}

struct SupervisorNode {
    agent: Arc<Agent>,
    handoffs: Handoffs,
}

#[async_trait]
impl Node<ChatState> for SupervisorNode {
    async fn run(&self, state: Arc<ChatState>, ctx: NodeCtx) -> NodeResult<Command<ChatState>> {
        let (report, handoffs) = run_agent(
            &self.agent,
            &ctx,
            || AgentInput::conversation(&state.messages),
            Some(&self.handoffs),
        )
        .await?;
        // the state is as it was when the agent started, also after an approval
        let new = report.state.messages.into_iter().skip(state.messages.len());
        let next = handoffs
            .into_iter()
            .fold(Next::end(), |n, h| n.and_send(h.to, h.context));
        Ok(Command::update(ChatState::add_messages(new.collect())).goto(next))
    }
}

struct WorkerNode(Arc<Agent>);

#[async_trait]
impl Node<ChatState> for WorkerNode {
    async fn run(&self, _: Arc<ChatState>, ctx: NodeCtx) -> NodeResult<Command<ChatState>> {
        let (report, _) = run_agent(
            &self.0,
            &ctx,
            || Ok(AgentInput::text(ctx.item::<String>()?)),
            None,
        )
        .await?;
        let text = format!("[{}] {}", ctx.node(), report.output.unwrap_or_default());
        // a user message: the supervisor answers it next
        Ok(Command::update(ChatState::say(text)))
    }
}

// ------------------------------------------------------------------ swarm

/// Agents that hand the conversation to one another. Each gets a `transfer_to_<name>` tool for every other member, and
/// the one that has the conversation keeps it for the thread's next message.
///
/// Members see the messages and answers, not each other's tool calls. The graph's recursion limit bounds how often the
/// conversation is passed on.
pub struct Swarm {
    name: String,
    members: Vec<(String, String, AgentBuilder)>,
}

impl Swarm {
    /// A swarm called `name`, with no members yet.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            members: vec![],
        }
    }

    /// The first member starts new conversations. `description` tells the others what this one is good at.
    pub fn member(
        mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        builder: AgentBuilder,
    ) -> Self {
        self.members
            .push((name.into(), description.into(), builder));
        self
    }

    /// Builds the graph.
    pub fn graph(self) -> Result<StateGraph<ChatState>> {
        let roster: Vec<(String, String)> = self
            .members
            .iter()
            .map(|(n, d, _)| (n.clone(), d.clone()))
            .collect();
        let Some((first, _)) = roster.first().cloned() else {
            return Err(GraphError::Invalid("a swarm needs members".into()));
        };
        let names: Vec<String> = roster.iter().map(|(n, _)| n.clone()).collect();
        let known = names.clone();
        let mut g = StateGraph::new(self.name).route_to(START, names.clone(), {
            move |s: &ChatState| match &s.active {
                Some(a) if known.contains(a) => a.clone(),
                _ => first.clone(),
            }
        });
        for (name, _, mut builder) in self.members {
            let handoffs = Handoffs::default();
            for (other, description) in roster.iter().filter(|(n, _)| *n != name) {
                let text = format!(
                    "Hand this conversation to {other}: {description}. Use it when the request is better handled there; do not answer yourself then."
                );
                builder = builder.tool(transfer_tool(other, text, &handoffs)?);
            }
            let agent = build(builder, &name)?;
            let others = names.iter().filter(|n| **n != name).cloned();
            g = g
                .add_node(name.clone(), MemberNode { agent, handoffs })
                .options(
                    &name,
                    NodeOptions::new().leads_to(others.chain([END.into()])),
                );
        }
        Ok(g)
    }
}

struct MemberNode {
    agent: Arc<Agent>,
    handoffs: Handoffs,
}

#[async_trait]
impl Node<ChatState> for MemberNode {
    async fn run(&self, state: Arc<ChatState>, ctx: NodeCtx) -> NodeResult<Command<ChatState>> {
        let input = || {
            let mut input = AgentInput::conversation(&state.messages)?;
            if ctx.0.item.is_some() {
                input.text += &format!("\n\n({})", ctx.item::<String>()?);
            }
            Ok(input)
        };
        let (report, handoffs) = run_agent(&self.agent, &ctx, input, Some(&self.handoffs)).await?;
        let me = ctx.node();
        Ok(match handoffs.into_iter().next() {
            // one conversation has one owner: the first transfer counts
            Some(h) => Command::update(ChatState::update().active(h.to.clone())).goto(Next::send(
                h.to,
                format!("Handed over by {me}: {}", h.context),
            )),
            None => Command::update(
                ChatState::add_messages(vec![Message::assistant(
                    report.output.unwrap_or_default(),
                )])
                .active(me.to_string()),
            ),
        })
    }
}

// ------------------------------------------------------------------ workflows: sequential, parallel, loop

/// The state of [`Sequential`], [`Parallel`] and [`Loop`]: the conversation, and named values.
///
/// An agent with an [`output_key`](ruxiq_agent::AgentBuilder::output_key) stores its answer under that key, and every
/// agent's instructions are filled from the values (`{key}`, `{key?}`), so agents hand results to one another by name.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, GraphState)]
#[graph(crate = "crate")]
#[non_exhaustive]
pub struct FlowState {
    /// The conversation.
    #[reducer(append)]
    #[graph(messages)]
    pub messages: Vec<Message>,
    /// Named values the agents share.
    #[reducer(merge)]
    #[serde(default)]
    pub values: Map<String, Value>,
}

impl FlowState {
    /// The input for a user's message.
    pub fn say(text: impl Into<String>) -> FlowStateUpdate {
        Self::update().messages(vec![Message::user(text)])
    }

    /// The input for a user's message plus values the agents' instructions can use.
    pub fn say_with(text: impl Into<String>, values: Map<String, Value>) -> FlowStateUpdate {
        Self::say(text).values(values)
    }

    /// The last answer.
    pub fn answer(&self) -> Option<&str> {
        self.messages
            .iter()
            .rev()
            .find(|m| m.role == Role::Assistant && m.tool_calls.is_empty())
            .map(|m| m.content.as_str())
    }

    /// The value `key`.
    pub fn value(&self, key: &str) -> Option<&Value> {
        self.values.get(key)
    }
}

/// The name of the tool [`exit_loop`] makes.
pub const EXIT_LOOP: &str = "exit_loop";

/// A tool that lets an agent in a [`Loop`] end it: after the agent's turn the loop stops, without running the
/// agents after it. Give it to the agent that judges whether the work is done.
pub fn exit_loop() -> Arc<dyn Tool> {
    Arc::new(
        FnTool::new(
            EXIT_LOOP,
            "Ends the loop you are in: call it when the work is done and no further round is needed.",
            |_: ruxiq_tools::NoArgs| async move { Ok::<_, ToolError>("The loop will end after your answer.") },
        )
        .read_only(),
    )
}

fn agent_names(kind: &str, agents: &[Arc<Agent>]) -> Result<Vec<String>> {
    if agents.is_empty() {
        return Err(GraphError::Invalid(format!("a {kind} needs agents")));
    }
    let mut seen = std::collections::BTreeSet::new();
    agents
        .iter()
        .map(|a| {
            let n = a.name().to_string();
            if !seen.insert(n.clone()) {
                return Err(GraphError::Invalid(format!(
                    "two agents in a {kind} are called `{n}`; give each its own name"
                )));
            }
            Ok(n)
        })
        .collect()
}

/// Agents that run one after another, each answering the conversation so far: the last answer is the result.
/// Nodes are named after the agents.
///
/// ```ignore
/// let graph = Sequential::new("report")
///     .agent(researcher)   // output_key("findings")
///     .agent(writer)       // instructions use {findings}
///     .graph()?
///     .compile()?;
/// let run = graph.invoke(FlowState::say("Write about solar power")).await?;
/// ```
pub struct Sequential {
    name: String,
    agents: Vec<Arc<Agent>>,
}

impl Sequential {
    /// A pipeline called `name`, with no agents yet.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            agents: vec![],
        }
    }

    /// Adds the next agent.
    pub fn agent(mut self, agent: Arc<Agent>) -> Self {
        self.agents.push(agent);
        self
    }

    /// Builds the graph.
    pub fn graph(self) -> Result<StateGraph<FlowState>> {
        let names = agent_names("sequence", &self.agents)?;
        let mut g = StateGraph::new(self.name);
        let mut prev = START.to_string();
        for (agent, name) in self.agents.into_iter().zip(names) {
            g = g
                .add_node(name.clone(), FlowNode { agent, route: None })
                .edge(prev, name.clone());
            prev = name;
        }
        Ok(g.edge(prev, END))
    }
}

/// Agents that run at the same time on the same conversation; every answer is added. Combine their results with a
/// [`Sequential`] step after it (in a graph of your own), reading their output keys.
pub struct Parallel {
    name: String,
    agents: Vec<Arc<Agent>>,
}

impl Parallel {
    /// A fan-out called `name`, with no agents yet.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            agents: vec![],
        }
    }

    /// Adds an agent.
    pub fn agent(mut self, agent: Arc<Agent>) -> Self {
        self.agents.push(agent);
        self
    }

    /// Builds the graph.
    pub fn graph(self) -> Result<StateGraph<FlowState>> {
        let names = agent_names("parallel group", &self.agents)?;
        let mut g = StateGraph::new(self.name);
        for (agent, name) in self.agents.into_iter().zip(names) {
            g = g
                .add_node(name.clone(), FlowNode { agent, route: None })
                .edge(START, name.clone())
                .edge(name, END);
        }
        Ok(g)
    }
}

/// Agents that run in order, round after round, until one of them calls [`exit_loop`] or the round limit is reached
/// (without a limit, the graph's recursion limit stops it).
pub struct Loop {
    name: String,
    agents: Vec<Arc<Agent>>,
    max_rounds: Option<u64>,
}

impl Loop {
    /// A loop called `name`, with no agents yet.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            agents: vec![],
            max_rounds: None,
        }
    }

    /// Adds an agent to each round.
    pub fn agent(mut self, agent: Arc<Agent>) -> Self {
        self.agents.push(agent);
        self
    }

    /// Stops after this many rounds (at least 1).
    pub fn max_rounds(mut self, n: u64) -> Self {
        self.max_rounds = Some(n.max(1));
        self
    }

    /// Builds the graph.
    pub fn graph(self) -> Result<StateGraph<FlowState>> {
        let names = agent_names("loop", &self.agents)?;
        let mut g = StateGraph::new(self.name).edge(START, names[0].clone());
        for (i, agent) in self.agents.into_iter().enumerate() {
            let route = LoopRoute {
                next: names.get(i + 1).cloned(),
                first: names[0].clone(),
                max_rounds: self.max_rounds,
            };
            let mut leads = vec![END.to_string(), names[0].clone()];
            leads.extend(route.next.clone());
            g = g
                .add_node(
                    names[i].clone(),
                    FlowNode {
                        agent,
                        route: Some(route),
                    },
                )
                .options(&names[i], NodeOptions::new().leads_to(leads));
        }
        Ok(g)
    }
}

#[derive(Clone)]
struct LoopRoute {
    /// The member after this one in a round; `None` for the last.
    next: Option<String>,
    first: String,
    max_rounds: Option<u64>,
}

struct FlowNode {
    agent: Arc<Agent>,
    /// `None` in a sequence or parallel group (the graph's edges route); set in a loop.
    route: Option<LoopRoute>,
}

#[async_trait]
impl Node<FlowState> for FlowNode {
    async fn run(&self, state: Arc<FlowState>, ctx: NodeCtx) -> NodeResult<Command<FlowState>> {
        let vars = ruxiq_agent::InstructionVars::new().with_state(state.values.clone());
        let (report, _) = run_agent_with(
            &self.agent,
            &ctx,
            || AgentInput::conversation(&state.messages),
            None,
            Some(vars),
        )
        .await?;
        let answer = report.output.clone().unwrap_or_default();
        let mut update = FlowState::add_messages(vec![Message::assistant(answer.clone())]);
        if let Some(key) = &self.agent.config().output_key {
            let mut values = Map::new();
            values.insert(key.clone(), Value::String(answer));
            update = update.values(values);
        }
        let Some(route) = &self.route else {
            return Ok(Command::update(update));
        };
        // the round travels with the hand-over; the loop's first node, reached from the start, is in round 0
        let round: u64 = if ctx.0.item.is_some() { ctx.item()? } else { 0 };
        let exited = report.state.steps.iter().flat_map(|s| &s.calls).any(|c| {
            c.name == EXIT_LOOP && matches!(c.outcome, ruxiq_agent::CallOutcome::Ok { .. })
        });
        let next = if exited {
            Next::end()
        } else if let Some(next) = &route.next {
            Next::send(next.clone(), round)
        } else if route.max_rounds.is_some_and(|max| round + 1 >= max) {
            Next::end()
        } else {
            Next::send(route.first.clone(), round + 1)
        };
        Ok(Command::update(update).goto(next))
    }
}
