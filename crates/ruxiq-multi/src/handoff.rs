use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use ruxiq_agent::{Agent, AgentBuilder, RunOptions, RunReport};
use ruxiq_tools::{FnTool, Tool, ToolContext};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::error::{MultiError, Result};

#[derive(Deserialize, JsonSchema)]
struct TransferArgs {
    /// What the next agent needs to know: the user's goal, what has been done, what remains.
    context: String,
}

struct Transfer {
    to: String,
    context: String,
}

type Slots = Arc<Mutex<HashMap<String, Transfer>>>;

/// A member of a swarm, before it is built.
pub struct Member {
    /// The member's name; others hand over to it with `transfer_to_<name>`.
    pub name: String,
    /// What it handles, shown to the other members.
    pub description: String,
    /// The agent, before the transfer tools are added.
    pub builder: AgentBuilder,
}

impl Member {
    /// A member called `name`, built from `builder`.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        builder: AgentBuilder,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            builder,
        }
    }
}

/// What a swarm run produced.
#[derive(Debug)]
#[non_exhaustive]
pub struct SwarmReport {
    /// The agents that took part, in order.
    pub path: Vec<String>,
    /// The final agent's run.
    pub report: RunReport,
    /// Model tokens across every member's run.
    pub usage: ruxiq_models::response::TokenUsage,
    /// `(agent name, run id)` of every run, in order: who did what.
    pub runs: Vec<(String, String)>,
}

/// Agents that hand a conversation to one another. Each member gets a `transfer_to_<name>` tool for
/// every other member; calling it ends that member's turn and the named member takes over with the
/// original request and the context it was given.
pub struct Swarm {
    agents: HashMap<String, Arc<Agent>>,
    entry: String,
    slots: Slots,
    max_handoffs: usize,
}

impl Swarm {
    /// Builds every member with transfer tools added. The first member is the entry point.
    pub fn new(members: Vec<Member>) -> Result<Self> {
        if members.is_empty() {
            return Err(MultiError::Setup(
                "a swarm needs at least one member".into(),
            ));
        }
        let slots: Slots = Arc::default();
        let roster: Vec<(String, String)> = members
            .iter()
            .map(|m| (m.name.clone(), m.description.clone()))
            .collect();
        let entry = roster[0].0.clone();
        let mut agents = HashMap::new();
        for m in members {
            let mut b = m.builder;
            for (other, desc) in roster.iter().filter(|(n, _)| *n != m.name) {
                let (slots, to) = (slots.clone(), other.clone());
                let tool = FnTool::with_context(
                    format!("transfer_to_{other}"),
                    format!(
                        "Hand this conversation to {other}: {desc}. Call it when the request is better handled there, then stop; do not answer yourself."
                    ),
                    move |ctx: ToolContext, args: TransferArgs| {
                        let (slots, to) = (slots.clone(), to.clone());
                        async move {
                            let run_id = ctx
                                .metadata
                                .get("run_id")
                                .and_then(|v| v.as_str())
                                .unwrap_or_default()
                                .to_string();
                            slots.lock().unwrap_or_else(|e| e.into_inner()).insert(
                                run_id,
                                Transfer {
                                    to: to.clone(),
                                    context: args.context,
                                },
                            );
                            Ok::<_, ruxiq_tools::ToolError>(format!("Transferring to {to}."))
                        }
                    },
                );
                b = b.tool(Arc::new(tool) as Arc<dyn Tool>);
            }
            // a member that has handed over stops at once: no further model call is paid for
            b = b.hook(Arc::new(EndTurnOnTransfer));
            agents.insert(m.name.clone(), Arc::new(b.name(m.name).build()?));
        }
        Ok(Self {
            agents,
            entry,
            slots,
            max_handoffs: 5,
        })
    }

    /// Most transfers in one run (default 5), so two agents cannot bounce a request forever.
    pub fn max_handoffs(mut self, n: usize) -> Self {
        self.max_handoffs = n;
        self
    }

    /// The built member `name` (with its transfer tools), for direct use or tests.
    pub fn agent(&self, name: &str) -> Option<Arc<Agent>> {
        self.agents.get(name).cloned()
    }

    /// Runs `input` from the first member, following handoffs until a member answers.
    pub async fn run(&self, input: impl Into<String>, opts: RunOptions) -> Result<SwarmReport> {
        let original = input.into();
        let (mut current, mut task) = (self.entry.clone(), original.clone());
        let mut path = vec![current.clone()];
        let mut tally = crate::patterns::Tally::default();
        loop {
            let agent = self
                .agents
                .get(&current)
                .ok_or_else(|| MultiError::Setup(format!("unknown agent `{current}`")))?;
            let report = agent.run_with(task, opts.clone()).await?;
            tally.record(&current, &report);
            let transfer = self
                .slots
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&report.run_id);
            let Some(t) = transfer else {
                return Ok(SwarmReport {
                    path,
                    report,
                    usage: tally.usage,
                    runs: tally.runs,
                });
            };
            if path.len() > self.max_handoffs {
                return Err(MultiError::Setup(format!(
                    "more than {} hand-offs: {}",
                    self.max_handoffs,
                    path.join(" -> ")
                )));
            }
            task = format!("{original}\n\n(Handed over by {current}: {})", t.context);
            current = t.to;
            path.push(current.clone());
        }
    }
}

/// Ends a member's run as soon as it has handed the conversation over.
struct EndTurnOnTransfer;

#[async_trait::async_trait]
impl ruxiq_agent::Hook for EndTurnOnTransfer {
    async fn after_tool(
        &self,
        tool: &str,
        _arguments: &serde_json::Value,
        outcome: &ruxiq_agent::CallOutcome,
        _ctx: &ruxiq_agent::HookContext<'_>,
    ) -> ruxiq_agent::HookAction<String> {
        if tool.starts_with("transfer_to_")
            && matches!(outcome, ruxiq_agent::CallOutcome::Ok { .. })
        {
            ruxiq_agent::HookAction::Abort(format!("handed over ({tool})"))
        } else {
            ruxiq_agent::HookAction::Continue
        }
    }
}
