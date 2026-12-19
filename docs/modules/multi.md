# `ruxiq-multi` — multi-agent collaboration

One agent with good tools is usually enough. Reach for several when specialisation (different prompts, tools, models, permissions),
parallel exploration, or independent checking actually improves results — and measure it with `ruxiq-eval`, because every extra agent
multiplies cost and latency.

- Crate: `ruxiq-multi` · umbrella feature: `multi`
- Depends on: `ruxiq-agent`, `ruxiq-tools`, `ruxiq-models`

## Contents

1. [Choosing a pattern](#choosing-a-pattern)
2. [Agents as tools: `AgentTool`](#agents-as-tools-agenttool)
3. [Supervisor and workers](#supervisor-and-workers)
4. [Pipeline](#pipeline)
5. [Panels: mixture of agents, council, debate](#panels-mixture-of-agents-council-debate)
6. [Swarm: handoffs](#swarm-handoffs)
7. [Shared state: `EventBus`, `Blackboard`, collaboration tools](#shared-state-eventbus-blackboard-collaboration-tools)
8. [Registry: discovering agents](#registry-discovering-agents)
9. [Adaptive routing: `AdaptiveAgent`](#adaptive-routing-adaptiveagent)
10. [Errors](#errors)
11. [Production notes](#production-notes)

## Choosing a pattern

| You want… | Use | Control flow decided by |
|---|---|---|
| An agent to ask a specialist a question | `AgentTool` | the calling model |
| A manager that plans, delegates and combines | `supervise` | the manager model |
| Fixed stages (research → write → edit) | `pipeline` | your code |
| Several independent answers merged into a better one | `mixture_of_agents` | your code |
| A majority view with dissent noted | `council` | your code |
| Opposing arguments and a ruling | `debate` | your code |
| A conversation handed between specialists (triage → billing → tech) | `Swarm` | the models (via `transfer_to_*`) |
| Cheap requests handled cheaply, hard ones escalated | `AdaptiveAgent` | a classifier |
| Agents coordinating over time | `EventBus` + `Blackboard` | the models |

Common to all: sub-agents are normal `Agent`s (any model, tools, guards, limits), each run inherits the caller's `RunOptions`
(principal, cancellation, metadata, trace context), and permission checks stay in force at every level.

**Who did what, and what it cost.** `PipelineReport`, `PanelReport`, `DebateReport` and `SwarmReport` carry `usage` (model tokens
across every run, failed members' included) and `runs` (`(agent name, run id)` for each run, in order) — look a run up in your run
store or trace backend for the details, and compare `usage` against a single agent on the same task.

## Agents as tools: `AgentTool`

Wrap an agent so another agent can call it. The tool takes `{"task": "..."}` and returns the sub-agent's final answer.

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_multi::AgentTool;
use ruxiq_tools::Risk;

let researcher = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Rust 1.0 shipped in May 2015.")])))
    .name("researcher")
    .system_prompt("You find facts. Be brief.")
    .build()?);

let research_tool = AgentTool::new("researcher", "Looks up facts. Input: the question to research.", researcher)
    .max_depth(2)                                  // delegation depth limit (default 3)
    .with_spec(|spec| {
        spec.risk = Risk::Safe;
        spec.permissions = vec!["agents:research".into()];   // callers must hold this permission
        spec.timeout_ms = Some(120_000);
    });

let manager = Agent::builder(Arc::new(ScriptedLlm::new(vec![])))
    .name("manager")
    .tool(Arc::new(research_tool))
    .build()?;
```

- **Depth limit**: every nested call increments `agent_depth` in the run metadata; at `max_depth` the tool refuses and tells the model to do the work itself — no infinite A→B→A delegation.
- **Isolation**: the sub-agent has its own history and limits; only the task goes in and only the answer comes out.
- **Principal and cancel** propagate: the sub-agent acts as the same user and stops if the caller is cancelled.
- **Cost**: the sub-agent's model tokens and tool costs are added to the caller's run (`usage`, `state.cost`), so the caller's
  `max_total_tokens` and `max_cost` bound delegated work too — counted after each delegation, so also give sub-agents their own
  limits to cap a single call. Delegated spending is counted even when the sub-agent fails.
- **Traceability**: the sub-run's metadata carries `parent_run_id` (and its tools see it), so who-did-what can be rebuilt from run
  stores and traces.
- A sub-agent that pauses for approval inside a tool call cannot be resumed through the outer run; keep approval-requiring tools on the top-level agent, or give sub-agents `allow` policies for what they run.

## Supervisor and workers

`supervise(builder, &workers)` gives an agent each `Worker` as a tool (name, description, agent), producing a manager that decomposes a task,
delegates, and combines results.

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_multi::{supervise, Worker};

let llm = |text: &str| Arc::new(ScriptedLlm::new(vec![Reply::text(text.to_string())]));
let researcher = Arc::new(Agent::builder(llm("facts")).name("researcher").build()?);
let writer = Arc::new(Agent::builder(llm("prose")).name("writer").build()?);

let manager = supervise(
    Agent::builder(llm("final answer")).name("manager").system_prompt("Delegate research to `researcher` and drafting to `writer`, then combine."),
    &[
        Worker::new("researcher", "Finds facts. Input: a question.", researcher),
        Worker::new("writer", "Writes polished prose. Input: notes to write up.", writer),
    ],
)
.build()?;
```

## Pipeline

`pipeline(&stages, task, opts)` runs agents in order. Each stage receives the original task plus the previous stage's output. All
stages must complete; the first failure is `MultiError::Unfinished`. The report holds every stage's output (`outputs`) and the last (`output`).

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, RunOptions};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_multi::pipeline;

let stage = |text: &str| Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text(text.to_string())]))).build().unwrap());
let report = pipeline(&[stage("rough draft"), stage("polished draft"), stage("final copy")], "Write a product blurb", RunOptions::new()).await?;
assert_eq!(report.output, "final copy");
assert_eq!(report.outputs.len(), 3);
```

## Panels: mixture of agents, council, debate

All three run members concurrently (or in turns, for debate), tolerate individual failures down to `min_answers`, and report who said what.

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, RunOptions};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_multi::{council, debate, mixture_of_agents};

let agent = |name: &str, text: &str| Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text(text.to_string()); 3]))).name(name).build().unwrap());
let (a, b, c) = (agent("a", "Use Postgres."), agent("b", "Use SQLite."), agent("c", "Use Postgres."));
let chair = agent("chair", "Majority: Postgres. Dissent: SQLite for small deployments.");

// Mixture of agents: proposers answer in parallel; the aggregator writes one answer keeping the best of them.
let merged = mixture_of_agents(&[a.clone(), b.clone(), c.clone()], &chair, "Which database?", 2, RunOptions::new()).await?;
println!("{}", merged.output);
for (who, said) in &merged.answers { println!("{who}: {said}"); }
for (who, why) in &merged.failures { eprintln!("{who} failed: {why}"); }

// Council: same shape, but the chair reports the majority view and notes dissent.
let verdict = council(&[a.clone(), b.clone(), c.clone()], &chair, "Which database?", 2, RunOptions::new()).await?;

// Debate: debaters take turns for N rounds, each seeing everything said so far; the judge rules.
let ruling = debate(&[a, b], &chair, "Postgres vs SQLite for a small SaaS", 2, RunOptions::new()).await?;
println!("{}\n{} turns", ruling.ruling, ruling.transcript.len());
let _ = verdict;
```

`min_answers` is the number of successful proposers required (`MultiError::NoAnswers` if fewer). Use these for decisions where independent
samples reduce error (classification, review, estimation). They multiply cost by the panel size: panels of 3 with cheap models and a stronger
aggregator are the usual sweet spot.

## Swarm: handoffs

A `Swarm` is a set of specialists that hand a conversation to each other. Each member automatically gets a `transfer_to_<name>` tool for
every other member (argument: `context` — what the next agent needs to know). A successful transfer ends that member's run at once (no further
model call; its run is recorded as stopped by the hand-over). The first member is the entry point; `max_handoffs` (default 5) stops
ping-pong.

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, RunOptions};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_multi::{Member, Swarm};
use serde_json::json;

let triage = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::call("transfer_to_billing", json!({"context": "customer was double charged"}))])))
    .system_prompt("Route the customer to billing or tech.");
let billing = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("I have refunded the duplicate charge.")])))
    .system_prompt("You handle billing questions.");

let swarm = Swarm::new(vec![
    Member::new("triage", "Routes customers to the right specialist", triage),
    Member::new("billing", "Charges, invoices, refunds", billing),
])?
.max_handoffs(4);

let report = swarm.run("I was charged twice!", RunOptions::new()).await?;
println!("path: {:?}", report.path);                       // ["triage", "billing"]
println!("{}", report.report.text().unwrap_or_default());   // the last agent's answer
```

Members keep their own tools, models and limits; give each only what it needs (the billing agent has the refund tool, triage does not).
`swarm.agent("billing")` returns a built member (e.g. for direct tests).

## Shared state: `EventBus`, `Blackboard`, collaboration tools

For agents that work concurrently or over time and need to coordinate:

- **`EventBus`** — publish/subscribe by topic with a short history, so a late joiner can catch up. `publish(topic, from, payload)`, `subscribe(topic)` (a
  `tokio::sync::broadcast::Receiver<Message>`), `read(topic, after_seq, limit)`, `send_to(from, to, payload)` (a direct message on topic `to:<agent>`), `.history(n)` (default 100 per topic).
- **`Blackboard`** — shared key/value state with **optimistic concurrency**: `set(key, value, author, expected_version)` fails with `Conflict { key, expected, found }` if someone else wrote first, so two agents cannot silently overwrite each other (`Some(0)` = create only if absent; `None` overwrites). Versions are board-wide and never reused — a key removed and written again gets a new version, so a stale writer cannot clobber it. `get`, `keys`, `remove`.

```rust
use ruxiq_multi::{Blackboard, EventBus};
use serde_json::json;

let bus = EventBus::new().history(50);
let mut inbox = bus.subscribe("findings");
bus.publish("findings", "researcher", json!({"fact": "Rust 1.0 shipped in 2015"}));
let message = inbox.recv().await?;
println!("#{} from {}: {}", message.seq, message.from, message.payload);
let catch_up = bus.read("findings", 0, 20);          // everything since seq 0, oldest first
assert_eq!(catch_up.len(), 1);

let board = Blackboard::new();
let v1 = board.set("plan", json!(["a", "b"]), "planner", None).unwrap();            // first write
let v2 = board.set("plan", json!(["a", "b", "c"]), "planner", Some(v1)).unwrap();   // guarded update
assert!(board.set("plan", json!([]), "other", Some(v1)).is_err());                  // stale version → Conflict
println!("v{v2} by {}", board.get("plan").unwrap().author);
```

`collaboration_tools(me, bus, board)` turns both into tools for an agent named `me`: `send_message`, `read_messages`, `board_read`, `board_write`, `board_keys` — the
author of every message and board write is fixed to `me`, so an agent cannot impersonate another.

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_multi::{collaboration_tools, Blackboard, EventBus};

let (bus, board) = (EventBus::new(), Blackboard::new());
let mut builder = Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).name("planner");
for tool in collaboration_tools("planner", bus.clone(), board.clone()) { builder = builder.tool(tool); }
let planner = builder.build()?;
```

The bus and board are in-process. For cross-process coordination, put the same interface over your database or queue.

## Registry: discovering agents

`AgentRegistry` is a cheap-to-clone directory of agents by name and capability, for systems where the set of agents is dynamic (plugins, tenants).

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_multi::AgentRegistry;

let registry = AgentRegistry::new();
let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).name("tax").build()?);
registry.register("tax", "Answers tax questions", ["tax", "finance"], agent);

for card in registry.with_capability("finance") { println!("{}: {}", card.name, card.description); }
let tool = registry.as_tool("tax");                 // Option<AgentTool>, described by its card
let same = registry.get("tax");
registry.remove("tax");
let _ = (tool, same, registry.cards());
```

## Adaptive routing: `AdaptiveAgent`

Most requests are easy. `AdaptiveAgent` classifies each request and runs it on the cheapest route that can handle it, **escalating** to the
next more capable route when a route fails:

| `RouteKind` | Meaning | Typical agent |
|---|---|---|
| `Direct` | Answer from the model alone | small model, no tools |
| `Knowledge` | Look things up (retrieval), then answer | RAG tool |
| `Action` | Use tools to do something | tool-equipped agent |
| `Planned` | Break into steps, then execute | `Mode::Plan` |
| `Team` | Several agents together | supervisor |

`Mode::Run` runs the agent normally; `Mode::Plan` uses `agent.run_plan`. Classifiers decide the route:

| Classifier | Cost | Notes |
|---|---|---|
| `RuleClassifier::new()` | free, instant | Counts complexity markers, action verbs, knowledge cues; extend with `.knowledge_cue("our policy")`, `.action_verb("deploy")`. |
| `LlmClassifier::new(llm)` | one short call | Any task; use a small model. |
| `HybridClassifier::new(rules, llm, threshold)` | usually free | Rules first; the model only when rule confidence < `threshold`. Recommended. |

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, RunOptions};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_multi::{AdaptiveAgent, HybridClassifier, Mode, RouteKind, RuleClassifier};

let cheap = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Paris.")]))).name("cheap").build()?);
let doer = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("done")]))).name("doer").build()?);
let classifier = Arc::new(HybridClassifier::new(RuleClassifier::new().action_verb("deploy"), Arc::new(ScriptedLlm::new(vec![])), 0.6));

let adaptive = AdaptiveAgent::new(classifier)
    .route(RouteKind::Direct, cheap, Mode::Run)
    .route(RouteKind::Action, doer.clone(), Mode::Run)
    .route(RouteKind::Planned, doer, Mode::Plan)
    .escalate_on_failure(true);             // default: a failing route moves to the next more capable one

let report = adaptive.run("What is the capital of France?", RunOptions::new()).await?;
println!("route {:?} because {} ({} tokens, escalations: {:?})", report.route, report.reason, report.total_tokens, report.escalations);
println!("{}", report.text().unwrap_or_default());
```

Only routes you define are available; a classification of a route you did not define falls to the nearest defined one. `report.escalations` lists
`(route, why it fell short)` for audit, and `total_tokens` sums every attempt. Implement `Classifier` (`async fn classify(task, available) -> Classification { route, confidence, reason }`) for your own logic — for example a trained model or a lookup on tenant plan.

## Errors

`MultiError`: `Agent(AgentError)` (invalid call/config), `Unfinished { agent, status }` (a stage did not complete: failed, waiting approval, limit),
`Setup(msg)` (empty swarm, duplicate member names, no routes), `NoAnswers` (fewer than `min_answers` succeeded).

## Production notes

- **Start with one agent.** Add agents when evals show a gain; every hop adds latency, cost and failure modes.
- **Cap everything**: `max_depth`, `max_handoffs`, per-agent `max_steps`/`max_total_tokens`/`max_cost`, and an overall timeout (use a `RunControl` + `tokio::time::timeout`).
- **Least privilege per agent.** Specialists should hold only their tools; put dangerous tools behind approval on the agent that owns them, and use `spec.permissions` on `AgentTool` to control who may call whom.
- **Put cheap models on the cheap paths** and a stronger one only on the aggregator/planner/chair.
- **Don't trust inter-agent text more than user text.** One agent's output is another's prompt: guard them the same way (`ruxiq-sec`), especially when any agent ingests web or document content.
- **Trace it**: the shared `RunOptions` carry the trace context, so the OTLP exporter shows sub-agent runs nested under their parent.
