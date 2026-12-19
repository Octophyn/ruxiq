# `ruxiq-graph` — stateful agent graphs

Nodes read and update a shared, typed state; edges branch, fan out, join and loop. Every step can be saved, which gives conversations (threads), recovery after a crash, questions to people,
time travel and forks.

- Crate: `ruxiq-graph` · umbrella feature: `graph` (`graph-sqlite`, `graph-memory`)
- Cargo features: `sqlite` (`SqliteCheckpoints`), `memory` (long-term memory in nodes)
- Depends on: `ruxiq-agent`, `ruxiq-models`, `ruxiq-tools`, `ruxiq-macros`
- Graphs in configuration files: `config.md`; over HTTP: `serve.md`; over gRPC: `grpc.md`
- Runnable examples: `crates/ruxiq-graph/examples/graph_*.rs` (no model needed)

**Graph or workflow?** Use `ruxiq-workflow` for a fixed sequence of steps without cycles (approvals, compensation, retries of parts). Use a graph when the path depends on what happens: agents that loop, hand over to each
other, or talk with a person over many turns.

## Contents

1. [A first graph](#a-first-graph)
2. [State and reducers](#state-and-reducers)
3. [Nodes](#nodes)
4. [Edges, branches, fan-out, joins](#edges-branches-fan-out-joins)
5. [Threads and checkpoints](#threads-and-checkpoints)
6. [Questions to people: interrupts](#questions-to-people-interrupts)
7. [Failures, retries and side effects](#failures-retries-and-side-effects)
8. [Time travel and forks](#time-travel-and-forks)
9. [Subgraphs](#subgraphs)
10. [Streaming](#streaming)
11. [Memory across threads](#memory-across-threads)
12. [Ready-made graphs](#ready-made-graphs)
13. [Your own parts](#your-own-parts)
14. [Serving](#serving)
15. [Errors](#errors)
16. [Production notes](#production-notes)

## A first graph

```rust,items
use std::sync::Arc;

use ruxiq_graph::{
    Command, END, GraphState, GraphStatus, InMemoryCheckpoints, NodeCtx, RunConfig, START, StateGraph,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Clone, Default, Serialize, Deserialize, GraphState)]
struct Review {
    topic: String,
    draft: String,
    #[reducer(append)]
    notes: Vec<String>,
}

async fn review() -> ruxiq_graph::Result<()> {
    let graph = StateGraph::<Review>::new("review")
        .node("write", |s: Review, _ctx| async move {
            Ok(Review::update().draft(format!("About {}", s.topic)))
        })
        .node("approve", |s: Review, ctx: NodeCtx| async move {
            let ok: bool = ctx.interrupt(json!({ "publish?": s.draft }))?;
            let update = Review::update().notes(vec![format!("approved: {ok}")]);
            Ok(Command::update(update).goto(if ok { END } else { "write" }))
        })
        .edge(START, "write")
        .edge("write", "approve")
        .checkpoints(Arc::new(InMemoryCheckpoints::new()))
        .compile()?;

    let thread = RunConfig::thread("article-1");
    let run = graph.invoke_with(Review::update().topic("rust"), thread.clone()).await?;
    assert_eq!(run.status, GraphStatus::Interrupted);
    let run = graph.resume(true, thread).await?;
    assert_eq!(run.state.notes, ["approved: true"]);
    Ok(())
}
```

`compile` checks the graph: unknown names, nodes nothing leads to, a missing start. A run goes in **steps**: all nodes that are due run at the same time (up to `max_concurrency`, default 16), each on the state as it was when
the step began; then their updates are combined and the next nodes are chosen. `recursion_limit` (default 25 steps per run) stops a graph that never ends.

## State and reducers

`#[derive(GraphState)]` generates `<Name>Update` (every field optional) and `Name::update()`, with one setter per field. A field's **reducer** says how an update is combined with the value:

| Attribute | Effect |
|---|---|
| none, or `#[reducer(replace)]` | The update becomes the value. Two nodes of one step may not both write it: the run fails with `GraphError::Conflict` instead of picking one. |
| `#[reducer(append)]` | Adds to the end (`Vec`, `String`, `VecDeque`, or your type with `Append`). |
| `#[reducer(merge)]` | Adds entries (maps and sets, or your type with `Merge`). |
| `#[reducer(add)]` | `+=`. |
| `#[reducer(with = path)]`, `#[reducer(with = path, update = Type)]` | Your function `fn(&mut Field, Type)`. |

`overwrite_<field>` on the update replaces the value whatever the reducer. `#[graph(messages)]` marks the `Vec<Message>` field that `AgentNode::chat`, `ModelNode` and `ToolsNode` talk in (`HasMessages`);
`prebuilt::ChatState` is a ready-made state with one.

When the fields are only known at run time use `JsonState`, as graphs from configuration files do:

```rust
use ruxiq_graph::{JsonState, JsonUpdate, NodeCtx, Reducer, START, StateGraph};

let start = JsonState::new().field("log", Reducer::Append).value("topic", "rust");
let graph = StateGraph::starting_with("notes", start)
    .node("note", |s: JsonState, _: NodeCtx| async move {
        Ok(JsonUpdate::default().set("log", vec![format!("read about {}", s.get("topic"))]))
    })
    .edge(START, "note")
    .compile()?;
graph.invoke(JsonUpdate::default()).await?;
```

## Nodes

A node is an async function from the state (a copy) and a `NodeCtx` to an update, a `Command` (an update and where to go), or nothing (`()`).

| Node | Does |
|---|---|
| `.node(name, \|state, ctx\| async { … })` | Any async Rust. |
| `AgentNode::new(agent, input, output)` | Runs a `ruxiq-agent` agent: `input(&state, &ctx)` makes the prompt, `output(&state, report)` the update. |
| `AgentNode::chat(agent)` | The agent continues the conversation in the state. `chat_field(agent, "messages")` for a `JsonState`. |
| `ModelNode::new(llm)` | One model call on the conversation, streaming tokens. |
| `ToolsNode::new(registry)` | Runs the tool calls of the last message; those that need approval interrupt the graph. |
| `ToolNode::new(registry, "tool", args, output)` | Calls one tool. |
| `Subgraph::new(graph, input, output)`, `Subgraph::shared(graph)` | Runs another graph. |
| your own `impl Node<S>` | `.add_node(name, node)`. |

An agent in a node keeps everything it has elsewhere: limits, guards, approvals (which interrupt the graph), recovery. Agents and tools act for the run's `Principal` (`RunConfig::principal`).

`.options(name, NodeOptions::new().retry(policy).retry_if(f).timeout(limit))` sets retries and a time limit per node.

## Edges, branches, fan-out, joins

| Call | Meaning |
|---|---|
| `.edge(a, b)` | `b` runs after `a`. Several edges from one node start parallel branches. |
| `.route(a, \|s\| next)`, `.route_to(a, [targets], \|s\| next)` | Decide from the state. With `route_to` the possible targets are checked and drawn. |
| `.join([a, b], c)` | `c` runs once, after both, even when they finish in different steps. |
| `Next::to(n)`, `Next::all([..])`, `Next::end()` | What a router or `Command::goto` returns; a plain name works too. |
| `Next::send(n, item)`, `Next::send_each(n, items)` | Map-reduce: run `n` once per item; the node reads it with `ctx.item()?`. |

```rust,items
use std::collections::BTreeMap;

use ruxiq_graph::{GraphState, Next, NodeCtx, START, StateGraph};
use serde::{Deserialize, Serialize};

#[derive(Clone, Default, Serialize, Deserialize, GraphState)]
struct Words {
    documents: Vec<String>,
    #[reducer(merge)]
    counts: BTreeMap<String, usize>,
}

async fn count() -> ruxiq_graph::Result<()> {
    let graph = StateGraph::<Words>::new("words")
        .node("count", |_, ctx: NodeCtx| async move {
            let text: String = ctx.item()?;
            let n = text.split_whitespace().count();
            Ok(Words::update().counts(BTreeMap::from([(text, n)])))
        })
        .route_to(START, ["count"], |s: &Words| Next::send_each("count", s.documents.clone()))
        .compile()?;
    let run = graph.invoke(Words::update().documents(vec!["a b".into(), "c".into()])).await?;
    assert_eq!(run.state.counts.len(), 2);
    Ok(())
}
```

Updates of one step are combined in the order the nodes were started, not the order they finished, so results are repeatable. `graph.mermaid()` draws the graph.

## Threads and checkpoints

With a `CheckpointStore` and `RunConfig::thread(id)` the state is saved after every step. The next `invoke_with` in the thread combines its input with the state so far: that is a conversation.

| Store | Use |
|---|---|
| `InMemoryCheckpoints` | Tests, development. |
| `SqliteCheckpoints::open(path)` (feature `sqlite`) | One host. |
| `PostgresStore` (`ruxiq-store-postgres`) | Any number of hosts. |
| your own `CheckpointStore` | Check it with `ruxiq_testkit::conformance::checkpoint_store`. |

A thread belongs to the caller: the key is graph + tenant + subject + thread id, so two users with a thread `1` have two threads and cannot see each other's. `state`, `history`, `threads`, `update_state`, `fork_thread` and `delete_thread` take the
same `RunConfig` (or owner).

When two runs work on one thread at the same time, only one can save the next step; the other ends with `GraphError::Concurrent`. History is never mixed.

## Questions to people: interrupts

`ctx.interrupt(payload)?` stops the run and saves it. `graph.resume(answer, cfg)` continues it, in this process or another, at any later time. **The node then starts again from the top** and `interrupt` returns the answer, so:

- do what must not be repeated after the question, or inside `ctx.once("key", async { … })`, which keeps its result;
- ask questions in the same order each time, or name them with `interrupt_keyed` when they are asked in a loop or only sometimes.

An answer that does not fit the expected type is not accepted: the question stays open, with `rejected` saying why. With several questions open (parallel nodes) answer by id with `resume_many`.

Tool calls that need approval, in `ToolsNode` and in agents, interrupt with `{"kind": "approval", "requests": [...]}`. Answer `true`, `false`, or a decision per call (`[{"call_id": …, "decision": "approve" | "deny" | "approve_with", …}]`); anything unclear approves nothing.

`.interrupt_before([nodes])` and `.interrupt_after([nodes])` pause without a question; go on with `continue_run`.

## Failures, retries and side effects

When a node fails for good the run returns `GraphError::Node` and the thread stays at that step: nodes of the step that succeeded keep their results, and `continue_run` runs only what is missing. The same holds after a crash or a cancel
(`RunConfig::cancel`). A node can therefore run more than once: make side effects idempotent (use `ctx.task_id()` as the key) or put them in `ctx.once`.

## Time travel and forks

```rust,ignore
let history = graph.history(&thread, None, 20).await?;          // newest first
let past = thread.clone().checkpoint(&history[2].checkpoint_id);
graph.continue_run(past.clone()).await?;                        // run again from there
graph.update_state(&past, State::update().topic("crabs"), Some("topic")).await?;   // as if the node `topic` had said this
graph.continue_run(thread.clone()).await?;                      // carry on from the change
graph.fork_thread(&past, "copy").await?;                        // or try it on a copy
```

Nothing is erased: runs from the past add new checkpoints. The full program is `examples/graph_time_travel.rs`.

## Subgraphs

`Subgraph::shared(graph)` for the same state; `Subgraph::new(graph, input, output)` for another one. Interrupts in a subgraph, at any depth, reach the caller of the outer graph and are answered there, and a subgraph continues where it stopped.
Only the outer graph needs a checkpoint store: a subgraph's progress is kept with the node that runs it.

## Streaming

`graph.stream(input, cfg.modes([...]))` gives `GraphEvent`s; `finish()` gives the result.

| `StreamMode` | Events |
|---|---|
| `Updates` (default) | What each node changed. |
| `Values` | The whole state after every step. |
| `Messages` | Text (and reasoning) from models, piece by piece, and `ctx.emit_text`. |
| `Custom` | `ctx.emit(json)`. |
| `Debug` | Tasks, retries, checkpoints, agent events. |

Interrupts are sent in every mode. Events from subgraphs carry the `path` of nodes they came through. Dropping the stream does not stop the run; cancel it with `RunConfig::cancel`.

## Memory across threads

A thread remembers itself. What should be known in *other* threads of the same user goes to `ruxiq-memory` (feature `memory`): give the graph a manager with `.memory(manager)` and use `ctx.memory()` with `ctx.memory_caller()`, which limits both
reading and writing to what the run's principal may see. See `examples/graph_memory.rs`.

## Ready-made graphs

They return a `StateGraph`, so you can add nodes, a store and interrupts before `compile`.

- `prebuilt::react_agent(name, ModelNode, ToolsNode)`: model, tools, model … until there is an answer. `prebuilt::wants_tools` is its routing test, for loops you wire yourself.
- `prebuilt::Supervisor::new(name, agent).worker(name, description, agent).graph()?`: a lead hands tasks to workers; tasks given in one turn run at the same time.
- `prebuilt::Swarm::new(name).member(name, description, agent).graph()?`: peers hand the conversation to each other; the thread remembers who is talking.

### Workflows: sequential, parallel, loop

Agents run in a fixed pattern, as graphs over `prebuilt::FlowState` (the conversation plus a map of named `values`). An
agent with an `output_key` stores its answer under that key, and every agent's instructions are filled from the values
(`{key}`, `{key?}`), so agents hand results to one another by name.

| Workflow | Runs |
|---|---|
| `Sequential::new(name).agent(a).agent(b).graph()?` | the agents one after another; the last answer is the result |
| `Parallel::new(name).agent(a).agent(b).graph()?` | the agents at the same time on the same conversation; every answer is added |
| `Loop::new(name).agent(a).agent(b).max_rounds(n).graph()?` | the agents in order, round after round, until one calls the `exit_loop()` tool or `n` rounds have run |

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_graph::prebuilt::{exit_loop, FlowState, Loop, Sequential};
use ruxiq_testkit::{Reply, ScriptedLlm};
use serde_json::{json, Map};

let researcher = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("solar is cheap")])))
    .name("researcher")
    .system_prompt("Research {topic}.")
    .output_key("findings")
    .build()?;
let writer = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("An essay.")])))
    .name("writer")
    .system_prompt("Write about {topic} using: {findings}")
    .build()?;
let report = Sequential::new("report")
    .agent(Arc::new(researcher))
    .agent(Arc::new(writer))
    .graph()?
    .compile()?;
let mut values = Map::new();
values.insert("topic".into(), json!("energy"));
let run = report.invoke(FlowState::say_with("go", values)).await?;
assert_eq!(run.state.answer(), Some("An essay."));
assert_eq!(run.state.value("findings"), Some(&json!("solar is cheap")));

// a critic that ends the loop when the draft is good enough
let critic = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::call("exit_loop", json!({})), Reply::text("good")])))
    .name("critic")
    .tool(exit_loop())
    .build()?;
let drafter = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("draft")])))
    .name("drafter")
    .output_key("draft")
    .build()?;
let refine = Loop::new("refine").agent(Arc::new(drafter)).agent(Arc::new(critic)).max_rounds(5).graph()?.compile()?;
refine.invoke(FlowState::say("write a haiku")).await?;
```

Nodes are named after the agents, so names must differ. Workflows are ordinary graphs: nest them as subgraphs, add a
checkpoint store for threads, or add nodes before `compile` (for example a step after a `Parallel` that combines the
output keys). Without `max_rounds`, a loop is stopped by the graph's recursion limit.

### Hooks on model and tool nodes

`ModelNode::hook(h)` and `ToolsNode::hook(h)` run the same `Hook`s as agents (see [agent](agent.md#hooks)):
`before_model`/`after_model` around the model call, `before_tool`/`after_tool` around each tool call. `Replace`
answers instead of the model or the tool; `Abort` fails the node with `stopped by a hook: <reason>`. Tool hooks run
inside the node's `once` record, so a resumed thread does not run them twice for a call that already finished. Agents in
`AgentNode`s use their own hooks.

### Extensions

`RunConfig::extension(value)` attaches a value to one run, the way `RunOptions::extension` does for agents. Nodes read
it with `ctx.extension::<T>()`; it reaches the tools and hooks of `ToolsNode`s and the agents of `AgentNode`s. Use it
for per-request handles (a database pool, a tenant's client). Extensions are not saved in checkpoints, so pass them
again when you resume a thread.

```rust
use ruxiq_graph::prebuilt::FlowState;
use ruxiq_graph::{FnNode, NodeCtx, RunConfig, StateGraph, END, START};

struct Pool(&'static str);

let graph = StateGraph::<FlowState>::new("x")
    .add_node("n", FnNode::new(|_: FlowState, ctx: NodeCtx| async move {
        let pool = ctx.extension::<Pool>().map_or("none", |p| p.0);
        Ok(FlowState::say(pool))
    }))
    .edge(START, "n")
    .edge("n", END)
    .compile()?;
let run = graph.invoke_with(FlowState::say("go"), RunConfig::new().extension(Pool("primary"))).await?;
assert_eq!(run.state.messages[1].content, "primary");
```

## Your own parts

| You want | Implement or call | Check it with |
|---|---|---|
| a node kind | `Node<S>` | |
| a way to combine updates | `#[reducer(with = f)]`, `Reducer::custom(f)` | |
| a state type | `GraphState` by hand | |
| a checkpoint store | `CheckpointStore` | `conformance::checkpoint_store` (testkit feature `graph`) |
| a graph type to serve | `AnyGraph` | |
| nodes, routers, reducers for configuration files | `Catalog::graph_node`, `router`, `reducer` | |

## Serving

`Server::graph(graph)` (HTTP) and `GrpcServer::graph(graph)` offer threads, runs, streaming, state, history and forks. Both use `Threads`, which you can use in a server of your own. A message for a thread that is still running is handled by its `DoubleText`
policy: `reject` (default), `enqueue`, `interrupt` (stop the run, keep what it did) or `rollback` (stop it and undo it).

**What clients can do.** They see the whole state, and set only the fields in `.client_fields([...])` (all, if you do not call it); they can never overwrite past a reducer, raise the step limit, or (unless `graph_state_edits(true)`) edit a thread. Keep secrets and
decisions such as `approved` out of the client fields. A conversation field accepts messages with any role, so do not treat a `system` message in it as yours.

## Errors

| `GraphError` | When |
|---|---|
| `Invalid` | The graph does not compile. |
| `Request` | The call makes no sense here: input that does not fit, nothing to resume. |
| `NotFound` | No such graph, thread or checkpoint. |
| `Node { node, .. }` | A node failed; `continue_run` tries again. |
| `Conflict` | Two nodes of one step wrote a field without a combining reducer. |
| `BadTarget` | A router or command named a node that does not exist or was not declared. |
| `RecursionLimit` | Too many steps; `continue_run` allows as many again. |
| `Concurrent`, `Busy` | Another run is working on the thread. |
| `NoStore`, `Store` | A thread without a checkpoint store; the store failed. |

## Production notes

- **Durable store.** `InMemoryCheckpoints` forgets threads at restart. Use SQLite on one host, PostgreSQL on several.
- **Checkpoints grow** with the size of the state times the number of steps. Keep big documents elsewhere and references in the state, and delete threads you no longer need (`delete_thread`).
- **Changing the state type** while threads exist: new fields need `#[serde(default)]` (a `JsonState` fills them in by itself); renaming a field loses its value. Renaming a node strands threads waiting at it.
- **Limits.** Keep `recursion_limit` tight, and put limits on agents in nodes: the graph's limit counts steps, not tokens or money.
- **Queued messages** (`enqueue`) wait in memory and are lost if the process stops. Cancelling and the double-text policy work within one process; across processes the store guarantees that only one run advances a thread.
