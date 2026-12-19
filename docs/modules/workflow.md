# `ruxiq-workflow` — durable DAG workflows

Use a workflow when *you* know the steps and want them executed reliably — fan-out over items, branches, loops, human approvals, retries,
compensation — and use agents for the steps where a model should decide. Workflows and agents nest in both directions (an agent can be a
node; a workflow can be an agent's tool via `ruxiq-multi`).

For paths that depend on what happens (cycles, conversations, hand-overs between agents), use `ruxiq-graph` (`graph.md`).

- Crate: `ruxiq-workflow` · umbrella feature: `workflow`
- Depends on: `ruxiq-agent`, `ruxiq-tools`
- Declarative (YAML) workflows are in `ruxiq-config`; this document covers the Rust API.

## Contents

1. [Model](#model)
2. [A first workflow](#a-first-workflow)
3. [Node kinds](#node-kinds)
4. [Dependencies, conditions, trigger rules](#dependencies-conditions-trigger-rules)
5. [Retries, timeouts, failure tolerance](#retries-timeouts-failure-tolerance)
6. [Compensation (saga)](#compensation-saga)
7. [Human approval](#human-approval)
8. [State, persistence and resuming](#state-persistence-and-resuming)
9. [Control: pause, cancel, rollback, retry](#control-pause-cancel-rollback-retry)
10. [Events](#events)
11. [Errors](#errors)
12. [Production notes](#production-notes)

## Model

A `Workflow` is a directed acyclic graph of `Node`s. Each node has an id, optional dependencies (`after`), and produces a JSON `Value`
that later nodes read through `Ctx`. The `Engine` runs every node whose dependencies are satisfied, in parallel up to
`max_parallel` (default 8), and saves a `WorkflowState` — **plain, serialisable data** — after every node.

```text
        ┌── fetch_a ──┐
 start ─┤             ├── merge ── approve ── publish
        └── fetch_b ──┘                │
                                       └─(rejected)─► nothing downstream runs
```

Everything that matters about a run lives in `WorkflowState`, so a run can pause for days, survive a restart, move to another process, be
rolled back to an earlier node, or be partly retried.

## A first workflow

```rust
use ruxiq_workflow::{Engine, Node, Workflow, WorkflowStatus};
use serde_json::json;

let wf = Workflow::new("report")
    .node(Node::task("revenue", |_| async { Ok(json!(120)) }))
    .node(Node::task("costs", |_| async { Ok(json!(45)) }))
    .node(
        Node::task("profit", |ctx| async move {
            // Outputs of finished nodes are available by id. `get::<T>` deserialises; a type mismatch is a node failure.
            let revenue: i64 = ctx.get("revenue")?;
            let costs: i64 = ctx.get("costs")?;
            let tax_rate = ctx.input("tax_rate").and_then(|v| v.as_f64()).unwrap_or(0.0);
            Ok(json!(((revenue - costs) as f64 * (1.0 - tax_rate)) as i64))
        })
        .after(["revenue", "costs"]),
    );
wf.validate()?;                                     // duplicate ids, unknown dependencies, cycles, empty workflow

let state = Engine::new().run(&wf, json!({ "tax_rate": 0.25 })).await?;
assert_eq!(state.status, WorkflowStatus::Completed);
assert_eq!(state.output("profit"), Some(&json!(56)));
```

`run` validates the workflow first and returns `Err(WorkflowError::Invalid)` for a bad definition. A *node* failing is not an `Err`: the run
ends with `WorkflowStatus::Failed { node, error }` and the state tells you everything.

`Ctx` gives a node: `input(key)`, `inputs_as::<T>()`, `output(node)`, `outputs()`, `get::<T>(node)`, `run_id`, `inputs`, and a `cancel` token that long-running
steps should watch.

## Node kinds

All constructors return a `Node`; chain `.after`, `.when`, `.retry`, `.timeout`, `.compensate`, `.trigger`, `.allow_failure`.

| Constructor | Output | Use |
|---|---|---|
| `Node::task(id, \|ctx\| async { Ok(value) })` | the returned JSON | Any async Rust. Return `Err(String)` to fail. |
| `Node::map(id, \|ctx\| Ok(items), \|ctx, item\| async { … })` | array of results, in item order | Fan-out/fan-in. `.concurrency(n)` items at once; retry/timeout apply per item. |
| `Node::loop_until(id, max_iterations, \|ctx, i, prev\| async { Ok(LoopStep::…) })` | the `Done` value | Repeat until done (refine → check). `LoopStep::Continue(v)` carries `v` to the next round as `prev`; `Done(v)` ends. Hitting `max_iterations` fails the node. |
| `Node::agent(id, agent, \|ctx\| prompt)` | `{"text", "status", "tokens"}` | Run an agent. Fails unless the agent completed. |
| `Node::tool(id, registry, "tool", \|ctx\| args)` | the tool's output | Call a registered tool with arguments computed from earlier results. |
| `Node::subworkflow(id, Arc<Workflow>, \|ctx\| inputs)` | object of the child's node outputs | Compose workflows. The child restarts from the beginning when resumed and cannot contain approvals. |
| `Node::approval(id, \|ctx\| prompt)` | `{"approved": true, "note": …}` | Pause for a person. See [Human approval](#human-approval). |

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_workflow::{Engine, LoopStep, Node, Workflow};
use serde_json::json;

let summariser = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("short summary")]))).build()?);

let wf = Workflow::new("showcase")
    // fan-out over inputs, 4 at a time
    .node(
        Node::map(
            "squares",
            |ctx| Ok(ctx.input("numbers").and_then(|v| v.as_array().cloned()).unwrap_or_default()),
            |_ctx, item| async move { Ok(json!(item.as_i64().unwrap_or(0).pow(2))) },
        )
        .concurrency(4),
    )
    // an agent as a step; the prompt is computed from earlier outputs
    .node(
        Node::agent("summary", summariser, |ctx| format!("Summarise these numbers: {}", ctx.output("squares").unwrap()))
            .after(["squares"]),
    )
    // iterate until good enough
    .node(
        Node::loop_until("refine", 5, |_ctx, round, previous| async move {
            let draft = previous.and_then(|v| v.as_i64()).unwrap_or(0) + 10;
            if round >= 2 { Ok(LoopStep::Done(json!(draft))) } else { Ok(LoopStep::Continue(json!(draft))) }
        })
        .after(["summary"]),
    );

let state = Engine::new().run(&wf, json!({ "numbers": [1, 2, 3] })).await?;
println!("{:?}", state.outputs());
```

## Dependencies, conditions, trigger rules

- `.after(["a", "b"])` — runs after all listed nodes are *done* (what that means for failures is the trigger rule).
- `.when(|ctx| bool)` — evaluated when the node becomes ready; false ⇒ the node is **Skipped** (with a reason), and that counts as a non-success for its dependents.
- `.trigger(TriggerRule)` — when to run given how dependencies ended:

| `TriggerRule` | Runs when |
|---|---|
| `AllSuccess` (default) | every dependency succeeded; if any failed or was skipped, this node is skipped. |
| `AnySuccess` | at least one dependency succeeded (branch joins). |
| `AllDone` | all dependencies finished, whatever the outcome (cleanup, notifications). |

```rust
use ruxiq_workflow::{Engine, Node, TriggerRule, Workflow};
use serde_json::json;

let wf = Workflow::new("branches")
    .node(Node::task("score", |ctx| async move { Ok(json!(ctx.input("score").and_then(|v| v.as_i64()).unwrap_or(0))) }))
    .node(Node::task("fast_path", |_| async { Ok(json!("auto-approved")) }).after(["score"]).when(|ctx| ctx.get::<i64>("score").unwrap_or(0) >= 80))
    .node(Node::task("slow_path", |_| async { Ok(json!("needs review")) }).after(["score"]).when(|ctx| ctx.get::<i64>("score").unwrap_or(0) < 80))
    .node(Node::task("decision", |ctx| async move { Ok(ctx.output("fast_path").or(ctx.output("slow_path")).cloned().unwrap_or_default()) })
        .after(["fast_path", "slow_path"])
        .trigger(TriggerRule::AnySuccess))
    .node(Node::task("audit_log", |_| async { Ok(json!("logged")) }).after(["decision"]).trigger(TriggerRule::AllDone));

let state = Engine::new().run(&wf, json!({ "score": 92 })).await?;
assert_eq!(state.output("decision"), Some(&json!("auto-approved")));
```

## Retries, timeouts, failure tolerance

```rust
use std::time::Duration;
use ruxiq_tools::RetryPolicy;
use ruxiq_workflow::Node;
use serde_json::json;

let flaky = Node::task("call_partner", |_| async { Ok(json!("ok")) })
    .retry(RetryPolicy::exponential(4, Duration::from_millis(500)))   // up to 4 attempts, exponential backoff
    .timeout(Duration::from_secs(20))                                  // per attempt
    .allow_failure();                                                  // a failure here does not fail the workflow
```

- A node that exhausts its attempts is `Failed`; the workflow ends `Failed { node, error }` (after letting running nodes finish) unless the node `allow_failure()`. Dependents of an allowed failure are skipped under the default trigger and run under `AllDone` / `AnySuccess`.
- Retries are *your* policy here: the engine does not know whether a task is idempotent. Retry only idempotent work, or make it idempotent with keys.
- For `map` nodes, retry and timeout apply **per item**.

## Compensation (saga)

Some steps have side effects that must be undone if a later step fails. Give such nodes a `.compensate(|ctx, output| async { … })` (it receives the node's own output) and enable
`compensate_on_failure()` on the workflow: when a node fails, the already-succeeded nodes are compensated **newest first**, and recorded in `WorkflowState::compensated`.

```rust
use ruxiq_workflow::{Engine, Node, Workflow, WorkflowStatus};
use serde_json::json;

let wf = Workflow::new("order")
    .compensate_on_failure()
    .node(Node::task("reserve_stock", |_| async { Ok(json!({"reservation": "r-1"})) })
        .compensate(|_ctx, out| async move { println!("releasing {}", out["reservation"]); Ok(()) }))
    .node(Node::task("charge_card", |_| async { Ok(json!({"charge": "c-1"})) })
        .after(["reserve_stock"])
        .compensate(|_ctx, out| async move { println!("refunding {}", out["charge"]); Ok(()) }))
    .node(Node::task("ship", |_| async { Err("carrier unavailable".to_string()) }).after(["charge_card"]));

let state = Engine::new().run(&wf, json!({})).await?;
assert!(matches!(state.status, WorkflowStatus::Failed { .. }));
assert_eq!(state.compensated, vec!["charge_card", "reserve_stock"]);
```

Compensations should be idempotent. A failing compensation is logged (`tracing` error) and the remaining ones still run; the node is then *absent* from `compensated`, so compare `completion_order` with `compensated` to find what still needs manual cleanup.

## Human approval

`Node::approval` stops the run in `WaitingApproval` without holding any resources. Any process can answer later:

```rust
use ruxiq_workflow::{ApprovalDecision, Engine, InMemoryStateStore, Node, StateStore, Workflow, WorkflowControl, WorkflowStatus};
use serde_json::json;
use std::sync::Arc;

let store = Arc::new(InMemoryStateStore::new());
let engine = Engine::new().store(store.clone());
let wf = Workflow::new("publish")
    .node(Node::task("draft", |_| async { Ok(json!("Hello world")) }))
    .node(Node::approval("sign_off", |ctx| format!("Publish this? {}", ctx.output("draft").unwrap())).after(["draft"]))
    .node(Node::task("publish", |_| async { Ok(json!("published")) }).after(["sign_off"]));

let mut state = engine.run(&wf, json!({})).await?;
assert_eq!(state.status, WorkflowStatus::WaitingApproval);
for (node, prompt) in state.waiting_approval() { println!("{node} waits: {prompt}"); }

// Later — a web handler, another process — load the state, record the decision, resume:
let run_id = state.run_id.clone();
let mut state = store.load(&run_id).await?.expect("saved after every node");
engine.resolve_approval(&mut state, "sign_off", ApprovalDecision::Approve { note: Some("looks good".into()) }).await?;
let state = engine.resume(&wf, state, WorkflowControl::new()).await?;
assert_eq!(state.status, WorkflowStatus::Completed);
```

`ApprovalDecision::Reject { reason }` fails the approval node (`rejected: <reason>`); on resume the run ends `Failed` at that node and nothing downstream runs (those nodes stay `Pending`; mark the approval node `allow_failure()` if a rejection should let downstream `AllDone`/`AnySuccess` nodes continue). The approval's output
(`{"approved": …, "note": …}`) is readable by later nodes. For *tool-call* approvals inside an agent, use the agent's approval policy instead.

## State, persistence and resuming

`WorkflowState { run_id, workflow, inputs, status, nodes, completion_order, compensated }`; each `NodeState` records its `NodeStatus` (`Pending`,
`Running`, `Succeeded`, `Failed{error}`, `Skipped{reason}`, `WaitingApproval{prompt}`), output, attempts and timing. `WorkflowStatus`: `Running`, `Completed`,
`Failed{node,error}`, `Cancelled`, `Paused`, `WaitingApproval`; `is_finished()` tells you if anything more can happen.

A `StateStore` (`save`, `load`, `list`) is called **after every node** (check your own with `ruxiq_testkit::conformance::state_store`). If a save fails, the run starts nothing new: running nodes finish, and the run ends `Failed` with an error saying progress could not be saved — work done after a failed save would be repeated after a crash, since nothing records it. Fix the store and `resume`. `resolve_approval` returns `Err(Store)` when it cannot save the decision (the decision is still in the state you hold, so saving it again or resuming works):

| Store | |
|---|---|
| `InMemoryStateStore` | Tests, single-process. |
| `FileStateStore::open(dir)` | One JSON file per run, replaced atomically and flushed to disk (file and directory) before the save returns, so a crash or power cut leaves the old state or the new one. |

```rust
use std::sync::Arc;
use ruxiq_workflow::{Engine, FileStateStore, StateStore, Workflow, WorkflowControl};

let store = Arc::new(FileStateStore::open("./workflow-runs").await?);
let engine = Engine::new().store(store.clone());

// After a crash or deploy: find unfinished runs and carry on. Nodes that were Running when the process died
// run again from the start — keep tasks idempotent.
let wf = Workflow::new("example");
for run_id in store.list().await? {
    if let Some(state) = store.load(&run_id).await? {
        if !state.status.is_finished() {
            let _ = engine.resume(&wf, state, WorkflowControl::new()).await?;
        }
    }
}
```

Implement `StateStore` to keep runs in your database. Because states are plain data you can also inspect or edit them (for example, fixing an
input and retrying) with ordinary serde.

## Control: pause, cancel, rollback, retry

`WorkflowControl` is a cheap, shareable handle passed to `run_with` / `resume`:

```rust
use ruxiq_workflow::{Engine, Node, Workflow, WorkflowControl, WorkflowStatus};
use serde_json::json;

let wf = Workflow::new("w").node(Node::task("a", |_| async { Ok(json!(1)) }));
let control = WorkflowControl::new();
let engine = Engine::new();
let run = {
    let (engine, wf, control) = (Engine::new(), Workflow::new("w").node(Node::task("a", |_| async { Ok(json!(1)) })), control.clone());
    tokio::spawn(async move { engine.run_with(&wf, json!({}), control).await })
};
control.pause();      // lets running nodes finish, starts no new ones → status Paused;   control.unpause() / resume() to go on
// control.cancel();  // abandons running nodes immediately (they run again on resume) → status Cancelled
let _ = (run.await, engine, wf);
```

- **`resume(wf, state, control)`** carries on a paused, cancelled, failed (after `retry_failed`) or crashed run. Nodes the definition has gained since the run started are added as pending; if the definition has *lost* a node the run has not finished (pending, running, failed or waiting for approval), `resume` returns `Err(State)` naming it rather than silently dropping owed work — resume with the definition the run started with.
- **`retry_failed(&mut state)`** turns failed nodes (and the skipped dependents they caused) back to pending so `resume` retries them.
- **`wf.rollback(&mut state, "node")`** rewinds to just before `node`: it and everything downstream become pending again and their outputs are discarded — change an input or fix a bug, then `resume`.
- `wf.downstream_of("node")` lists what a change would affect.

## Events

`Engine::observer(|event| …)` receives `WorkflowEvent::{NodeStarted{run_id,node}, NodeFinished{run_id,node,status,duration_ms}, Finished{run_id,status}}`. Keep the callback fast and non-blocking; forward to
your logging/metrics.

```rust
use ruxiq_workflow::{Engine, WorkflowEvent};

let engine = Engine::new().observer(|e| match e {
    WorkflowEvent::NodeFinished { node, status, duration_ms, .. } => println!("{node}: {status:?} in {duration_ms} ms"),
    WorkflowEvent::Finished { run_id, status } => println!("run {run_id} → {status:?}"),
    _ => {}
});
```

## Errors

`WorkflowError`: `Invalid(msg)` (bad definition: duplicate id, unknown dependency, cycle, empty), `State(msg)` (resuming a finished run, resuming with a definition that dropped unfinished nodes, answering an approval that is not pending, rolling back to an unknown node), `Store(msg)`.
Node failures are **data** in the state, not errors.

## Production notes

- **Idempotent tasks.** At-least-once is the only honest guarantee: a node interrupted by a crash or cancel runs again. Use idempotency keys with external systems.
- **Always attach a store** for anything long-running or approval-bearing, and run a resume loop at startup.
- **Bound everything**: `max_parallel`, per-node `timeout`, `loop_until` max iterations, `map` concurrency — a fan-out over 100k items should not open 100k connections.
- **Version workflows.** A persisted state refers to nodes by id; if you change the graph, old states may not fit. Put a version in the workflow name (`"onboarding-v2"`) and finish or migrate old runs before removing code.
- **Keep payloads small.** Outputs are stored in state after every node; pass references (ids, URLs) between nodes rather than megabytes of data.
- **Combine with the queue**: run workflows from `ruxiq-worker` jobs for retries, leases and scaling, and use `resume` when a worker dies mid-run.
