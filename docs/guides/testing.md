# Testing Ruxiq applications

How to test what you build on Ruxiq, from a single tool to a whole deployed service, without calling a real model. Every Rust sample here is compile-checked.

## Contents

1. [The layers](#the-layers)
2. [Setup](#setup)
3. [Tools](#tools)
4. [Agents with a scripted model](#agents-with-a-scripted-model)
5. [Approvals and resuming](#approvals-and-resuming)
6. [Identity and tenants](#identity-and-tenants)
7. [Workflows](#workflows)
8. [Graphs](#graphs)
9. [Retrieval and memory](#retrieval-and-memory)
10. [A whole program over HTTP](#a-whole-program-over-http)
11. [Your own components: conformance suites](#your-own-components-conformance-suites)
12. [Quality gates with `ruxiq-eval`](#quality-gates-with-ruxiq-eval)
13. [Tests against real services](#tests-against-real-services)
14. [Continuous integration](#continuous-integration)
15. [Checklist](#checklist)

## The layers

| Layer | What it proves | Model | Speed |
|---|---|---|---|
| Tool unit tests | the tool's logic, schema and policies | none | ms |
| Agent tests | the loop: which tools are called, in what order, with what result | `ScriptedLlm` | ms |
| Workflow and graph tests | routing, retries, approvals, resume after a crash | `ScriptedLlm` or none | ms |
| Conformance suites | your custom store, model, tool or guard behaves like the built-ins | yours | seconds |
| End-to-end | config, server, auth and wiring | `ModelServer` | seconds |
| Evaluation | answer quality and process with a **real** model | real | minutes |

Most tests belong in the first three layers. They're deterministic and need no network, so run them on every commit.

## Setup

```toml,cargo
[dev-dependencies]
ruxiq-testkit = { version = "0.1", features = ["tools", "runs"] }
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

Turn on only the `ruxiq-testkit` features you need (the list is in [testkit.md](../modules/testkit.md#conformance-suites)). Keep `ruxiq-testkit` in `[dev-dependencies]` only: nothing in it belongs in a production binary.

## Tools

Call a tool directly to test its logic, or through a `ToolRegistry` to also test schema validation, permissions and limits, exactly as an agent would call it.

```rust
use std::sync::Arc;
use ruxiq_tools::{FnTool, Principal, Tool, ToolContext, ToolError, ToolRegistry};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize, JsonSchema)]
struct Refund {
    /// Order number.
    order_id: u64,
}

let refund = FnTool::new("refund", "Refunds an order.", |a: Refund| async move { Ok::<_, ToolError>(format!("refunded {}", a.order_id)) })
    .permission("orders:refund");

// 1. The logic, directly:
let out = refund.call(&ToolContext::default(), json!({"order_id": 7})).await?;
assert_eq!(out.value, "refunded 7");

// 2. The whole pipeline: the schema is enforced before the tool runs ...
let registry = ToolRegistry::new();
registry.register(Arc::new(refund))?;
let admin = ToolContext::default().with_principal(Principal::anonymous().grant("orders:refund"));
let bad = registry.execute("refund", json!({"order_id": "seven"}), &admin).await;
assert!(matches!(bad, Err(ToolError::InvalidInput(_))));

// ... and permissions are checked.
let nobody = ToolContext::default().with_principal(Principal::anonymous());
let denied = registry.execute("refund", json!({"order_id": 7}), &nobody).await;
assert!(denied.is_err());
```

For tools made with `#[tool]`, call `<name>_tool()` the same way. The original function is still there, so you can test the plain logic too ([macros.md](../modules/macros.md)).

## Agents with a scripted model

`ScriptedLlm` plays back the replies you give it, in order, and records every prompt it received. If the agent asks for more replies than you scripted, the test fails, so a loop that runs too long fails loudly.

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, RunStatus};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, ToolError};
use serde_json::json;

let llm = Arc::new(ScriptedLlm::new(vec![
    Reply::call("stock", json!({})).with_usage(120, 10), // step 1: the model asks for a tool
    Reply::text("We have 4 left.").with_usage(150, 8),   // step 2: it answers with the result
]));
let agent = Agent::builder(llm.clone())
    .tool(Arc::new(FnTool::new("stock", "Units in stock.", |_: NoArgs| async move { Ok::<_, ToolError>(4) })))
    .max_steps(4)
    .build()?;

let report = agent.run("how many are left?").await?;

// Outcome
assert_eq!(report.status, RunStatus::Completed);
assert_eq!(report.text(), Some("We have 4 left."));
// Process: two model calls, and the tool result reached the model on the second
assert_eq!(report.steps, 2);
assert_eq!(llm.calls(), 2);
let second = &llm.prompts()[1];
assert!(second.messages().iter().any(|m| m.content.contains('4')));
// Cost
assert_eq!(report.usage.total_tokens, 288);
```

Things worth scripting:

| Scenario | Script |
|---|---|
| A tool call | `Reply::call("name", json!({...}))` |
| Parallel tool calls | `Reply::calls(vec![("a", json!({})), ("b", json!({}))])` |
| A call to a tool that doesn't exist, or with bad arguments | the same; the agent sends the error back to the model, so script the model's next reply |
| A provider outage | `ScriptedLlm::new(..).then_fail("503")`, to test retries, fallback models and `continue_run` |
| Reasoning models | `Reply::text(..).with_reasoning("...")` |
| Token budgets and costs | `.with_usage(prompt, completion)` with `max_total_tokens` / `max_cost` on the agent |

Prefer checking **what happened** (status, tools called, the prompt the model saw) over exact wording. Wording belongs in evaluation with a real model.

## Approvals and resuming

A risky tool without an approver stops the run in `WaitingApproval`. The run state is plain data, so a test can serialise it, as a server would between requests, and resume it later.

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, Decision, RunOptions, RunState, RunStatus};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, Risk, ToolError};
use serde_json::json;

let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("delete_user", json!({})), Reply::text("Deleted.")]));
let agent = Agent::builder(llm)
    .tool(Arc::new(
        FnTool::new("delete_user", "Deletes the user.", |_: NoArgs| async move { Ok::<_, ToolError>("ok") }).risk(Risk::Dangerous),
    ))
    .build()?;

let report = agent.run("delete my account").await?;
assert_eq!(report.status, RunStatus::WaitingApproval);
let call_id = report.pending_approvals[0].call_id.clone();

// Round-trip the state through JSON, like a stateless server would.
let saved = serde_json::to_string(&report.state)?;
let state: RunState = serde_json::from_str(&saved)?;

let done = agent.resume(state, vec![(call_id, Decision::Approve)], RunOptions::new()).await?;
assert_eq!(done.text(), Some("Deleted."));
```

Also test `Decision::Deny { reason }` (the model should be told, and should not retry) and `Decision::ApproveWith { arguments }` (edited arguments are validated again).

## Identity and tenants

Run as a specific user to test permissions and tenant isolation. Tools, memory, caches and stores all receive the same `Principal`.

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, RunOptions};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, Principal, ToolContext, ToolError};
use ruxiq_tools::NoArgs;
use serde_json::json;

let whose = FnTool::with_context("whose", "The caller's tenant.", |ctx: ToolContext, _: NoArgs| async move {
    ctx.principal.tenant.clone().ok_or_else(|| ToolError::failed("no tenant"))
});
let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::call("whose", json!({})), Reply::text("done")])))
    .tool(Arc::new(whose))
    .build()?;

let acme = Principal::anonymous().tenant("acme").subject("ann");
let report = agent.run_with("whose data is this?", RunOptions::new().principal(acme)).await?;
assert!(report.is_completed());
```

For every store you add, write a test that saves data as tenant A and checks tenant B can't read, list or delete it. The built-in stores' conformance suites already check this.

## Workflows

A failing node isn't an `Err`: the run ends with `WorkflowStatus::Failed { node, error }`. Assert on the final state.

```rust
use ruxiq_workflow::{Engine, Node, Workflow, WorkflowStatus};
use serde_json::json;

let wf = Workflow::new("order")
    .compensate_on_failure() // undo finished nodes, newest first, when a later one fails
    .node(Node::task("reserve", |_| async { Ok(json!("held")) }).compensate(|_ctx, _output| async { Ok(()) }))
    .node(Node::task("charge", |_| async { Err::<serde_json::Value, _>("card declined".to_string()) }).after(["reserve"]));

let state = Engine::new().run(&wf, json!({})).await?;
assert!(matches!(&state.status, WorkflowStatus::Failed { node, .. } if node == "charge"));
```

To test crash recovery, run with a `FileStateStore` in a temporary directory, stop part-way (a node that waits on a channel you never send to, plus a timeout), then call `Engine::resume` with a fresh engine on the same directory. See [workflow.md](../modules/workflow.md).

## Graphs

Give a graph `InMemoryCheckpoints` and a thread id. You can then test interrupts and `resume`, and look at earlier checkpoints.

```rust,items
use std::sync::Arc;
use ruxiq_graph::{END, GraphState, GraphStatus, InMemoryCheckpoints, NodeCtx, RunConfig, START, StateGraph};
use serde::{Deserialize, Serialize};

#[derive(Clone, Default, Serialize, Deserialize, GraphState)]
struct Counter {
    #[reducer(add)]
    n: u32,
}

#[tokio::test]
async fn loops_until_three() -> ruxiq_graph::Result<()> {
    let graph = StateGraph::<Counter>::new("count")
        .node("inc", |_: Counter, _: NodeCtx| async move { Ok(Counter::update().n(1u32)) })
        .edge(START, "inc")
        .route("inc", |s: &Counter| if s.n < 3 { "inc" } else { END })
        .checkpoints(Arc::new(InMemoryCheckpoints::new()))
        .compile()?;
    let run = graph.invoke_with(Counter::update(), RunConfig::thread("t1")).await?;
    assert_eq!(run.status, GraphStatus::Completed);
    assert_eq!(run.state.n, 3);
    Ok(())
}
```

Agents in graph nodes use `ScriptedLlm` as above. Set a low `recursion_limit` in tests so a routing bug fails fast instead of looping 25 times.

## Retrieval and memory

`HashEmbedder` is deterministic: the same text always gives the same vector, and texts sharing words are close. It has no real semantic understanding, so test the **plumbing** (filters, tenancy, citations, re-ingest, deletion), not retrieval quality.

```rust
use std::sync::Arc;
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_rag::{InMemoryVectorStore, KnowledgeBase, Query};
use ruxiq_testkit::HashEmbedder;

let embedder = Arc::new(HashEmbedder::new(64));
let kb = KnowledgeBase::new(embedder.clone(), Arc::new(InMemoryVectorStore::new()))?;
let report = kb
    .ingest_documents(vec![Document::new(Source::new(SourceKind::Memory, "faq/refunds"), "Refunds take five days.")])
    .await;
assert!(report.is_success(), "{:?}", report.failures);

let hits = kb.search(&Query::new("refunds").top_k(1)).await?;
assert_eq!(hits[0].chunk.source.uri, "faq/refunds");

// Ingesting the same document again embeds nothing new.
let before = embedder.texts_embedded();
let again = kb
    .ingest_documents(vec![Document::new(Source::new(SourceKind::Memory, "faq/refunds"), "Refunds take five days.")])
    .await;
assert_eq!(again.chunks_unchanged, 1);
assert_eq!(embedder.texts_embedded(), before);
```

Measure retrieval **quality** with real embeddings and `ruxiq_rag`'s evaluation (recall@k, MRR) on a labelled set. See [rag.md](../modules/rag.md).

## A whole program over HTTP

`ModelServer` is a small OpenAI-compatible server on the loopback interface with fixed rules: a message gets `reply: <message>`, and `/call <tool> <json>` makes it ask for that tool. Point a config file at it to test your real binary, config, auth and routes.

```rust
use ruxiq_testkit::ModelServer;

let server = ModelServer::start()?;
let config = format!(
    "[agents.support.model]\nprovider = \"openai\"\nmodel = \"any\"\napi_key_env = \"TEST_KEY\"\nbase_url = \"{}\"\n",
    server.base_url()
);
// 1. write `config` to a temporary file
// 2. start your service or `ruxiq -c <file> serve` with TEST_KEY set in the child's environment
// 3. send HTTP requests and assert on the responses
let _ = config;
```

Use `ruxiq_testkit::pki` (feature `pki`) to create a throwaway certificate authority for TLS and mutual-TLS tests. **DEVELOPMENT ONLY - NOT SECURE FOR PRODUCTION**: these certificates are for tests only.

## Your own components: conformance suites

Implemented your own store, model provider, vector store, tool or guard? Run its conformance suite. If it passes, your component fits everywhere the built-in one does. The full table is in [testkit.md](../modules/testkit.md#conformance-suites), and a worked example in [extending.md](extending.md).

```rust,ignore
#[tokio::test]
async fn my_job_store_conforms() {
    ruxiq_testkit::conformance::job_store(|| async { MyJobStore::connect_to_an_empty_schema().await }).await;
}
```

Each call of the factory must return an **empty** store (a fresh schema, collection or temporary directory).

## Quality gates with `ruxiq-eval`

Scripted tests prove the wiring. Evaluation proves the agent does the job with a real model. Keep cases in a file, run them against the real model, and fail the build if the pass rate drops.

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_eval::{Case, Evaluator};
use ruxiq_testkit::{Reply, ScriptedLlm};

// In CI, build the agent with your real provider instead of ScriptedLlm.
let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Refunds take 5 working days.")]))).build()?);

let cases = vec![
    Case::new("refund timing", "How long do refunds take?")
        .tag("policy")
        .expect_contains("5 working days")
        .max_steps(3),
];
let report = Evaluator::new(agent).evaluate(&cases).await;
println!("{}", report.render());
assert!(report.all_passed());
```

Use eval-set files, LLM-as-judge checks, trajectory checks and baseline comparison (`ruxiq eval run … --baseline`) for regression gating. See [eval.md](../modules/eval.md).

## Tests against real services

Mark tests that need a real database, object store or model `#[ignore = "needs …"]` and run them on purpose:

```sh
cargo test -- --ignored                              # everything marked ignore
scripts/test-postgres.sh                             # this repository's PostgreSQL store tests in a throwaway container
```

Read connection strings and API keys **from environment variables** (`DATABASE_URL`, `OPENAI_API_KEY`, …) and skip with a clear message when they're missing. Never write a credential into a test file.

## Continuous integration

A pipeline that matches the layers above:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features            # tools, agents, workflows, graphs, conformance: no network
cargo test --workspace -- --ignored              # only in a job that has the services and secrets
ruxiq -c config/prod.toml check --build          # the production config builds (connects MCP, opens stores)
ruxiq -c config/prod.toml eval run evals/support.yaml --agent support --baseline evals/baseline.json   # nightly, real model
```

Tests that use real time (rate limits, leases, schedules) take seconds. Use the injectable clocks where a crate offers one.

## Checklist

- [ ] Every tool: happy path, bad arguments, permission denied, transient error retried.
- [ ] Every agent: the expected tool sequence, the step limit, a provider failure.
- [ ] Every risky tool: approval required; deny and approve-with-edits handled.
- [ ] Every store you wrote: its conformance suite, plus a cross-tenant test.
- [ ] Every workflow: success, a node failure (compensation ran), resume after a crash.
- [ ] Every graph: each route, interrupts and resume, the recursion limit.
- [ ] Config: `ruxiq check --build` in CI.
- [ ] Quality: an eval set with a baseline, run against the real model.
