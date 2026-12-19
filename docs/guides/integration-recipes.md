# Integration recipes: using several crates together

Each module document explains one crate. This guide shows how the crates **plug into each other**, one recipe per common
combination. Every recipe compiles against the real crates (with `ScriptedLlm` and `HashEmbedder` standing in for real
models, so it also runs without a network). For a complete service that uses all of them at once, read the
[production guide](production-guide.md).

## Contents

1. [How the pieces connect](#1-how-the-pieces-connect)
2. [Agent + knowledge base (models, rag, agent)](#2-agent--knowledge-base)
3. [Agent + long-term memory (memory, agent)](#3-agent--long-term-memory)
4. [Agent + MCP servers (mcp, tools, agent)](#4-agent--mcp-servers)
5. [Agents calling agents (multi, a2a)](#5-agents-calling-agents)
6. [Agent served over HTTP with logins and metrics (serve, auth, obs)](#6-agent-served-over-http)
7. [Agent in the background (worker)](#7-agent-in-the-background)
8. [Agents inside a durable workflow (workflow, worker)](#8-agents-inside-a-durable-workflow)
9. [Agents inside a graph (graph, agent, rag)](#9-agents-inside-a-graph)
10. [Sessions and artifacts (session, agent)](#10-sessions-and-artifacts)
11. [Guardrails, cache and cost (sec, cache, obs)](#11-guardrails-cache-and-cost)
12. [Everything on PostgreSQL (store-postgres)](#12-everything-on-postgresql)
13. [From configuration (config, cli)](#13-from-configuration)
14. [Evaluation gate in CI (eval, testkit)](#14-evaluation-gate-in-ci)
15. [Choosing dependencies](#15-choosing-dependencies)

## 1. How the pieces connect

Almost every integration goes through one of five meeting points. Learn these and the rest follows:

| Meeting point | What it is | Who produces it | Who consumes it |
|---|---|---|---|
| `Arc<dyn LLM>` / `Arc<dyn EmbeddingModel>` | A model | `ruxiq-models` providers, `CachedLlm`, `Router`, your own | agents, RAG, memory, graph model nodes, eval judges |
| `Arc<dyn Tool>` / `ToolRegistry` | Something an agent can call | `FnTool`, `#[tool]`, built-ins, `McpTool`, `AgentTool`, `A2aTool`, knowledge-base and memory tools, plugins, OpenAPI | agents, graph tool nodes, workflow tool nodes, MCP server |
| `Arc<Agent>` | A configured agent | `Agent::builder`, `ruxiq-config` | serve, grpc, a2a, worker, workflow and graph nodes, multi patterns, session runner, eval |
| `Principal` | Who is acting (tenant, subject, permissions) | `ruxiq-auth`, `ApiKeys`, your code | every tool call, memory read, cache key, run owner, job |
| Stores (`RunStore`, `JobStore`, `StateStore`, `CheckpointStore`, `SessionStore`, `MemoryStore`, `VectorStore`, `Cache`…) | Where state lives | in-memory, files, SQLite, `PostgresStore`, your own | the crate that owns that state |

Rule of thumb: **build the agent once, then hand the same `Arc<Agent>` to whatever runs it** (a server, a worker pool, a
workflow node, a graph node). Behaviour, limits, guards and approvals are then the same everywhere.

## 2. Agent + knowledge base

`ruxiq-rag` turns a knowledge base into a tool (feature `agent-tool`); the agent decides when to search and cites what it
finds.

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_rag::{Filter, InMemoryVectorStore, KnowledgeBase};
use ruxiq_testkit::{HashEmbedder, Reply, ScriptedLlm};
use serde_json::json;

// 1. the knowledge base: embedder + vector store (use Ollama/OpenAI embeddings and SQLite/pgvector/Qdrant in production)
let kb = KnowledgeBase::new(Arc::new(HashEmbedder::new(64)), Arc::new(InMemoryVectorStore::new()))?;
let report = kb
    .ingest_documents(vec![
        Document::new(Source::new(SourceKind::Memory, "kb/refunds"), "Refunds are issued within 5 working days.").metadata("visibility", "public"),
    ])
    .await;
assert!(report.is_success(), "{:?}", report.failures);

// 2. a search tool over it, narrowed by a filter the model cannot change
let search = kb
    .tool("search_docs", "Search the help centre. Cite passages as [n].")
    .default_top_k(4)
    .scoped_to(Filter::eq("visibility", "public"));

// 3. the agent
let llm = Arc::new(ScriptedLlm::new(vec![
    Reply::call("search_docs", json!({"query": "refund time"})),
    Reply::text("Refunds take up to 5 working days [1]."),
]));
let agent = Agent::builder(llm).tool(Arc::new(search.into_agent_tool())).build()?;
let report = agent.run("How long do refunds take?").await?;
assert!(report.text().unwrap_or_default().contains("[1]"));
```

Without an agent, `RagAnswerer` answers a question directly from the knowledge base with citations
([rag](../modules/rag.md)).

## 3. Agent + long-term memory

Two ways to connect `ruxiq-memory` to an agent (feature `memory` of `ruxiq-agent`, `agent-tool` of `ruxiq-memory`):

- **`MemoryContext`** puts relevant memories into every prompt automatically.
- **`memory_tools`** let the model `remember`, `recall` and `forget` explicitly. They only touch the caller's own user and
  session scopes, so one user can never write what another user recalls.

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, MemoryContext, RunOptions};
use ruxiq_memory::{InMemoryStore, MemoryManager, memory_tools};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::Principal;

let memory = Arc::new(MemoryManager::new(Arc::new(InMemoryStore::new())));
let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("Noted: you prefer email.")]));
let agent = Agent::builder(llm)
    .context_provider(Arc::new(MemoryContext::new(memory.clone(), "support").limit(5)))
    .tools(memory_tools(memory, "support"))
    .build()?;
let alice = Principal::anonymous().subject("alice").tenant("acme");
agent.run_with("Please contact me by email.", RunOptions::new().principal(alice)).await?;
```

Memory is keyed by tenant and subject from the `Principal`, so pass one on every run ([memory](../modules/memory.md)).

## 4. Agent + MCP servers

MCP tools are ordinary `Tool`s, so the registry's permissions, timeouts, approvals and rate limits apply to them too.

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_mcp::{McpClient, McpServer, McpTool, StreamTransport};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::ToolRegistry;

// an in-process server for the example; in practice StdioConfig::new("mcp-server", [..]).spawn()? or HttpTransport::new(url)
let (c2s_r, c2s_w) = tokio::io::duplex(64 * 1024);
let (s2c_r, s2c_w) = tokio::io::duplex(64 * 1024);
tokio::spawn(Arc::new(McpServer::new(ToolRegistry::new()).name("files")).serve(c2s_r, s2c_w));
let client = Arc::new(McpClient::connect(Arc::new(StreamTransport::new(s2c_r, c2s_w)), "my-app").await?);

// the server's tools, prefixed so names cannot clash, in the agent's registry
let registry = ToolRegistry::new();
for tool in McpTool::all(client.clone(), "files_").await? {
    registry.register(tool)?;
}
let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("ok")]))).registry(registry).build()?;
let _ = agent;
```

Several servers: `McpHub` registers them all under `{server}__{tool}` names and refreshes the list when a server's tools
change. The other way round, `McpServer::new(registry)` exposes your tools to any MCP client ([mcp](../modules/mcp.md)).

## 5. Agents calling agents

**In the same process**, wrap an agent as a tool with `AgentTool` (`ruxiq-multi`). The delegate's tokens and cost count
against the caller's budget and its run is linked to the caller's.

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_multi::AgentTool;
use ruxiq_testkit::{Reply, ScriptedLlm};
use serde_json::json;

let researcher = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Rust 1.0: May 2015.")]))).name("researcher").build()?);
let manager = Agent::builder(Arc::new(ScriptedLlm::new(vec![
    Reply::call("researcher", json!({"task": "When did Rust 1.0 ship?"})),
    Reply::text("Rust 1.0 shipped in May 2015."),
])))
.tool(Arc::new(AgentTool::new("researcher", "Looks up facts.", researcher).max_depth(2)))
.build()?;
let report = manager.run("When was Rust 1.0?").await?;
assert!(report.usage.total_tokens > 0);
```

Ready-made patterns (supervisor, pipeline, panel, debate, swarm, router) are in [multi](../modules/multi.md).

**Across services**, serve one agent with `A2aServer` (`ruxiq-a2a`) and call it from another with `A2aTool`:

```rust,ignore
// partner service
let a2a = A2aServer::new(agent.clone(), "logistics", "Finds shipments.", "https://partner.example/a2a")
    .authenticator(Arc::new(auth));
let app = Server::new(auth2).agent("logistics", agent).mount("/a2a", a2a.router()).router();

// your service
let remote = Arc::new(A2aClient::connect_with_token("https://partner.example/a2a", &token).await?);
let tool = A2aTool::new(remote, Some("ask_logistics")).timeout(Duration::from_secs(120));
let mine = Agent::builder(llm).tool(Arc::new(tool)).build()?;
```

Remote failures reach your model as tool errors, and a time-out is reported as such, never retried blindly
([a2a](../modules/a2a.md)).

## 6. Agent served over HTTP

`ruxiq-serve` serves agents (run, stream as SSE/NDJSON/WebSocket, approvals, cancel); `ruxiq-auth` turns tokens into a
`Principal`; `ruxiq-obs` metrics are exposed at `/metrics`. A run store makes runs (and pending approvals) survive restarts.

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, InMemoryRunStore};
use ruxiq_auth::{ClaimMapping, JwtAuthenticator};
use ruxiq_obs::Metrics;
use ruxiq_serve::Server;
use ruxiq_testkit::{Reply, ScriptedLlm};

let metrics = Arc::new(Metrics::new());
let agent = Arc::new(
    Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Hello!")])))
        .run_store(Arc::new(InMemoryRunStore::new()))   // FileRunStore or PostgresStore in production
        .observer(metrics.clone())
        .build()?,
);
// DEVELOPMENT ONLY: a shared secret; use JwtAuthenticator::oidc(issuer) or ::jwks(url) with a real provider
let auth = JwtAuthenticator::hs256(std::env::var("JWT_SECRET").unwrap_or_default().as_bytes())
    .audience(["support-api"])
    .mapping(ClaimMapping::new().tenant_claim("org_id"));
let server = Server::new(Arc::new(auth))
    .agent("support", agent)
    .require_permission("agents:{agent}:run")
    .metrics(metrics);
let router = server.router();          // mount in your own axum app, or Server::serve(listener)
let _ = router;
```

Add `ruxiq-grpc` for a gRPC endpoint with the same agents and authenticator ([grpc](../modules/grpc.md)). Each caller
only sees its own runs: another tenant or user gets "not found" ([serve](../modules/serve.md)).

## 7. Agent in the background

`ruxiq-worker` runs agents from a durable queue: leases, retries with backoff, dead letters, per-tenant fairness, rate
limits, cron schedules. The job's tenant or principal becomes the run's principal.

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_worker::{NewJob, Schedule, Scheduler, SqliteJobStore, WorkerPool};

let jobs = Arc::new(SqliteJobStore::in_memory()?);      // SqliteJobStore::open(path) or PostgresStore when shared
let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Report ready.")]))).build()?);
let pool = WorkerPool::builder(jobs.clone())
    .agent("reporter", agent)
    .workers(4)
    .per_tenant_limit(2)
    .start()?;
let job = pool.enqueue(NewJob::new("reporter", "Summarise yesterday").tenant("acme").idempotency_key("daily:2026-12-14")).await?;
let done = pool.wait(&job.id, Duration::from_secs(10)).await?;
assert_eq!(done.result.unwrap().output.as_deref(), Some("Report ready."));

// the same report every night at 02:00 UTC; several processes may run this scheduler, each slot is enqueued once
let schedules = Scheduler::new(jobs).add("nightly", Schedule::cron("0 2 * * *")?, NewJob::new("reporter", "Summarise yesterday")).start();
schedules.stop().await;
pool.shutdown(Duration::from_secs(5)).await;
```

Agent runs that need a person's approval fail permanently in the queue (nobody is there to approve). Put approval steps
in a workflow instead (next recipe) ([worker](../modules/worker.md)).

## 8. Agents inside a durable workflow

`ruxiq-workflow` runs a DAG of steps with saved state after every step, human approvals, retries, timeouts and
compensation (undo) on failure. Agents and tools are steps.

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_workflow::{ApprovalDecision, Engine, InMemoryStateStore, Node, Workflow, WorkflowControl, WorkflowStatus};
use serde_json::json;

let writer = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Invoice looks fine.")]))).build()?);
let wf = Workflow::new("invoice")
    .compensate_on_failure()
    .node(Node::agent("review", writer, |c| format!("Check this invoice: {}", c.inputs)))
    .node(Node::approval("approve", |_| "Pay it?".into()).after(["review"]))
    .node(
        Node::task("pay", |c| async move { Ok(json!({"paid": c.input("amount")})) })
            .compensate(|_, _| async { Ok(()) })     // runs if a later step fails: refund
            .after(["approve"]),
    );

let engine = Engine::new().store(Arc::new(InMemoryStateStore::new()));   // FileStateStore or PostgresStore to survive restarts
let mut state = engine.run(&wf, json!({"amount": 120})).await?;
assert_eq!(state.status, WorkflowStatus::WaitingApproval);
// later, from a web handler or another process:
engine.resolve_approval(&mut state, "approve", ApprovalDecision::Approve { note: None }).await?;
let state = engine.resume(&wf, state, WorkflowControl::new()).await?;
assert_eq!(state.status, WorkflowStatus::Completed);
```

Long workflows run well from a worker job: the job carries the run id, and a crashed worker's job is redelivered and
`resume`d ([workflow](../modules/workflow.md)).

## 9. Agents inside a graph

`ruxiq-graph` is for flows that loop, branch on state, fan out and wait for people. An agent becomes a
node with `AgentNode`; a knowledge base, memory or any async code can be a node too.

```rust,items
use std::sync::Arc;

use ruxiq_agent::Agent;
use ruxiq_graph::{AgentNode, GraphState, GraphStatus, InMemoryCheckpoints, NodeCtx, RunConfig, START, StateGraph};
use ruxiq_testkit::{Reply, ScriptedLlm};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Clone, Default, Serialize, Deserialize, GraphState)]
struct Article {
    topic: String,
    draft: String,
    #[reducer(append)]
    notes: Vec<String>,
}

async fn write_and_review() -> Result<(), Box<dyn std::error::Error>> {
    let writer = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Crabs walk sideways.")]))).build()?);
    let graph = StateGraph::<Article>::new("article")
        .add_node(
            "write",
            AgentNode::new(writer, |s: &Article, _| Ok(format!("Write about {}", s.topic)), |_, r| {
                Ok(Article::update().draft(r.output.unwrap_or_default()))
            }),
        )
        .node("review", |s: Article, ctx: NodeCtx| async move {
            let ok: bool = ctx.interrupt(json!({"publish?": s.draft}))?;
            Ok(Article::update().notes(vec![format!("approved: {ok}")]))
        })
        .edge(START, "write")
        .edge("write", "review")
        .checkpoints(Arc::new(InMemoryCheckpoints::new()))     // SqliteCheckpoints or PostgresStore to survive restarts
        .compile()?;

    let thread = RunConfig::thread("article-1");
    let run = graph.invoke_with(Article::update().topic("crabs".to_string()), thread.clone()).await?;
    assert_eq!(run.status, GraphStatus::Interrupted);
    let run = graph.resume(true, thread).await?;
    assert_eq!(run.state.notes, ["approved: true"]);
    Ok(())
}
```

Graphs can be served as threads over HTTP and gRPC (`Server::graph`), defined in configuration, and checked with
`ruxiq_testkit::conformance::checkpoint_store` when you bring your own store ([graph](../modules/graph.md)).

**Workflow or graph?** Use a workflow for business processes with a fixed shape (steps, approvals, compensation). Use a
graph when the next step depends on what the model said (loops, routing, conversations, map-reduce).

## 10. Sessions and artifacts

`ruxiq-session` wraps an agent in a `Runner` that loads the user's session, fills `{state}` placeholders, gives tools the
session, and saves events, state and the conversation atomically after every turn.

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, RunOptions};
use ruxiq_session::{InMemoryArtifacts, InMemorySessions, LimitedArtifacts, Runner, artifact_tools};
use ruxiq_testkit::{Reply, ScriptedLlm};

let agent = Arc::new(
    Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Hi Ada!")])))
        .system_prompt("You help {user:name?}.")
        .output_key("last_answer")
        .tools(artifact_tools())
        .build()?,
);
let runner = Runner::new("concierge", agent, Arc::new(InMemorySessions::new()))   // SqliteSessions or PostgresStore
    .artifacts(Arc::new(LimitedArtifacts::new(Arc::new(InMemoryArtifacts::new())).max_bytes(1 << 20)));
let turn = runner.run("ada", "trip-1", "Hello", RunOptions::new()).await?;
assert_eq!(turn.session.state["last_answer"], "Hi Ada!");
```

Add `ruxiq-memory` with `ingest_session` to carry what was learned into later sessions ([session](../modules/session.md)).

## 11. Guardrails, cache and cost

Guards (`ruxiq-sec`) check input, output and tool calls; a cache (`ruxiq-cache`) avoids paying twice for the same
deterministic call; `ruxiq-obs` counts tokens and cost. All three attach to an agent without changing anything else.

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_agent::Agent;
use ruxiq_cache::{CacheWhen, CachedLlm, MemoryCache, Scope};
use ruxiq_models::llm::LLM;
use ruxiq_obs::{Metrics, Pricing};
use ruxiq_sec::{InjectionGuard, OnFind, PiiGuard, RequestLimiter};
use ruxiq_testkit::{Reply, ScriptedLlm};

let model: Arc<dyn LLM> = Arc::new(ScriptedLlm::new(vec![Reply::text("Fine.")]));
let cached: Arc<dyn LLM> = Arc::new(
    CachedLlm::new(model, Arc::new(MemoryCache::new(10_000)), Duration::from_secs(3600))
        .scope(Scope::global().version("prompt-v3"))        // bump the version when prompts change
        .when(CacheWhen::ZeroTemperature),
);
let metrics = Arc::new(Metrics::new().pricing(Pricing::new(3.0, 15.0)));   // $ per million prompt / completion tokens
let agent = Agent::builder(cached)
    .guard(Arc::new(InjectionGuard::new()))
    .guard(Arc::new(PiiGuard::new().on_output(Some(OnFind::Block))))
    .guard(Arc::new(RequestLimiter::new(1.0, 10)))           // per caller
    .max_cost(2.0)                                           // hard stop per run, in the pricing's currency
    .observer(metrics.clone())
    .build()?;
agent.run("How are you?").await?;
println!("{}", metrics.render_prometheus());
```

Cache keys include the tenant, so one tenant never receives another's cached answer ([cache](../modules/cache.md),
[sec](../modules/sec.md), [obs](../modules/obs.md)).

## 12. Everything on PostgreSQL

One `PostgresStore` implements every store trait, so several API and worker processes share runs, approvals, jobs,
workflow state, graph threads, sessions, artifacts, memory, cache, vectors and rate limits.

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_memory::MemoryManager;
use ruxiq_store_postgres::PostgresStore;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_worker::WorkerPool;
use ruxiq_workflow::Engine;

let db = Arc::new(PostgresStore::connect(&std::env::var("DATABASE_URL")?).await?);
let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).run_store(db.clone()).build()?);
let memory = MemoryManager::new(db.clone());
let pool = WorkerPool::builder(db.clone()).agent("support", agent.clone()).start()?;
let engine = Engine::new().store(db.clone());
let _ = (memory, pool, engine);
```

Use `?sslmode=require` (or stricter) in the connection string, and one schema per application
(`PostgresStore::builder(url).schema("support")`) ([store-postgres](../modules/store-postgres.md)).

## 13. From configuration

`ruxiq-config` builds agents, tools, graphs, workflows, knowledge bases, memory and stores from TOML, YAML or JSON. Your
own components are registered by name in a `Catalog` and used from the file exactly like built-ins.

```rust
use std::sync::Arc;
use ruxiq_config::{Catalog, Config, Format, StringSource};
use ruxiq_testkit::{Reply, ScriptedLlm};

let yaml = r#"
agents:
  support:
    system_prompt: "You answer questions about orders."
    model: {provider: catalog, model: desk}
    limits: {max_steps: 4}
"#;
let config = Config::load(&[&StringSource::new(yaml, Format::Yaml)]).await?;
let app = config
    .build(&Catalog::new().llm("desk", Arc::new(ScriptedLlm::new(vec![Reply::text("Shipped.")]))))
    .await?;
let report = app.agent("support").unwrap().run("Where is order 7?").await?;
assert_eq!(report.text(), Some("Shipped."));
```

The `ruxiq` command line runs the same file: `ruxiq check`, `ruxiq run`, `ruxiq serve`, `ruxiq worker`
([config](../modules/config.md), [cli](../modules/cli.md)).

## 14. Evaluation gate in CI

`ruxiq-eval` runs cases against an agent and checks answers, tool use, steps and tokens; `ruxiq-testkit` supplies the
scripted model for deterministic tests. Run scripted cases on every commit and real-model cases nightly.

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_eval::{Case, Evaluator};
use ruxiq_testkit::{Reply, ScriptedLlm};

let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Hello, how can I help?")]))).build()?);
let report = Evaluator::new(agent)
    .evaluate(&[Case::new("greets", "hi").expect_contains("help").max_steps(2)])
    .await;
assert!(report.all_passed(), "{}", report.render());
```

See the [testing guide](testing.md) for testing each layer, and [eval](../modules/eval.md) for eval-set files, judges and
regression baselines.

## 15. Choosing dependencies

Depend on the umbrella crate and switch on what you use; each feature pulls in its crate and the features it needs:

| You are building | `ruxiq` features |
|---|---|
| A chat agent with tools | `agent`, `tools`, one of `openai` / `anthropic` / `gemini` (Ollama is always there) |
| + built-in file, shell, HTTP, SQL, code tools | `tools-builtin` |
| + a knowledge base | `rag-sqlite` (or `rag-qdrant`), `rag-agent-tool`, `rag-parsers` for PDF/Office |
| + long-term memory | `memory-sqlite`, `memory-agent-tool`, `agent-memory` |
| + MCP servers | `mcp` (`mcp-http` for remote servers) |
| + an HTTP API with logins | `serve`, `auth` (`grpc` for gRPC) |
| + background jobs and schedules | `worker` |
| + approval processes | `workflow` |
| + stateful graphs | `graph` (`graph-sqlite` for checkpoints) |
| + multi-agent patterns / planning | `multi`, `plan` |
| + agent-to-agent | `a2a` (`a2a-sqlite` for durable tasks) |
| + sessions and artifacts | `session` (`session-sqlite`, `session-s3`) |
| + guardrails, cache, telemetry | `sec`, `cache`, `obs` (`obs-otlp` for traces) |
| + several hosts | `store-postgres` |
| + configuration files | `config` |

`ruxiq-testkit` goes in `[dev-dependencies]`. The full feature list is in [ruxiq](../modules/ruxiq.md).
