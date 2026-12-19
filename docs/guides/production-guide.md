# Building a production agentic application with Ruxiq

This guide shows how to combine **all the crates** into one deployable service — a multi-tenant customer-support assistant with knowledge-base answers, long-term memory, a
refund action that needs human approval, background jobs, metrics and traces, guardrails, and a CI evaluation gate. It is organised as the decisions you will make, in order, with code
that compiles against the real crates. Module documents (`../modules/*.md`) go deeper on each piece.

## Contents

1. [What "production" means for an agent](#1-what-production-means-for-an-agent)
2. [Reference architecture](#2-reference-architecture)
3. [Project setup](#3-project-setup)
4. [The reference application (complete code)](#4-the-reference-application-complete-code)
5. [Identity, tenancy and authorization](#5-identity-tenancy-and-authorization)
6. [Tools: least privilege, approvals, idempotency](#6-tools-least-privilege-approvals-idempotency)
7. [Knowledge and memory](#7-knowledge-and-memory)
8. [Guardrails and threat model](#8-guardrails-and-threat-model)
9. [Reliability: limits, recovery, durability](#9-reliability-limits-recovery-durability)
10. [Background work: queue, schedules, workflows](#10-background-work-queue-schedules-workflows)
11. [Observability and cost control](#11-observability-and-cost-control)
12. [Testing and evaluation](#12-testing-and-evaluation)
13. [Configuration-driven operation](#13-configuration-driven-operation)
14. [Deployment](#14-deployment)
15. [Scaling and state](#15-scaling-and-state)
16. [Operations runbook](#16-operations-runbook)
17. [Pre-launch checklist](#17-pre-launch-checklist)
18. [Anti-patterns](#18-anti-patterns)

## 1. What "production" means for an agent

A demo agent works when everything goes right. A production agent must be right (or safely wrong) when things go wrong, and you must be able to prove what happened. Concretely:

| Concern | Failure if ignored | Ruxiq mechanism |
|---|---|---|
| **Authority** | An injected instruction makes the agent do something the *user* couldn't | `Principal` + tool permissions, approvals, `ToolPolicy`, sandbox |
| **Isolation** | Tenant A sees tenant B's documents, memories or cached answers | Tenant on every call; scoped RAG/memory/cache; access context |
| **Cost** | A loop or a long prompt burns the monthly budget in an afternoon | Step/token/cost limits, caps per tenant, queue rate limits, metrics |
| **Reliability** | One flaky API ends every conversation | Retries (idempotent only), recovery policy, fallbacks, circuit breakers |
| **Durability** | A deploy loses in-flight work or a pending approval | Run store, workflow store, job leases |
| **Observability** | "The agent said something weird" can't be investigated | Event log, traces, metrics, run timelines |
| **Quality** | A prompt tweak silently breaks a behaviour | Eval cases in CI, baselines, regression gates |

The most important rule: **enforce policy in code, not in the prompt.** The model proposes; the runtime disposes.

## 2. Reference architecture

```text
 Internet ─► reverse proxy / WAF (TLS, request limits, CORS)
               │
               ▼
        ┌─────────────────────────────────────── API pods (stateless, N replicas) ───────────────────────────┐
        │ ruxiq-serve (HTTP/SSE/WS) + ruxiq-grpc    auth: OIDC (ruxiq-auth) · API keys for services           │
        │        │  Principal{tenant, subject, permissions}                                                   │
        │        ▼                                                                                            │
        │   Agent "support"  = models(+cache) + tools(registry, sandbox) + guards(sec) + approvals            │
        │        │            + memory + rag + run store + observers(obs)                                     │
        └────────┼────────────────────────────────────────────────────────────────────────────────────────────┘
                 │                                   │                                  │
     shared state│ run store (files/DB)       vector store (Qdrant/SQLite)         job store (SQLite/DB)
                 │ memory store (SQLite/DB)   embeddings cache                      workflow store
                 ▼
        ┌──────────────── worker pods (N replicas) ────────────────┐
        │ ruxiq-worker pool: leases · retries · per-tenant limits  │──► same agents, same tools, same guards
        │ scheduler (cron) · ruxiq-workflow for approval processes │
        └───────────────────────────────────────────────────────────┘
        Observability: /metrics → Prometheus · OTLP → collector (Tempo/Jaeger/…) · JSONL audit log → log pipeline
```

Rule of thumb: **API pods answer interactive requests; worker pods do everything slow or scheduled.** Both build the *same* agents from the *same* code/config, so behaviour is identical.

## 3. Project setup

```toml,cargo
# Cargo.toml
[dependencies]
ruxiq-agent  = { version = "0.1", features = ["memory"] }
ruxiq-models = { version = "0.1", features = ["anthropic"] }
ruxiq-tools  = { version = "0.1", features = ["builtin"] }
ruxiq-rag    = { version = "0.1", features = ["sqlite", "agent-tool", "parsers"] }
ruxiq-memory = { version = "0.1", features = ["sqlite", "agent-tool"] }
ruxiq-sec    = "0.1"
ruxiq-obs    = { version = "0.1", features = ["otlp"] }
ruxiq-cache  = "0.1"
ruxiq-serve  = "0.1"
ruxiq-auth   = "0.1"
ruxiq-worker = "0.1"
tokio = { version = "1", features = ["full"] }
serde = { version = "1", features = ["derive"] }
schemars = "1"
```

(Or one dependency on the umbrella crate with matching features — see `modules/ruxiq.md`.) Use the individual crates in applications that care about compile times and minimal dependency trees.

Suggested layout:

```text
my-support-app/
  src/main.rs            # wiring (below)
  src/tools.rs           # your domain tools
  prompts/support.md     # system prompt, versioned in git
  eval/cases.rs          # evaluation cases + baseline.json
  deploy/                # Dockerfile, k8s manifests
```

## 4. The reference application (complete code)

This is the wiring for the architecture above. Every piece is explained in the sections that follow; read the code once, then use the sections as reference.

```rust,items
use std::sync::Arc;
use std::time::Duration;

use ruxiq_agent::{Agent, AgentConfig, ApprovalPolicy, FileRunStore, MemoryContext, RunStore};
use ruxiq_auth::{AnyOf, ClaimMapping, JwtAuthenticator};
use ruxiq_cache::{CacheWhen, CachedLlm, MemoryCache, Scope};
use ruxiq_memory::{MemoryManager, SqliteStore, memory_tools};
use ruxiq_models::embedding::{EmbeddingModel, OllamaEmbedding};
use ruxiq_models::llm::{Anthropic, AnthropicConfig, LLM, OllamaConfig};
use ruxiq_obs::{JsonlLog, Metrics, OtlpExporter, Pricing};
use ruxiq_rag::store::SqliteVectorStore;
use ruxiq_rag::{ContextBuilder, Filter, KnowledgeBase};
use ruxiq_sec::{ContentPolicy, InjectionGuard, OnFind, PiiGuard, RequestLimiter, ToolPolicy};
use ruxiq_serve::{ApiKeys, Authenticator, Server};
use ruxiq_tools::{FnTool, Principal, Risk, ToolError};
use ruxiq_worker::{SqliteJobStore, WorkerPool};
use schemars::JsonSchema;
use serde::Deserialize;

/// Arguments of the refund tool. Doc comments become the schema descriptions the model sees.
#[derive(Deserialize, JsonSchema)]
pub struct RefundArgs {
    /// The order to refund.
    pub order_id: String,
    /// Amount in cents. Must not exceed the order total.
    pub amount_cents: u64,
}

/// Everything the process owns.
pub struct App {
    pub server: Server,
    pub pool: WorkerPool,
    pub metrics: Arc<Metrics>,
    pub log: Arc<JsonlLog>,
    pub otlp: Arc<OtlpExporter>,
    pub agent: Arc<Agent>,
}

/// Builds the support agent. `llm` is a parameter so tests can pass a scripted model.
pub async fn build_agent(
    llm: Arc<dyn LLM>,
    kb: &KnowledgeBase,
    memory: Arc<MemoryManager>,
    runs: Arc<dyn RunStore>,
    metrics: Arc<Metrics>,
    log: Arc<JsonlLog>,
    otlp: Arc<OtlpExporter>,
) -> Result<Arc<Agent>, Box<dyn std::error::Error>> {
    // 1. A domain tool with the least authority it needs.
    let refund = FnTool::new("issue_refund", "Refunds part or all of an order to the customer's original payment method.", |args: RefundArgs| async move {
        // call your payment API here, passing an IDEMPOTENCY KEY derived from the order (e.g. "refund:{order_id}:{amount}")
        Ok::<_, ToolError>(format!("refunded {} cents on {}", args.amount_cents, args.order_id))
    })
    .permission("refunds:write")        // the caller's Principal must hold it
    .risk(Risk::Dangerous)              // agents ask a person first
    .timeout(Duration::from_secs(20));

    // 2. Knowledge: a retriever tool scoped by the registry filter and cited by the model.
    let docs = kb
        .tool("search_docs", "Search the support knowledge base. Returns numbered passages; cite them as [n].")
        .default_top_k(4)
        .max_top_k(8)
        .scoped_to(Filter::eq("visibility", "public"));

    // 3. The agent: explicit limits, approvals, guards, durability and telemetry.
    let mut config = AgentConfig::default();
    config.name = "support".into();
    config.system_prompt = "You are the support assistant for Acme. Answer from the knowledge base (cite sources like [1]); \
                            use `remember` for lasting customer preferences; never promise refunds you have not issued."
        .into();
    config.max_steps = 10;
    config.max_total_tokens = Some(120_000);
    config.max_cost = Some(5.0);
    config.model_timeout = Some(Duration::from_secs(90));
    config.context_tokens = Some(100_000);
    config.summarize_over = Some(60_000);

    let mut builder = Agent::builder(llm)
        .config(config)
        .tool(Arc::new(refund))
        .tool(Arc::new(docs.into_agent_tool()))
        .approval_policy(ApprovalPolicy::new().require("issue_refund").deny("delete_*", "never from an agent"))
        .guard(Arc::new(RequestLimiter::new(1.0, 10)))
        .guard(Arc::new(ContentPolicy::new().max_input_chars(8_000).max_output_chars(6_000)))
        .guard(Arc::new(InjectionGuard::new()))
        .guard(Arc::new(PiiGuard::new().on_output(Some(OnFind::Block))))
        .guard(Arc::new(ToolPolicy::new().allow(["search_docs", "issue_refund", "remember", "recall", "forget"])))
        .context_provider(Arc::new(MemoryContext::new(memory.clone(), "support").limit(5)))
        .run_store(runs)
        .observer(metrics)
        .observer(log)
        .observer(otlp);
    for tool in memory_tools(memory, "support") {
        builder = builder.tool(tool);
    }
    Ok(Arc::new(builder.build()?))
}

/// Wires models, state, auth, server and workers.
pub async fn build_app() -> Result<App, Box<dyn std::error::Error>> {
    // Models: a primary, cached only for deterministic (temperature 0) calls.
    let primary: Arc<dyn LLM> = Arc::new(Anthropic::new(AnthropicConfig::from_env("claude-sonnet-5-5")?)?);
    let llm: Arc<dyn LLM> = Arc::new(CachedLlm::new(primary, Arc::new(MemoryCache::new(5_000)), Duration::from_secs(3600)).scope(Scope::global().version("v1")).when(CacheWhen::ZeroTemperature));
    let embedder: Arc<dyn EmbeddingModel> = Arc::new(OllamaEmbedding::new(OllamaConfig::new("nomic-embed-text"))?);

    // State: all on durable storage so pods are disposable.
    let kb = KnowledgeBase::new(embedder.clone(), Arc::new(SqliteVectorStore::open("/data/kb.db")?))?
        .with_tenant("acme")
        .with_context_builder(ContextBuilder::new(3_000));
    let memory = Arc::new(MemoryManager::new(Arc::new(SqliteStore::open("/data/memory.db")?)).embedder(embedder).redact_common_pii());
    let runs: Arc<dyn RunStore> = Arc::new(FileRunStore::open("/data/runs").await?);
    let jobs = Arc::new(SqliteJobStore::open("/data/jobs.db")?);

    // Telemetry.
    let metrics = Arc::new(Metrics::new().pricing(Pricing::new(3.0, 15.0)));
    let log = Arc::new(JsonlLog::open("/var/log/agent/events.jsonl")?);
    let otlp = Arc::new(OtlpExporter::new("http://otel-collector:4318", "support-api"));

    let agent = build_agent(llm, &kb, memory, runs, metrics.clone(), log.clone(), otlp.clone()).await?;

    // Authentication: people via OIDC, services via API keys.
    let people = JwtAuthenticator::oidc("https://idp.example.com/realms/acme")
        .await?
        .audience(["support-api"])
        .mapping(ClaimMapping::new().tenant_claim("org_id").role("support_agent", ["agents:support:run"]).role("refund_approver", ["refunds:write"]));
    let services = ApiKeys::new().key(std::env::var("SERVICE_API_KEY")?, Principal::anonymous().subject("billing-service").tenant("acme").grant("agents:support:run"));
    let auth: Arc<dyn Authenticator> = Arc::new(AnyOf::new(vec![Arc::new(people), Arc::new(services)]));

    let server = Server::new(auth).agent("support", agent.clone()).metrics(metrics.clone()).require_permission("agents:{agent}:run");

    // Background work with the same agent.
    let pool = WorkerPool::builder(jobs).agent("support", agent.clone()).workers(8).per_tenant_limit(3).default_timeout(Duration::from_secs(300)).start()?;

    Ok(App { server, pool, metrics, log, otlp, agent })
}

async fn shutdown_signal() {
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("install SIGTERM handler");
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = term.recv() => {}
    }
}

/// `main` body: serve until SIGTERM, then drain.
pub async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let app = build_app().await?;
    let listener = Server::bind("0.0.0.0:8080".parse()?).await?;
    let (pool, log, otlp) = (app.pool, app.log, app.otlp);
    app.server.serve_with_shutdown(listener, shutdown_signal()).await?;     // stop accepting, let requests finish

    let report = pool.shutdown(Duration::from_secs(25)).await;              // running jobs finish or are released to other workers
    eprintln!("worker pool: {} finished, {} released", report.finished, report.released);
    otlp.flush().await;
    log.flush();
    Ok(())
}

/// A scripted-model test of the same wiring (no network): this is how you unit-test agent *behaviour*.
pub async fn refund_requires_approval() -> Result<(), Box<dyn std::error::Error>> {
    use ruxiq_testkit::{Reply, ScriptedLlm};
    use ruxiq_agent::{InMemoryRunStore, RunOptions, RunStatus};
    use ruxiq_memory::InMemoryStore;
    use ruxiq_rag::InMemoryVectorStore;
    use ruxiq_testkit::HashEmbedder;
    use serde_json::json;
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("issue_refund", json!({"order_id": "A-1", "amount_cents": 500})),
        Reply::text("Your refund has been issued."),
    ]));
    let kb = KnowledgeBase::new(Arc::new(HashEmbedder::new(64)), Arc::new(InMemoryVectorStore::new()))?;
    let memory = Arc::new(MemoryManager::new(Arc::new(InMemoryStore::new())));
    let log = Arc::new(JsonlLog::open(std::env::temp_dir().join("agent-test.jsonl"))?);
    let agent = build_agent(llm, &kb, memory, Arc::new(InMemoryRunStore::new()), Arc::new(Metrics::new()), log, Arc::new(OtlpExporter::new("http://127.0.0.1:1", "test"))).await?;

    let principal = Principal::anonymous().subject("alice").tenant("acme").grant("refunds:write");
    let report = agent.run_with("Refund order A-1 by $5", RunOptions::new().principal(principal)).await?;
    assert_eq!(report.status, RunStatus::WaitingApproval);       // the dangerous tool did NOT run
    assert_eq!(report.pending_approvals[0].tool, "issue_refund");
    Ok(())
}
```

## 5. Identity, tenancy and authorization

Everything keys off the `Principal` (tenant, subject, permissions) produced by the `Authenticator`. Flow:

1. **Authenticate** at the edge (`ruxiq-auth`: OIDC/JWT with mandatory audience, or API keys). Reject early.
2. **Authorize the agent**: `Server::require_permission("agents:{agent}:run")` → 403 without the permission.
3. **Propagate**: the principal reaches every tool as `ToolContext::principal`; `MemoryContext`/`memory_tools` use its tenant and subject; `CachedTool`/`CachedRetriever` key on it; RAG's `AccessContext` is built from it.
4. **Authorize tools**: each tool declares `permission("…")`; the registry denies calls whose principal lacks it, even if the model asks nicely.

Practical rules:

- **Take the tenant from the token, never from request bodies or prompts.** Map it with `ClaimMapping::tenant_claim`.
- **Permissions are `:`-separated strings** with `*` wildcards (`agents:*:run`, `refunds:*`, lone `*` = everything); required permissions are always literal. Name them per capability (`refunds:write`, `agents:support:run`) and grant them via roles at the identity provider.
- **Give people less than services need.** The human approver holds `refunds:write`; the support agent's customers do not. (A tool call runs with the *caller's* permissions — so approval plus permission means "a person who may do this said yes".)
- **Machine identities** get dedicated API keys/clients with narrow permissions; rotate them; keep them in a secret store, loaded from the environment.
- **Queue jobs** run as an anonymous caller of their tenant unless you submit them with `NewJob::principal(&principal)`, which carries the submitter's subject, tenant and permissions to the worker. Do that for jobs that act on behalf of a user; use service tools with their own authorisation for system jobs.
- **Run ownership**: runs, approvals, A2A tasks and contexts belong to the principal that started them; others (even in the same tenant) get *not found*. Operators who must manage others' runs hold `runs:manage` (same tenant only).

## 6. Tools: least privilege, approvals, idempotency

- **Prefer narrow, typed tools** (`issue_refund(order_id, amount)`) over general ones (`http_request`, `shell`). The model can only do what its tools allow.
- **Declare truthfully**: `read_only()`, `idempotent()`, `risk(..)`, `permission(..)`, `timeout(..)`, `rate_limit(..)`. The registry retries only idempotent tools; agents ask for approval at `Dangerous` (default) or your threshold.
- **Validate inside the tool.** The JSON schema validates shape; business rules (amount ≤ order total, customer owns order) belong in code using the `Principal`. Never trust a model-supplied id as proof of ownership.
- **Idempotency keys** for anything that moves money or sends messages: derive from stable inputs (`run_id` is in `ctx.metadata`), because retries, replays and queue redelivery will call twice.
- **Built-in tools are confined by design** (fs root, http host allow-list and SSRF checks, SQL authorizer, sandboxed code); still allow-list (`ToolPolicy::allow`) so only intended tools can run.
- **Credentials stay on their host.** Model providers, Qdrant, HTTP rerankers, MCP and A2A clients and `ApiLoader` follow redirects only within the origin they were configured with, so an API key sent as a custom header (`x-api-key`, `api-key`) never reaches a host a redirect points at. Point base URLs at the final address.
- **MCP/plugins are third-party code.** Namespaced, `Sensitive` by default, sandboxed for process plugins; add approvals for anything destructive. See `modules/mcp.md`, `modules/plugin.md`.
- **Approvals**: require them for irreversible or costly actions. Decide *where* the human sits (inline `Approver` for chat UIs; stop-and-resume with a run store for everything else) and what happens on timeout (nothing — the run waits). Approvers should see the actual arguments (`ApprovalRequest`), which they can edit (`ApproveWith`).

## 7. Knowledge and memory

**RAG** (`modules/rag.md`):

- Pipeline: loaders → parsers → chunker (markdown/recursive, 300–500 tokens) → embeddings (cached) → vector store, with `sync` for sources that delete documents and a checkpoint for restartable bulk loads. Run ingestion as a job, not in request handlers.
- Start with hybrid search (`with_hybrid_search`) and a reranker; measure with a `GoldSet`; add query rewriting or iterative retrieval only where evals show gains.
- Multi-tenant: `Ingestor::tenant(..)` on write, `AccessContext` on read, `with_access_control()` to make a missing context an error. Stamp an `acl` on sensitive documents.
- Present passages as **untrusted data**: the answerer/prompt does; add `InjectionGuard` (heuristic) and keep tools least-privileged.
- Pin the embedding model; a change is a `reembed` migration into a new store, then cut over.

**Memory** (`modules/memory.md`):

- Use for facts that should outlive a conversation (preferences, decisions). Scope narrowly (`User`/`Session`), keep `limit` low, redact PII on write, `sweep` on a schedule, `erase` from your data-deletion flow.
- Tell the model what not to store (secrets, card numbers); enforce with `redact_common_pii()` and your own patterns.

**Choosing**: documents that exist independently (manuals, tickets) → RAG. Things the *agent learned about this user/task* → memory.

## 8. Guardrails and threat model

Assume: **users are untrusted, retrieved documents are untrusted, tool outputs are untrusted, other agents are untrusted, and the model can be talked into anything.** Defences in depth:

| Threat | Defences |
|---|---|
| Direct prompt injection ("ignore your rules…") | `InjectionGuard` on input; policy in code (tools, permissions, approvals) so a talked-around model still can't act |
| Indirect injection (poisoned page/doc/email) | `InjectionGuard` on tool output (`Neutralize`); RAG injection guard; no ambient authority in tools that read untrusted content |
| Data exfiltration (agent sends secrets out) | Egress allow-lists (`http.hosts`, `ToolPolicy` argument rules), `PiiGuard` on output/tool output, no secrets in prompts or tool results |
| Privilege escalation via tools | Per-tool permissions checked against the *caller*, approvals for dangerous tools, sandboxed code/plugins |
| Cross-tenant leakage | Tenant from token; scoped RAG/memory/cache; `with_access_control`; per-tenant `CachedLlm` scopes |
| Cost/DoS | Step/token/cost limits, `RequestLimiter`, body limits, queue rate limits, per-tenant concurrency caps |
| Supply chain (MCP, plugins, npx servers) | Pin versions, sandbox, namespacing, approvals, review manifests |
| Over-trusting model output | Typed output (`run_typed`), validate in tools, human approval for consequential steps |

Guard order that works: rate limit → size/content → injection → PII → tool policy. See `modules/sec.md`; remember heuristics are one layer, not the defence.

## 9. Reliability: limits, recovery, durability

- **Limits are mandatory in production**: `max_steps`, `max_total_tokens`, `max_cost`, `model_timeout`, plus `max_identical_calls` and `max_consecutive_tool_errors` (defaults catch most loops).
- **Retries only where safe**: the registry retries idempotent tools; the model call retries (`model_retries`) with backoff for transient provider errors. Use a `Router` with `Fallback` across providers for provider outages.
- **Recovery policy** for tool failures: `refresh_auth`, `repair_arguments`, `alternate(primary, [backup])`, `escalate_to`. Start with `alternate` for critical read tools.
- **Durability**: give agents a `run_store` (any approval-bearing or long-running agent), workflows a `StateStore`, graphs a `CheckpointStore`, queues a SQLite/DB job store. On restart: `runs_awaiting_approval()`, workflow `resume`, and leases return unfinished jobs automatically.
- **Idempotent side effects** everywhere (see §6): crashes mid-step cause repeats.
- **Graceful shutdown**: SIGTERM → stop accepting → `serve_with_shutdown` drains → `pool.shutdown(grace)` releases unfinished jobs → flush telemetry. Set the orchestrator's termination grace period above your longest tool call.
- **Timeouts at every layer**: proxy request timeout, `model_timeout`, per-tool `timeout`, `default_timeout` for jobs.
- **Degrade deliberately**: `pool.pause()`, per-agent circuit breakers, fallbacks to cheaper models — decide the degraded mode before the incident.

## 10. Background work: queue, schedules, workflows

- **Queue** (`ruxiq-worker`): anything > a few seconds, batch, or scheduled. At-least-once with leases; `idempotency_key` on enqueue makes producer retries safe; `per_tenant_limit` keeps one customer from monopolising workers; `on_dead` alerts.
- **Workflows** (`ruxiq-workflow`): when *you* know the steps — fan-out, branches, human approval gates, compensation. Persist with a `StateStore`; resume on startup; keep nodes idempotent.
- **Graphs** (`ruxiq-graph`): when the path depends on what happens — conversations, loops, hand-overs between agents, questions to people in the middle. Give them a durable `CheckpointStore` and serve them with `Server::graph`.
- **Approvals in background processes**: use workflow approval nodes (they persist and resume), not agent tool approvals inside queue jobs (those fail permanently by design).
- **Schedules**: cron in UTC; `no_overlap` for long jobs; every instance may run the scheduler (deterministic keys dedupe).
- **Plans/multi-agent**: use `ruxiq-plan`/`ruxiq-multi` after a single agent plus workflow has proven insufficient; budget them and trace them.

## 11. Observability and cost control

Register `Metrics` (with `Pricing`), the JSONL log, and the OTLP exporter on every agent (as in §4). What to watch:

| Signal | Why | Alert when |
|---|---|---|
| Run failure ratio (`ruxiq_runs_finished_total{status}`) | Overall health | > baseline for 10 min |
| p95 run latency, model call count per run | UX, loops | p95 up 2×; steps/run rising |
| Tokens and `ruxiq_cost_total` rate | Budget | burn rate projects over budget |
| `ruxiq_tool_denied_total`, guard blocks | Attacks or mis-configured permissions | spike |
| `ruxiq_recoveries_total` | A dependency is degrading | growth |
| Approvals pending age | Stuck human workflows | > SLA |
| Queue depth / oldest queued / dead jobs | Capacity and failures | growing / any dead |
| `SecureRetriever::denied()` | Store ignoring filters | > 0 |
| Cache hit rates | Cache value | very low (cost without benefit) |

Cost levers, in order of payoff: **smaller models for easy steps** (`AdaptiveAgent`, `Router` cost-based), **caching** (deterministic LLM calls, read-only tools, retrievals, embeddings), **context discipline**
(`context_tokens`, `summarize_over`, low `top_k`, tool selection), **step caps**, **batching** through the queue off-peak. Attribute cost per tenant by putting the tenant in metadata/labels (export from the JSONL log or per-tenant agents).

Debugging a bad run: fetch `GET /runs/{id}` (timeline), find the trace by `run_id`/`traceparent`, replay with `agent.replay_from(&state, step, opts)` against a different prompt/model, and turn the failure into an eval case.

## 12. Testing and evaluation

Three layers:

1. **Unit tests with scripted models** (see §4): assert wiring and policy — "refund needs approval", "denied tool is not executed", "PII is redacted", "tenant B's memory never appears". Fast, deterministic, run on every commit.
2. **Eval suites** (`ruxiq-eval`): cases with deterministic checks (contains, tool use/order, budgets) and a few LLM-judge checks, run against a real or cheap model on a schedule and on prompt/model changes. Save `report.to_json()` as `baseline.json`; gate CI on `compare(..).has_regressions()`.
3. **Retrieval metrics** (`ruxiq-rag` `GoldSet` + `evaluate`): recall/MRR/nDCG for the knowledge base before and after every chunking/embedding/reranking change.

Plus: **adversarial cases** (injection strings in documents, cross-tenant probes, malformed arguments) as permanent regression tests; **load tests** of the HTTP/queue path with a scripted or fast model to size pods; **chaos checks** (kill a worker mid-job, restart during an approval) to confirm durability.

## 13. Configuration-driven operation

Prefer declarative config (`ruxiq-config`, `modules/config.md`) for what changes often — prompts, limits, tool allow-lists, guards, approvals, schedules, MCP servers — and keep code for what is
logic (custom tools, custom authenticators, wiring). Layer `ruxiq.yaml` → environment file → `EnvSource::prefix("RUXIQ")`; keep secrets in the environment (`api_key_env`, `${VAR}`); run
`ruxiq check --build` in CI against the production config. If you embed the libraries in your own binary you can still call `Config::load(..).build(&catalog)` and add your own server/auth around the resulting `App`.

## 14. Deployment

**The `ruxiq` command line** has a hardened image: the repository's `Dockerfile` builds it on a distroless base (no
shell or package manager), running as an unprivileged user with nothing written outside `/var/lib/ruxiq` and `/tmp`,
so it runs with a read-only root filesystem. It serves HTTPS on 8443 with a certificate mounted at `/etc/ruxiq/tls`
and reads the configuration from `/etc/ruxiq/ruxiq.yaml`.

```sh
docker build -t ruxiq .
docker run --rm -p 8443:8443 --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -v "$PWD/ruxiq.yaml:/etc/ruxiq/ruxiq.yaml:ro" -v "$PWD/tls:/etc/ruxiq/tls:ro" -v ruxiq-data:/var/lib/ruxiq \
  -e RUXIQ_API_KEY -e ANTHROPIC_API_KEY ruxiq
```

Behind a proxy that terminates TLS, override the command: `serve --addr 0.0.0.0:8080 --insecure-plaintext`. Workers
use the same image with `worker`. Sandboxed code execution and process plugins need bubblewrap, which the image does
not contain.

**Your own application** (a binary that embeds Ruxiq) follows the same pattern:

```dockerfile
FROM rust:1.90-bookworm AS build
WORKDIR /src
COPY . .
RUN cargo build --release --locked -p my-support-app

FROM gcr.io/distroless/cc-debian12:nonroot
COPY --from=build /src/target/release/my-support-app /usr/local/bin/app
USER 65532:65532
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/app"]
```

**Kubernetes essentials** (sketch):

```yaml,valid
apiVersion: apps/v1
kind: Deployment
metadata: { name: support-api }
spec:
  replicas: 3
  template:
    spec:
      terminationGracePeriodSeconds: 60          # > pool.shutdown grace + longest in-flight request
      securityContext: { runAsNonRoot: true, runAsUser: 65532, fsGroup: 65532, seccompProfile: { type: RuntimeDefault } }
      containers:
        - name: app
          image: registry.example.com/support:1.4.2
          ports: [{ containerPort: 8080 }]
          env:
            - { name: SERVICE_API_KEY, valueFrom: { secretKeyRef: { name: support, key: service-api-key } } }
            - { name: ANTHROPIC_API_KEY, valueFrom: { secretKeyRef: { name: support, key: anthropic } } }
          readinessProbe: { httpGet: { path: /healthz, port: 8080 } }
          livenessProbe:  { httpGet: { path: /healthz, port: 8080 }, periodSeconds: 20 }
          resources: { requests: { cpu: 500m, memory: 512Mi }, limits: { memory: 1Gi } }
          securityContext:
            readOnlyRootFilesystem: true
            allowPrivilegeEscalation: false
            capabilities: { drop: [ALL] }
          volumeMounts:
            - { name: data, mountPath: /data }
            - { name: tmp, mountPath: /tmp }
      volumes:
        - { name: data, persistentVolumeClaim: { claimName: support-data } }
        - { name: tmp, emptyDir: { medium: Memory, sizeLimit: 64Mi } }
```

Notes: terminate TLS at the ingress, or serve it from the pods with `--tls-cert`/`--tls-key` mounted from a secret (end-to-end encryption; mutual TLS with `--tls-client-ca`); set request timeouts long enough for SSE (or use WebSocket) and disable proxy buffering for streams; scrape `/metrics` with a ServiceMonitor; ship `/var/log/agent/events.jsonl` with your log agent; run `app worker` replicas as a second Deployment sharing the same stores.
**Shared files do not scale across nodes**: SQLite files and the file run store on a ReadWriteOnce volume imply one writer pod. For multiple pods use `PostgresStore` for runs, memory, jobs, workflow state, graph threads, sessions, cache and vectors (pgvector), or Qdrant for vectors.

## 15. Scaling and state

| State | Single node | Multi-node |
|---|---|---|
| Vector store | `SqliteVectorStore` (≤ ~100k chunks) | `QdrantVectorStore` |
| Run store | `FileRunStore` | `PostgresStore` (`ruxiq-store-postgres`): approvals and runs visible to every pod |
| Memory | `SqliteStore` | `PostgresStore` |
| Jobs | `SqliteJobStore` (shared file, many processes on one host/volume) | `PostgresStore` (row-lock claims; many workers on many hosts) |
| Caches | `MemoryCache` | `PostgresStore` (database-clock expiry), or your own `Cache` over Redis |
| Workflow state | `FileStateStore` | `PostgresStore` |
| Threads of graphs | `SqliteCheckpoints` | `PostgresStore` |
| Cancel / active runs | immediate in-process | any pod can cancel via the shared `RunStore` (flag polled ~0.5 s); jobs via `JobStore::cancel` |

`PostgresStore` is one object serving every row above; build it once (`PostgresStore::connect(url).await?`, with `?sslmode=require` — plus `sslrootcert` for a private authority — across a network) and pass the same `Arc` to the agent (`run_store`), `MemoryManager::new`, `WorkerPool::builder`, `Engine::store` and `CachedLlm::new`. See `modules/store-postgres.md`.

Scale API pods on CPU/connection count and p95 latency (most time is waiting on the model); scale workers on queue depth and oldest-queued age. Protect shared quotas (model rate limits) with
`rate_limit` on the pool and `per_tenant_limit`, and with provider-side budgets.

## 16. Operations runbook

| Symptom | Likely cause | Look at | Action |
|---|---|---|---|
| Failure ratio up, `status=failed` | Provider outage / bad deploy | `ruxiq_recoveries_total`, model errors in the event log, traces | Router fallback; roll back; `pool.pause()` for background load |
| Costs spiking | Loop, huge context, abuse | steps/run, tokens/run per agent, top tenants | Lower `max_steps`/`max_cost`; `RequestLimiter`; block tenant; check `max_identical_calls` events |
| Run stuck `waiting_approval` | Nobody sees the request | `runs_awaiting_approval()`, approval age | Route notifications; add SLA alert; deny stale approvals |
| Agent refuses / over-blocks | Guard false positives | guard block counts, event log | Tune thresholds; add eval cases |
| Wrong/unsafe answer reported | Prompt, retrieval, injection | run timeline, trace, retrieved passages | Replay, add eval case + guard; fix source documents |
| Retrieval quality dropped | Corpus/ingestion change | `GoldSet` evaluate, ingestion reports (`failures`, `removals_skipped`) | Re-run ingestion; roll back embedding/chunking change |
| Cross-tenant data seen | Missing tenant/ACL | `SecureRetriever::denied()`, audit logs | Treat as a security incident: disable agent, fix scoping, review logs |
| Dead jobs accumulating | Permanent failure / dependency down | `on_dead` alerts, `ruxiq jobs --status dead` | Fix cause, re-enqueue with new idempotency keys |
| Pods OOM-killed | Large contexts, many streams | memory, concurrent runs | Limit concurrency, reduce `context_tokens`, raise memory |
| Slow first token | Model latency, cold caches | traces (`model.call` spans) | Stream; smaller model for routing; semantic/exact cache for FAQs |

Keep a **kill switch** per agent (feature flag that unregisters it from the server, or `PluginManager::set_enabled`, or `pool.pause()`), and rehearse it.

## 17. Pre-launch checklist

**Security**
- [ ] Tenant derived from the verified token; audience configured; `require_permission` set on every agent
- [ ] Dangerous tools: permission + `Risk::Dangerous`/approval policy + idempotency; no shell/code tools unless sandboxed and necessary
- [ ] Egress allow-lists; SSRF protections untouched; secrets only via environment/secret store
- [ ] Guards on input, tool output and answer; PII redaction on memory and ingestion
- [ ] Process plugins/MCP servers pinned, sandboxed, reviewed
- [ ] `/runs`, `/approvals` limited to operators (or ownership enforced upstream)
- [ ] TLS at the edge and, unless the network to the pods is private, on the listeners too (`serve_tls`, `--tls-cert`); request body/time limits; CORS restricted

**Reliability**
- [ ] Limits set (steps, tokens, cost, timeouts) per agent
- [ ] Run/workflow/job stores on durable storage; restart and approval-resume rehearsed
- [ ] Graceful shutdown wired (SIGTERM → drain → release → flush); termination grace set
- [ ] Fallback model/provider; circuit breakers/rate limits for quota-limited APIs
- [ ] Idempotency keys on all side effects; crash-mid-step tested

**Quality & ops**
- [ ] Eval suite with baseline in CI; adversarial and cross-tenant cases included
- [ ] Retrieval `GoldSet` metrics tracked
- [ ] Metrics, traces and audit log shipped; dashboards and alerts from §11
- [ ] Runbook and kill switch rehearsed; on-call knows where approvals pile up
- [ ] Data retention: log/run/memory retention and deletion (`erase`, `purge`, `sweep`) defined

## 18. Anti-patterns

- **Policy in the prompt.** "Never refund over $100" in the system prompt is a suggestion. Put the limit in the tool.
- **One mega-agent with every tool.** Split by task, give each only its tools, route with `AdaptiveAgent` or a supervisor.
- **Retrying non-idempotent tools** or marking tools idempotent without an idempotency key.
- **Tenant from the request body.** Always the token.
- **Shared caches without scope**; semantic caching with a loose threshold.
- **Approvals inside queue jobs.** Use workflow approval nodes.
- **Unbounded loops/contexts**: no step/cost limits, no summarisation, giant `top_k`.
- **Trusting guards as a sandbox.** They are one layer; the design must survive a fully compromised model.
- **No evals.** Prompt changes are code changes; they need tests.
- **Putting secrets in prompts, tool results or memory.**
- **Running dev conveniences in prod**: `--yes`, `--no-auth`, `NoAuth`, `ScriptedLlm`, in-memory stores, `allow_unsandboxed`.
