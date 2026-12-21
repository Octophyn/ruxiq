# Ruxiq technical documentation

<p align="center"><img src="assets/ruxiq-logo.png" alt="Ruxiq" width="320"></p>

Ruxiq (pronounced "rux-IQ": **Ru**st + **x** + **IQ**) is a pure-Rust platform for building production agentic AI applications: model access, tools with a security pipeline, a durable agent runtime, retrieval, memory, workflows, graphs, multi-agent
patterns, guardrails, observability, evaluation, serving (HTTP/gRPC/A2A), identity, and a job queue — as small crates that compose.

This folder is the developer guide. **Every Rust code sample is compile-checked against the real crates** (`tools/check_samples.py`), so what you read is what builds.

## Start here

| If you want to… | Read |
|---|---|
| Understand how the pieces fit and ship something real | [guides/production-guide.md](guides/production-guide.md) |
| Build your first agent in ten minutes | [guides/quickstart.md](guides/quickstart.md) |
| Run a program per feature | `crates/ruxiq/examples/` (`cargo run -p ruxiq --example quickstart --features agent,tools`) |
| Combine several crates (agent + RAG + memory + server + queue + Postgres …) | [guides/integration-recipes.md](guides/integration-recipes.md) |
| Test agents, tools, workflows and graphs without a model | [guides/testing.md](guides/testing.md) |
| Add your own model provider, tool, guard or store | [guides/extending.md](guides/extending.md) |
| Fix an error or find a quick answer | [guides/troubleshooting.md](guides/troubleshooting.md) |
| Know what each crate does, in depth | the module docs below |
| Deploy, secure and operate it | [production guide](guides/production-guide.md) → *Security*, *Deployment*, *Runbook* |
| Know what is deliberately not covered yet | [guides/known-limits.md](guides/known-limits.md) |

## Module documentation

| Layer | Doc | Crate | One line |
|---|---|---|---|
| Foundations | [models](modules/models.md) | `ruxiq-models` | LLM + embedding traits, Ollama/OpenAI/Anthropic, routing, streaming, structured output |
| | [tools](modules/tools.md) | `ruxiq-tools` | `Tool` trait, registry policy pipeline, built-in confined tools, OpenAPI toolsets, credentials, sandbox |
| | [macros](modules/macros.md) | `ruxiq-macros` | `#[tool]`, `#[derive(ToolArgs)]`, `#[derive(GraphState)]` (used through `ruxiq-tools`, `ruxiq-graph`, `ruxiq`) |
| | [mcp](modules/mcp.md) | `ruxiq-mcp` | Model Context Protocol client, hub and server |
| Runtime | [agent](modules/agent.md) | `ruxiq-agent` | The agent loop: limits, approvals, guards, hooks, recovery, run store, replay, patterns |
| | [session](modules/session.md) | `ruxiq-session` | Sessions with scoped state, versioned artifacts, and a runner |
| | [memory](modules/memory.md) | `ruxiq-memory` | Governed long-term memory with scopes, decay, audit |
| | [rag](modules/rag.md) | `ruxiq-rag` | Ingestion, chunking, hybrid retrieval, reranking, graph, answers with citations, evaluation |
| Orchestration | [workflow](modules/workflow.md) | `ruxiq-workflow` | Durable DAGs with approvals, compensation, resume |
| | [graph](modules/graph.md) | `ruxiq-graph` | Stateful graphs with cycles, threads, interrupts, time travel, streaming; sequential/parallel/loop workflows |
| | [multi](modules/multi.md) | `ruxiq-multi` | Supervisor, pipeline, panels, swarm, bus/blackboard, adaptive routing |
| | [plan](modules/plan.md) | `ruxiq-plan` | Planning with budgets, parallel execution, replanning |
| | [worker](modules/worker.md) | `ruxiq-worker` | Durable queue, worker pool, scheduler |
| Safety & quality | [sec](modules/sec.md) | `ruxiq-sec` | PII, injection, tool policy, content, rate-limit guards |
| | [eval](modules/eval.md) | `ruxiq-eval` | Case-based agent evaluation, eval-set files, trajectories, regression gating |
| | [obs](modules/obs.md) | `ruxiq-obs` | Metrics, cost, JSONL audit log, OpenTelemetry traces |
| | [cache](modules/cache.md) | `ruxiq-cache` | Scoped LLM / tool / retrieval caching |
| Interfaces | [serve](modules/serve.md) | `ruxiq-serve` | HTTP, SSE, NDJSON, WebSocket API |
| | [grpc](modules/grpc.md) | `ruxiq-grpc` | gRPC service (unary, streaming, chat) |
| | [a2a](modules/a2a.md) | `ruxiq-a2a` | Agent2Agent protocol server/client, durable task stores |
| | [auth](modules/auth.md) | `ruxiq-auth` | OIDC / JWT / introspection → `Principal` |
| Operations | [config](modules/config.md) | `ruxiq-config` | TOML/YAML/JSON configuration, layering, validation |
| | [plugin](modules/plugin.md) | `ruxiq-plugin` | In-process and sandboxed process plugins |
| | [store-postgres](modules/store-postgres.md) | `ruxiq-store-postgres` | PostgreSQL run/memory/job/workflow/graph/cache/session/artifact/A2A stores for multi-pod deployments |
| | [cli](modules/cli.md) | `ruxiq-cli` | The `ruxiq` command |
| Packaging | [ruxiq](modules/ruxiq.md) | `ruxiq` | Umbrella crate and feature matrix |
| Testing | [testkit](modules/testkit.md) | `ruxiq-testkit` | Scripted model, test embedder, stand-in model server, store conformance suites |

## Architecture

```text
                          ┌────────────────────────── interfaces ──────────────────────────┐
   clients ──────────────►│ serve (HTTP/SSE/WS)   grpc   a2a      ◄── auth (OIDC/JWT/keys)  │
                          └───────────────┬────────────────────────────────────────────────┘
                                          │ Principal (tenant, subject, permissions)
   queue / cron ─► worker ────────────────┤
                                          ▼
   config ─► builds ─►  ┌──────────── agent (the loop) ────────────┐        orchestration: workflow · graph · multi · plan
   plugins ─► tools     │ guards (sec) · approvals · recovery      │◄────── (agents are nodes, tools, workers)
                        │ limits · run store · context fitting     │
                        └───┬──────────┬───────────┬───────────┬───┘
                            ▼          ▼           ▼           ▼
                         models      tools        memory       rag          cross-cutting: obs · cache · eval
                    (LLM, embeddings) (registry,  (scoped,    (ingest,
                                      sandbox,     decaying)   retrieve,
                                      mcp)                     cite)
```

Crate dependency direction (arrows = "depends on"; `models` depends on nothing):

```text
models ◄─ tools ◄─ agent ◄─ { obs, sec, eval, workflow, graph, multi, plan, plugin, worker, serve ◄─ { grpc, a2a, auth } }
models ◄─ memory, rag        mcp ◄─ tools        cache ◄─ { models, tools, agent, (rag) }
config ◄─ everything it builds        cli ◄─ config + servers + worker
```

Design principles that run through every crate:

1. **Policy lives in code, not prompts.** Permissions, risk levels, approvals, sandboxing, tenant scoping and limits are enforced by the runtime; the model only proposes.
2. **Identity flows down.** One `Principal` (tenant, subject, permissions) travels from the request to every tool call, memory read, cache key and audit record.
3. **State is plain data.** Runs, workflows, jobs and memories are serialisable, so they can pause, resume, replay, roll back and move between processes.
4. **Fail closed.** Missing audience, missing tenant, unsandboxable plugin, unknown config key, absent access context → refuse, with a reason.
5. **At-least-once, idempotent.** Anything durable may run twice after a crash; side effects must tolerate it.
6. **Everything is a trait with a testable default.** `ScriptedLlm`, `HashEmbedder`, in-memory stores and injectable clocks make agents unit-testable without a network.

## Conventions used in the docs

- Samples marked ```` ```rust ```` are function bodies (async, `?` allowed) and are compiled; ```` ```rust,items ```` are top-level items, also compiled; ```` ```rust,ignore ```` are fragments that are shown but not compiled. Other fences (`yaml`, `toml`, `sh`, `json`, `proto`, `js`, `python`) are illustrations.
- Samples use `ScriptedLlm` (from `ruxiq_testkit`) and `HashEmbedder` so they run without a model; replace them with `Ollama` / `OpenAI` / `Anthropic` and a real `EmbeddingModel` in applications.
- "Principal", "scope", "tenant" always mean the identity types of `ruxiq-tools` / `ruxiq-memory` / `ruxiq-cache` described in their docs.

## Checking the docs

```sh
python3 docs/tools/check_samples.py                 # every Rust sample compiles; every YAML/TOML/JSON block tagged for checking is valid
python3 docs/tools/check_samples.py modules/rag.md  # one file
python3 docs/tools/check_samples.py --claims        # run the executable claims (tools/claims/*.rs) against the real crates
python3 docs/tools/check_samples.py --claims cache  # one claims file
```

- **Samples** are built in a scratch crate (`/tmp/ruxiq-doccheck`, sharing the workspace `target/`) that depends on every workspace crate with its optional features enabled.
- **Data blocks** tagged ```` ```yaml,config ````, ```` ```toml,config ````, ```` ```toml,plugin ````, ```` ```toml,cargo ````, ```` ```yaml,valid ```` or ```` ```json,valid ```` are validated: configs through `ruxiq-config`'s real schema, plugin manifests through `ruxiq-plugin`, Cargo snippets against the actual crates and their feature names.
- **Claims** are tests that assert what the prose says (defaults, error mappings, HTTP shapes, security behaviour, limits…) by running the real code — including a real `ruxiq serve` process, a fake OTLP collector and fake model-provider servers. A claim that fails means the doc or the code is wrong; fix whichever is.

Run all three after any API or behaviour change.
