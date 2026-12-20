# Changelog

All notable changes to Ruxiq are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the crates follow [Semantic Versioning](https://semver.org/): while the version is `0.y.z`, a minor release (`0.2.0`)
may break the public API and a patch release (`0.1.1`) will not. Every crate in the workspace shares one version.

## [Unreleased]

## [0.1.0] - 2026-12-20

The first public release.

Option structs that are likely to grow (`AgentConfig`, sandbox `Limits`, loader, store and client configurations) are
`#[non_exhaustive]`: build them from `Default::default()` and set fields, so new options can arrive in minor releases.

### Models (`ruxiq-models`)

- Chat providers for OpenAI (and OpenAI-compatible servers), Anthropic, Gemini (AI Studio key or Vertex AI through
  Application Default Credentials) and Ollama, with streaming, tool calls, structured output, reasoning settings and
  token usage.
- Images, documents and audio attached to messages (`Message.attachments`), with MIME and size limits.
- Embeddings from OpenAI, Gemini and Ollama.
- Routing, fallbacks, retries and prompt templates; `ruxiq_models::http` for writing your own provider.

### Agents and tools (`ruxiq-agent`, `ruxiq-tools`, `ruxiq-macros`)

- A tool-calling agent loop over serializable run state: approvals, guards, hooks before and after the agent, model and
  tools, limits, recovery, background runs and instruction templates (`{state.key}`, `{artifact.name}`).
- Typed tools with JSON-schema validation, permissions, risk levels, rate limits and circuit breakers. Built-in file,
  shell, HTTP, SQL and code tools are sandboxed, and an OpenAPI toolset turns an API description into tools.
- `#[tool]`, `#[derive(ToolArgs)]` and `#[derive(GraphState)]`.
- The agent enforces its own model timeout and retries for every provider, fails a step clearly when the newest turn
  cannot fit the context window, and takes single settings through `AgentBuilder::configure`.
- Sandboxed code also caps the number of processes it may start (`Limits::max_processes`).

### Graphs and orchestration (`ruxiq-graph`, `ruxiq-workflow`, `ruxiq-multi`, `ruxiq-plan`)

- Stateful graphs: typed state with reducers, cycles, fan-out, checkpoints (memory, SQLite, PostgreSQL), interrupts,
  time travel, streaming modes, subgraphs, plus prebuilt ReAct, supervisor, swarm, sequential, parallel and loop
  graphs.
- Durable workflows with approvals and compensation; multi-agent handoff, delegation and routing; planning.

### Retrieval and memory (`ruxiq-rag`, `ruxiq-memory`, `ruxiq-cache`)

- Loaders (files, web, Git, HTTP APIs, SQLite, S3 and other object stores), parsers, chunkers, embedding, vector stores
  (in memory, SQLite, Qdrant, pgvector), keyword indexes (BM25, SQLite FTS5, PostgreSQL), hybrid search, query
  transforms, reranking, entity graphs, access control and citations.
- Short and long term memory with tenant isolation; caches for models, tools and retrieval.

### Sessions, evaluation and safety (`ruxiq-session`, `ruxiq-eval`, `ruxiq-sec`, `ruxiq-auth`)

- Sessions with app, user and temporary state, versioned artifacts (file system, PostgreSQL, S3).
- Eval sets with tool-trajectory matching, LLM judges, reports and regression comparison.
- Injection and PII detection, content and tool policies, rate limits shared across processes; JWT, OpenID Connect and
  token introspection.

### Serving and operations (`ruxiq-serve`, `ruxiq-grpc`, `ruxiq-a2a`, `ruxiq-mcp`, `ruxiq-worker`, `ruxiq-obs`, `ruxiq-store-postgres`)

- HTTP, streaming and WebSocket API and a gRPC API, both with TLS; the Agent2Agent protocol; MCP client and server.
- Durable background jobs, schedules and worker pools; metrics, traces and OTLP export.
- One PostgreSQL backend for runs, memory, jobs, workflows, checkpoints, sessions, artifacts, cache, vectors, full-text
  search and rate limits, shared between processes and hosts.

### Configuration and tooling (`ruxiq-config`, `ruxiq-cli`, `ruxiq-testkit`, `ruxiq`)

- Agents, tools, graphs, workflows, knowledge bases, memory and stores from TOML, YAML or JSON, with a `Catalog` for
  registering your own components by name.
- The `ruxiq` command line: scaffold, check, run, chat, serve, evaluate and sync knowledge bases.
- A scripted model, a deterministic embedder and conformance suites for every pluggable trait.
- The umbrella crate `ruxiq` with feature flags, `ruxiq::prelude`, runnable examples and a hardened container image.

### Behaviour settled by pre-release testing

Scenario testing of every crate fixed the following before the first release; they are
listed because code written against earlier snapshots may notice them.

- **Agents and tools**: single settings through `AgentBuilder::configure`, toolsets through `AgentBuilder::tools`; the
  agent enforces model timeouts and retries for every provider; `reqwest::Method` is re-exported for `RestTool`;
  `RestTool` path values cannot step out of the declared endpoint; `SqlTool` table allow-lists also hide the schema.
- **Evaluation and safety**: `forbid_execution` for attack cases (a tool that was refused does not fail the case);
  `InjectionGuard` normalises spacing, look-alike letters, zero-width characters and leetspeak before matching.
- **Memory**: `memory_tools` write only the caller's own scope (`shared_memory_tools` for deliberately shared ones);
  `erase` removes the text from disk (secure delete); `MemoryStore::list_scopes` reads only the scopes asked for; a
  failed contradiction check keeps the memory.
- **Retrieval**: `RagAnswerer::answer_query` takes a full `Query` (access context, filter, minimum score);
  `KnowledgeBase::with_ingestor` keeps the tenant, redactor, dedup and enrichment; deduplication is atomic.
- **Spending is counted where it happens.** `ToolContext::spend` (`Spend`, `SpendTotals`) carries the tokens and cost of
  delegated agents, argument repairs, reflection reviews and summaries into the calling run's `usage`, cost and
  budgets. Pattern reports (`PipelineReport`, `PanelReport`, `DebateReport`, `SwarmReport`) gain `usage` and `runs`
  and are `#[non_exhaustive]`. A swarm member's turn ends when it hands over.
- **Credentials stay on their host.** Model, MCP, A2A, retrieval and API-loader HTTP clients follow redirects only within
  the original origin. `WebLoader` refuses names that resolve to private addresses (unless allowed).
- **Bounded inputs.** MCP messages are capped at `MAX_MESSAGE_BYTES` (16 MiB) on every transport and oversized lines get
  a parse error instead of a hang; model-written SQL cannot build values over 1 MiB (`SqlTool::max_value_bytes`).
- **Plugins** get only what the host grants (`ProcessOptions::grant_network`, `grant_read_paths`, `allow_unsandboxed`),
  and dependency errors name the missing plugin or the cycle.
- **Retrieval**: `VectorRetriever` refuses an embedder that is not the store's model; `ApiLoader` reports a page cap or
  pagination loop as an error instead of deleting the rest.
- **Orchestration**: `ExecutionStatus::Cancelled` for plans, which no longer replan on cancel; `Plan::fit` puts back
  optional work that fits after all and every drop is reported; `McpHub` registration is all-or-nothing; `Blackboard`
  versions are never reused.
- **Workflows** stop when progress cannot be saved, `FileStateStore` flushes to disk before a save returns, and `resume`
  refuses a definition that dropped unfinished nodes.
- **Queues**: job stores page through every due job, so a refused backlog cannot starve other tenants; fallback runs
  keep the lease; schedules survive the clock stepping back.
- **Auth**: an empty subject or tenant claim identifies nobody; an unreachable JWKS provider is retried at most every
  30 s while the cached keys keep working.
- **A2A**: waits honour the caller's deadline (no fixed 60 s cut-off) and time-outs are `A2aError::Timeout`;
  `max_tasks` never evicts work in progress, and new tasks are refused (`-32000`) while it is reached.
- **Configuration**: `${VAR}` is substituted inside parsed string values, so a secret can neither change the file's
  structure nor appear in a parse error; a set-but-empty API key variable is a startup error.
- **Builds**: `ruxiq-rag` compiles warning-free with any single feature (its redirect helper is built only with
  `qdrant` or `rerank-http`); `serde_json` 1.0.157 or newer (RUSTSEC-2026-0649, -0650, -0659).
- **Security hardening**: the shell tool (`ShellTool`, config `tools.shell`) runs programs with a cleared environment,
  so API keys and other secrets never reach them; pass variables with `.env()` / `.inherit_env()` (config `env`,
  `inherit_env`). `write_file` refuses dangling symlinks that would lead out of its root, and `read_file` stays within
  its 1 MiB limit even if the file grows while it is read. The HTTP tools and `WebLoader` also refuse IPv6 addresses
  that reach internal IPv4 ones (NAT64, 6to4, IPv4-compatible) and reserved IPv4 ranges. `WebLoader` reads at most
  500 KiB of `robots.txt` and `max_bytes` of each sitemap.

### Documentation and project

- Developer documentation lives in `docs/`: a guide per crate (including the macros), plus guides for combining
  crates, testing, extending Ruxiq with your own components, and troubleshooting. Every Rust sample is compile-checked
  and the stated behaviour is verified by `docs/tools/check_samples.py --claims`.
- CI runs in tiers: pull requests get lint, tests, the dependency audit and only the checks for what they touch;
  merges to `dev` and release pull requests add PostgreSQL tests, examples, documentation claims, MSRV and per-feature
  builds; release pull requests and tags add public-API, semver, packaging, latest-dependency and fuzzing checks.

[Unreleased]: https://github.com/Octophyn/ruxiq/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Octophyn/ruxiq/releases/tag/v0.1.0
