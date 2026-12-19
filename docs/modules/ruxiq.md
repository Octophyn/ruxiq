# `ruxiq` — the umbrella crate

One dependency, feature-gated re-exports of every Ruxiq crate. Use it so your `Cargo.toml` names one crate and the versions can never drift apart; use the individual crates directly if you prefer to
depend on exactly what you use (they behave identically). The crates are not on crates.io: depend on them by path or from git.

```toml,cargo
[dependencies]
ruxiq = { version = "0.1", features = ["agent", "tools-builtin", "anthropic", "rag-sqlite", "serve", "obs-otlp", "sec", "worker", "config"] }
tokio = { version = "1", features = ["full"] }
```

```rust,ignore
use ruxiq::agent::Agent;           // re-export of ruxiq_agent
use ruxiq::models::llm::LLM;       // re-export of ruxiq_models
use ruxiq::tools::FnTool;
```

Nothing is enabled by default. A module is available as `ruxiq::<name>` exactly when its feature is on.

## Feature matrix

| Feature | Enables module | Also turns on |
|---|---|---|
| `models` | `ruxiq::models` (LLM, embeddings, router) | — |
| `openai`, `anthropic`, `gemini` | OpenAI-compatible / Anthropic / Gemini providers (also in `config`, when that is on) | `models` |
| `tools` | `ruxiq::tools` (Tool trait, registry, policy) | — |
| `tools-fs`, `tools-shell`, `tools-http`, `tools-code`, `tools-sql` | one built-in tool family each | `tools` |
| `tools-openapi` | `OpenApiToolset`: tools from an OpenAPI document | `tools` |
| `tools-builtin` | all built-in tools + sandbox | `tools` |
| `mcp`, `mcp-http` | `ruxiq::mcp` (HTTP transport with `-http`) | — |
| `rag` | `ruxiq::rag` (with `store-postgres`, its pgvector, full-text and entity-graph stores) | — |
| `rag-sqlite`, `rag-qdrant`, `rag-rerank-http`, `rag-parsers`, `rag-web`, `rag-git`, `rag-api`, `rag-code` | store / reranker / parsers (HTML, PDF, DOCX) / crawler / git / API loader / tree-sitter chunker | `rag` |
| `rag-object-store`, `rag-s3` | loaders for any `object_store` backend / S3 and S3-compatible buckets | `rag` |
| `rag-agent-tool` | retriever as an agent tool | `rag`, `tools` |
| `agent` | `ruxiq::agent` | — |
| `agent-memory` | `MemoryContext` in the agent | `agent`, `memory` |
| `memory`, `memory-sqlite`, `memory-agent-tool` | `ruxiq::memory`, SQLite store, `memory_tools` | (`tools` for the last) |
| `obs`, `obs-otlp` | `ruxiq::obs` (metrics, log; OTLP tracing with `-otlp`) | `agent` |
| `sec` | `ruxiq::sec` guards | `agent` |
| `eval` | `ruxiq::eval` | `agent` |
| `workflow` | `ruxiq::workflow` | `agent` |
| `graph` | `ruxiq::graph`, and graph support in `serve`, `grpc` and `config` when those are on | `agent`, `tools`, `models` |
| `graph-sqlite`, `graph-memory` | SQLite checkpoints; long-term memory in nodes | `graph` (and `memory`) |
| `multi` | `ruxiq::multi` | `agent` |
| `plan` | `ruxiq::plan` | `agent` |
| `plugin` | `ruxiq::plugin` | `agent` |
| `cache`, `cache-rag` | `ruxiq::cache` (retrieval cache with `-rag`) | (`rag` for the last) |
| `config` | `ruxiq::config` | — |
| `config-s3` | `artifacts.s3` and `s3://` knowledge sources in configurations | `config` |
| `serve` | `ruxiq::serve` (HTTP/SSE/WebSocket) | `obs` |
| `auth` | `ruxiq::auth` (OIDC/JWT) | `serve` |
| `grpc` | `ruxiq::grpc` | `serve` |
| `a2a` | `ruxiq::a2a` (with `store-postgres`, its PostgreSQL task store) | `agent` |
| `a2a-sqlite` | `SqliteTasks` | `a2a` |
| `session` | `ruxiq::session` (sessions, scoped state, artifacts, `Runner`) | `agent`, `tools` |
| `session-sqlite`, `session-object-store`, `session-s3`, `session-memory` | SQLite sessions; artifacts in S3/GCS/Azure; S3 shortcut; sessions into long-term memory | `session` (and `memory`) |
| `worker` | `ruxiq::worker` (queue, pool, scheduler) | `agent` |
| `store-postgres` | `ruxiq::store_postgres` (PostgreSQL stores) | `agent`, `memory`, `worker`, `workflow`, `graph`, `cache`, `session` |

## Typical selections

| Application | Features |
|---|---|
| Chatbot with tools | `agent`, `anthropic` (or `openai`), `tools-builtin`, `sec`, `obs` |
| RAG assistant | above + `rag-sqlite` (or `rag-qdrant`), `rag-parsers`, `rag-agent-tool`, `cache-rag` |
| API service | above + `serve`, `auth`, `obs-otlp` |
| Conversations with state, hand-overs, people in the loop | `agent`, `graph-sqlite` (or `graph` + `store-postgres`), `serve` |
| Chat assistant with per-user state and files | `agent`, `session-sqlite` (or `session` + `store-postgres`), `session-object-store`, `tools-openapi` |
| Background automation | `agent`, `worker`, `workflow`, `config` |
| Everything | list them all — there is deliberately no "full" feature, so a typo cannot silently pull in a sandbox or network crawler |

## Companion crates

- `ruxiq-cli` (the `ruxiq` command) — see `cli.md`.
- `ruxiq-testkit` (dev-dependency only: scripted model, test embedder, store conformance suites) — see `testkit.md`.

## Using it from your project

```toml
[dependencies]
ruxiq = { version = "0.1", features = ["agent", "anthropic", "serve"] }

[dev-dependencies]
ruxiq-testkit = "0.1"
```

The crates are at 0.1: until 1.0 a minor release may change the API (see `CHANGELOG.md`). Rust 1.90 or newer is required.
