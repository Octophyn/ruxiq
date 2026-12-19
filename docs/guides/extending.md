# Extending Ruxiq

Every part of Ruxiq that touches the outside world is a trait: model providers, embedders, tools, guards, hooks, stores, vector stores, caches, loaders. You extend Ruxiq by implementing one, proving it with its **conformance suite**, and plugging it in, either in code or by name from a config file through the `Catalog`.

Your implementation then fits everywhere the built-in one does: agents, graphs, workflows, the knowledge base, the servers and the `ruxiq` command.

## Contents

1. [The three steps](#the-three-steps)
2. [Extension points](#extension-points)
3. [Worked example: provider, guard and context provider](#worked-example-provider-guard-and-context-provider)
4. [Plugging it in from a config file](#plugging-it-in-from-a-config-file)
5. [Proving it with conformance suites](#proving-it-with-conformance-suites)
6. [A custom store](#a-custom-store)
7. [Plugins: extensions in another process](#plugins-extensions-in-another-process)
8. [Rules every extension must follow](#rules-every-extension-must-follow)

## The three steps

1. **Implement the trait.** Each is `Send + Sync` and uses `#[async_trait]`. Most have default methods, so you write only what you need.
2. **Run its conformance suite** from `ruxiq-testkit` in your tests. It checks the behaviour the rest of Ruxiq relies on, such as tenant isolation, ordering, idempotency, streaming and error mapping.
3. **Plug it in.** Pass it to a builder (`Agent::builder(..).guard(..)`, `KnowledgeBase::new(..)`, `Engine::new().store(..)`), or register it on a `Catalog` so a config file can name it.

## Extension points

| You want | Implement | Crate | Conformance suite (`ruxiq-testkit` feature) | `Catalog` method |
|---|---|---|---|---|
| A model provider | `LLM` | `ruxiq-models` | `conformance::llm` (`models`) | `.llm(name, llm)`, `.llm_provider(name, factory)` |
| An embedding provider | `EmbeddingModel` | `ruxiq-models` | `conformance::embedding` (`models`) | `.embedder(name, model)` |
| A tool | `Tool`, or `FnTool` / `#[tool]` | `ruxiq-tools` | `conformance::tool` (`tools`) | `.tool(tool)` |
| Credentials for OpenAPI tools | `CredentialProvider` | `ruxiq-tools` | | `.credentials(name, p)` |
| Choosing tools per turn | `ToolSelector` | `ruxiq-tools` | | `.tool_selector(name, s)` |
| Shared rate limits | `RateLimitBackend` | `ruxiq-tools` | `conformance::rate_limit_backend` (`tools`) | `.limits(b)` |
| Allow, rewrite or block text | `Guard` | `ruxiq-agent` | `conformance::guard` (`guards`) | `.guard(name, g)` |
| Change a run at six points | `Hook` | `ruxiq-agent` | | `.hook(name, h)` |
| Ask a person inline | `Approver` | `ruxiq-agent` | | `.approver(name, a)` |
| Add context to each turn | `ContextProvider` | `ruxiq-agent` | | `.context_provider(name, p)` |
| Watch runs (metrics, audit) | `Observer` | `ruxiq-agent` | | `.observer(o)` |
| Keep runs | `RunStore` | `ruxiq-agent` | `conformance::run_store` (`runs`) | `.run_store(s)` |
| Keep memories | `MemoryStore` | `ruxiq-memory` | `conformance::memory_store` (`memory`) | `.memory_store(s)` |
| Keep vectors | `VectorStore` | `ruxiq-rag` | `conformance::vector_store` (`rag`) | `.vector_store(kb, s)` |
| Keyword search | `KeywordIndex` | `ruxiq-rag` | `conformance::keyword_index` (`rag`) | `.keyword_index(kb, i)` |
| Read a new source or format | `Loader`, `Parser` | `ruxiq-rag` | `conformance::loader`, `parser` (`rag`) | |
| Split text your way | `Chunker` | `ruxiq-rag` | `conformance::chunker` (`rag`) | |
| Rerank results | `Reranker` | `ruxiq-rag` | `conformance::reranker` (`rag`) | |
| Keep workflow state | `StateStore` | `ruxiq-workflow` | `conformance::state_store` (`workflow`) | `.workflow_store(s)` |
| Keep graph threads | `CheckpointStore` | `ruxiq-graph` | `conformance::checkpoint_store` (`graph`) | `.checkpoints(s)` |
| Keep sessions and artifacts | `SessionStore`, `ArtifactStore` | `ruxiq-session` | `conformance::session_store`, `artifact_store` (`sessions`) | `.sessions(s)`, `.artifacts(a)` |
| Queue jobs | `JobStore` | `ruxiq-worker` | `conformance::job_store` (`jobs`) | (pass to `WorkerPool::builder`) |
| Keep A2A tasks | `TaskStore` | `ruxiq-a2a` | `conformance::task_store` (`a2a`) | (pass to the A2A server) |
| Cache | `Cache` | `ruxiq-cache` | `conformance::cache` (`cache`) | `.cache(c)` |
| Verify callers | `Authenticator` | `ruxiq-serve` (implemented by `ruxiq-auth`) | | (pass to the server) |

The module docs show each trait's methods: [models](../modules/models.md#writing-your-own-provider), [tools](../modules/tools.md#by-implementing-tool), [agent](../modules/agent.md) (guards, hooks, approvers, context), [rag](../modules/rag.md), [testkit](../modules/testkit.md#conformance-suites).

## Worked example: provider, guard and context provider

An in-house model behind an HTTP API, a guard that keeps internal codenames out of answers, and a context provider that adds the caller's open tickets to each turn.

```rust,items
use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_agent::{ContextProvider, Guard, GuardContext, GuardVerdict};
use ruxiq_models::error::ModelError;
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::Prompt;
use ruxiq_models::response::{ChatResponse, ChatStream, StreamChunk, TokenUsage};
use ruxiq_tools::Principal;
use futures_util::stream;
use serde_json::Value;

/// A client for an in-house model. The key comes from the environment, never from a file.
pub struct InHouseLlm {
    model: String,
    base_url: String,
    api_key: String,
}

impl InHouseLlm {
    /// Builds the client from the config's `model` section. `api_key_env` names the variable that holds the key.
    pub fn from_spec(spec: &ruxiq_config::ModelSpec) -> Result<Self, String> {
        let var = spec.api_key_env.as_deref().ok_or("set `api_key_env` for the in-house provider")?;
        let api_key = std::env::var(var).ok().filter(|k| !k.trim().is_empty()).ok_or_else(|| format!("{var} is not set"))?;
        let base_url = spec.base_url.clone().ok_or("set `base_url` for the in-house provider")?;
        if !base_url.starts_with("https://") {
            return Err("the in-house provider needs an https:// base_url".into());
        }
        Ok(Self { model: spec.model.clone(), base_url, api_key })
    }
}

#[async_trait]
impl LLM for InHouseLlm {
    fn provider(&self) -> &str {
        "in-house"
    }
    fn model(&self) -> &str {
        &self.model
    }

    async fn run(&self, prompt: Prompt) -> Result<ChatResponse, ModelError> {
        // A real client sends `prompt` to `self.base_url` with `self.api_key` as a bearer token, maps HTTP
        // statuses with `ModelError::from_status`, and reports usage. This stand-in echoes the last message.
        let _ = (&self.base_url, &self.api_key);
        let last = prompt.messages().last().map(|m| m.content.clone()).unwrap_or_default();
        Ok(ChatResponse::new(format!("echo: {last}"), self.model.clone()).with_usage(TokenUsage::new(1, 1)))
    }

    async fn stream(&self, prompt: Prompt) -> Result<ChatStream, ModelError> {
        let r = self.run(prompt).await?;
        Ok(Box::pin(stream::iter(vec![Ok(StreamChunk::done(Some(r.usage)).with_text(r.text))])))
    }

    async fn run_json(&self, _prompt: Prompt, _schema: Value) -> Result<ChatResponse, ModelError> {
        Err(ModelError::Unsupported("structured output".into())) // say so rather than ignoring the schema
    }
}

/// Keeps internal codenames out of answers.
pub struct NoCodenames {
    pub words: Vec<String>,
}

#[async_trait]
impl Guard for NoCodenames {
    async fn check_output(&self, text: &str, _ctx: &GuardContext<'_>) -> GuardVerdict {
        match self.words.iter().find(|w| text.contains(w.as_str())) {
            Some(w) => GuardVerdict::Block(format!("mentions the internal codename {w}")),
            None => GuardVerdict::Allow,
        }
    }
}

/// Adds the caller's open tickets to the system prompt. Scoped by tenant and subject.
pub struct OpenTickets;

#[async_trait]
impl ContextProvider for OpenTickets {
    async fn provide(&self, _input: &str, principal: &Principal, _run_id: &str) -> Result<Option<String>, String> {
        let (Some(tenant), Some(user)) = (&principal.tenant, &principal.subject) else {
            return Ok(None); // no identity, no tickets
        };
        // Query your ticket system with a parameterised query for (tenant, user).
        Ok(Some(format!("Open tickets for {user} in {tenant}: none.")))
    }
}

/// Everything above, in a `Catalog`, so a config file can name it.
pub fn catalog() -> ruxiq_config::Catalog {
    ruxiq_config::Catalog::new()
        .llm_provider("in-house", |spec| Ok(Arc::new(InHouseLlm::from_spec(spec)?) as Arc<dyn LLM>))
        .guard("no-codenames", Arc::new(NoCodenames { words: vec!["PROJECT-FALCON".into()] }))
        .context_provider("tickets", Arc::new(OpenTickets))
}
```

The same pieces work without config, straight on the builder:

```rust,ignore
let agent = Agent::builder(Arc::new(InHouseLlm::from_spec(&spec)?))
    .guard(Arc::new(NoCodenames { words: vec!["PROJECT-FALCON".into()] }))
    .context_provider(Arc::new(OpenTickets))
    .build()?;
```

## Plugging it in from a config file

Names registered on the `Catalog` are what the file refers to:

```yaml,config
agents:
  helpdesk:
    system_prompt: "You help employees with IT questions."
    model:
      provider: in-house                 # the factory registered with .llm_provider("in-house", ..)
      model: helpdesk-7b
      base_url: https://models.internal.example.com
      api_key_env: INHOUSE_API_KEY       # the key stays in the environment or your secret manager
    guards:
      use: [no-codenames]                # runs after the built-in guards
    context: [tickets]                   # in order; a failing provider is logged and skipped
```

Your program loads the file and builds it with your catalog. `ruxiq check --build` uses the same code path, so a typo in a name fails at startup with the list of known names.

```rust,ignore
let cfg = ruxiq_config::Config::load(&[&ruxiq_config::FileSource::new("ruxiq.yaml")]).await?;
let app = cfg.build(&catalog()).await?;
let helpdesk = app.agent("helpdesk").expect("defined in ruxiq.yaml");
```

The `ruxiq` command doesn't know your types. To use custom components with `ruxiq serve` or `ruxiq worker`, build your own binary that creates the catalog and starts the server (see [serve.md](../modules/serve.md) and [cli.md](../modules/cli.md)), or ship them as [plugins](#plugins-extensions-in-another-process).

## Proving it with conformance suites

Put these next to your implementation. Suites panic with the scenario's name when something is wrong, for example `[stream] deltas add up to the final text`.

```rust,ignore
use ruxiq_testkit::conformance::{guard, llm, GuardCheck, GuardSamples, LlmCapabilities};

#[tokio::test]
#[ignore = "calls the in-house model; needs INHOUSE_API_KEY"]
async fn in_house_model_conforms() {
    let spec = /* the same ModelSpec your config uses */;
    let model = InHouseLlm::from_spec(&spec).unwrap();
    llm(&model, LlmCapabilities::text_only()).await; // claim only what it supports
}

#[tokio::test]
async fn codename_guard_conforms() {
    guard(
        &NoCodenames { words: vec!["PROJECT-FALCON".into()] },
        GuardSamples::new()
            .blocks(GuardCheck::output("PROJECT-FALCON ships in May"))
            .allows(GuardCheck::output("the release ships in May"))
            .allows(GuardCheck::input("when is the release?")),
    )
    .await;
}
```

| Suite | What it checks, in short |
|---|---|
| `llm` | text, streaming deltas add up, tool calls name an offered tool with schema-valid arguments, tool-result round trip, JSON fits the schema, usage reported, time limit |
| `embedding` | dimensions, batch order, empty and long input, determinism, optionally semantic closeness |
| `tool` | valid spec, schema enforced before the tool runs, examples succeed (also concurrently), cancellation, health check |
| `guard` | no panics on empty, control-character, multi-byte, 64 KiB and deeply nested input; deterministic unless `stateful()`; your expected verdicts |
| store suites | empty start, round trips, tenant isolation, listing order and paging, concurrent writers, idempotent deletes, the store-specific rules (for example job leases and refusals, task pruning that spares unfinished work) |

## A custom store

Store suites take a factory that returns an **empty** store each time. Use a fresh schema, collection or temporary directory per call:

```rust,ignore
#[tokio::test]
#[ignore = "needs DATABASE_URL"]
async fn my_run_store_conforms() {
    let url = std::env::var("DATABASE_URL").expect("set DATABASE_URL");
    ruxiq_testkit::conformance::run_store(|| {
        let url = url.clone();
        async move { MyRunStore::connect(&url, &format!("test_{}", uuid::Uuid::new_v4().simple())).await.unwrap() }
    })
    .await;
}
```

Look at `ruxiq-store-postgres` for complete examples of every store trait on one database ([store-postgres.md](../modules/store-postgres.md)). In particular:

- **Tenancy:** every row carries the tenant, and every query filters on it. The suites write as one tenant and read as another.
- **SQL:** parameterised queries only, never string concatenation.
- **Concurrency:** claims and leases use the database's locking (`FOR UPDATE SKIP LOCKED` or equivalent). Two workers must never both own a job.
- **Durability:** a write that returns `Ok` survives a crash. Return the error if it can't, so workflows stop instead of repeating side effects.

## Plugins: extensions in another process

To ship a tool without recompiling, or to run code you trust less, use `ruxiq-plugin`. A process plugin is a directory with a `plugin.toml` and any program that speaks MCP over stdio (Python, Node, Go…). It runs in a bubblewrap sandbox with a cleared environment and no network by default. **The manifest asks, the host grants:** a plugin gets network or extra read paths only if the host's `grant_network` / `grant_read_paths` allow it. See [plugin.md](../modules/plugin.md).

| | In-process (traits above) | Process plugin |
|---|---|---|
| Speed | a function call | a process round trip |
| Language | Rust | any |
| Isolation | none: same address space | sandboxed process; only what the host grants |
| Use for | your own code, stores, providers | third-party tools, tools in other languages |

## Rules every extension must follow

1. **Honour the `Principal`.** Scope reads and writes to its tenant. Refuse, don't guess, when the identity you need is missing.
2. **Never hold secrets in code or files.** Read them from environment variables (`api_key_env`) or your cloud secret manager. Don't log them, and keep them out of `Debug` output.
3. **Map errors honestly.** For models: `ModelError::from_status`, and `Unsupported` for features you lack. For tools: `ToolError::transient` for errors worth retrying, `ToolError::failed` for permanent ones. Retries and fallbacks depend on this.
4. **Be idempotent.** Durable runs are at-least-once: after a crash your tool or task may run again with the same input.
5. **Watch cancellation.** Long work should check `ToolContext::cancel` (tools) or `Ctx::cancel` (workflow nodes) and stop promptly.
6. **Encrypt what you store.** Custom stores should use TLS to their backend (`sslmode=require`, `https://`) and storage with encryption at rest.
7. **Validate input.** Treat model-chosen arguments as untrusted. The schema is checked before your tool runs, but ranges, paths and IDs are yours to check.
8. **Pass the suite in CI.** Re-run it when you upgrade Ruxiq. Suites gain scenarios as behaviour is pinned down.
