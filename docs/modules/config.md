# `ruxiq-config` — declarative configuration

Define agents, tools, guards, caching, approval rules, workflows, graphs and background queues in **TOML, YAML or JSON**, layered from files and environment
variables, validated against a strict schema, and built into ready-to-run objects. This is what the `ruxiq` CLI runs on, and it is the recommended way to
operate agents in production: behaviour changes become reviewable diffs, not code deploys.

- Crate: `ruxiq-config` · umbrella feature: `config`
- Cargo features (default on): `mcp`, `sec`, `cache`, `builtin-tools`, `plugins`, `graph`, `memory`, `knowledge`, `sessions`; opt-in `openai`, `anthropic`, `gemini`, `s3` (`artifacts.s3` and `s3://` knowledge sources)
- Depends on: `ruxiq-agent`, `ruxiq-tools`, `ruxiq-models`, `ruxiq-workflow` (+ optional crates above)

## Contents

1. [A complete example](#a-complete-example)
2. [Loading: sources, layering, secrets](#loading-sources-layering-secrets)
3. [Validation](#validation)
4. [Building: `Catalog` and `App`](#building-catalog-and-app)
5. [Schema reference](#schema-reference)
6. [Services: memory, knowledge, cache, sessions, artifacts](#services-memory-knowledge-cache-sessions-artifacts)
7. [Workflows in config and templates](#workflows-in-config-and-templates)
8. [Graphs in config](#graphs-in-config)
9. [Queue and schedules](#queue-and-schedules)
10. [Reloading](#reloading)
11. [Errors](#errors)
12. [Production notes](#production-notes)

## A complete example

```yaml,config
# ruxiq.yaml
agents:
  support:
    system_prompt_file: prompts/support.md          # or system_prompt: "..."
    model:
      provider: anthropic                            # ollama | openai | anthropic | gemini | catalog
      model: claude-sonnet-5-5
      api_key_env: ANTHROPIC_API_KEY                 # keys never belong in files
      temperature: 0.2
      max_tokens: 1500
    limits:
      max_steps: 10
      max_total_tokens: 150000
      max_cost: 2.0
      context_tokens: 100000
      summarize_over: 60000
      model_timeout_secs: 90
    tools:
      use: [lookup_order, refund]                    # tools your code registered in the Catalog
      files:   { root: ./kb, writable: false }
      http:    { hosts: [api.example.com], max_bytes: 1048576 }
      search:  { searxng: "${SEARXNG_URL:-http://localhost:8080}", max_results: 5 }
      mcp:
        - { name: github, command: mcp-github, env: { GITHUB_TOKEN: "${GITHUB_TOKEN}" } }
      openapi:                                       # one tool per operation of an OpenAPI 3.x document
        - { spec: specs/orders.yaml, only: [getOrder, listOrders], credentials: { api_key: ORDERS_API_KEY } }
      max_tools: 32
    hooks: [audit]                                   # hooks your code registered: Catalog::hook("audit", ..)
    output_key: last_answer                          # in a session or workflow, the answer is saved under this key
    approval:
      require: [refund]                              # always ask a person
      deny: [{ tool: "delete_*", reason: "never from an agent" }]
      risk_threshold: sensitive                      # none | sensitive | dangerous (default)
    guards:
      pii: true
      injection: true
      deny_tools: [shell]
      forbid_arguments:
        - { tool: "*", pattern: "(?i)BEGIN (RSA )?PRIVATE KEY", reason: "private key" }
      max_input_chars: 8000
      rate_limit: { per_second: 0.5, burst: 5 }
    cache: { ttl_secs: 3600, max_entries: 5000, when: zero_temperature }

  support_fallback:                                  # a cheaper local agent for the queue's fallback below
    system_prompt: "You are a concise support assistant."
    model: { provider: ollama, model: "qwen3:4b" }

queue:
  path: /var/lib/ruxiq/jobs.db
  workers: 8
  lease_secs: 120
  per_tenant_limit: 3
  fallbacks: { support: support_fallback }
  schedules:
    - { name: digest, cron: "0 9 * * mon-fri", agent: support, input: "Summarise open tickets", no_overlap: true }
```

## Loading: sources, layering, secrets

`Config::load(&[sources…])` loads every source in order, **later sources win**, merges them (tables merge key by key; lists and scalars are replaced), then validates.

| Source | Reads |
|---|---|
| `FileSource::new(path)` | TOML, YAML or JSON chosen by extension; `${VAR}` substituted. `.optional()` tolerates a missing file (local overrides). |
| `EnvSource::prefix("RUXIQ")` | `RUXIQ__AGENTS__SUPPORT__MODEL__MODEL=claude-haiku-5-5` sets `agents.support.model.model`. Names are lower-cased, `__` descends a level, values parse as JSON when they can (`4`, `true`, `["a"]`) and text otherwise. |
| `StringSource::new(text, Format)` | Embedded defaults, tests, values fetched from a remote store. `.with_env(closure)` supplies the variables for `${…}`. |
| your own `ConfigSource` | Consul, S3, a database — implement `async fn load(&self) -> Result<Value>` and a name. |

```rust
use ruxiq_config::{Config, EnvSource, FileSource, Format, StringSource};

let defaults = StringSource::new("agent:\n  model: { provider: ollama, model: 'qwen3:4b' }\n", Format::Yaml);
let file = FileSource::new("ruxiq.yaml").optional();
let local = FileSource::new("ruxiq.local.yaml").optional();           // gitignored developer overrides
let env = EnvSource::prefix("RUXIQ");                                 // deployment-time overrides win last

let config = Config::load(&[&defaults, &file, &local, &env]).await?;
println!("{} agents", config.agents.len());
```

**Environment substitution**: `${NAME}` is replaced by the variable (an unset variable is an error naming it), `${NAME:-default}` supplies a default, `$${` writes a literal `${`.
Substitution happens after the file is parsed, inside string values only: a value (a password with a quote, a backslash or a newline) can never change the file's structure, and a parse error shows the `${NAME}` placeholder, never the secret. Comments are never substituted. Write placeholders inside quoted strings; a number or boolean from the environment comes from `EnvSource` instead. Prefer `api_key_env: NAME` to naming a secret inline; the key then never appears in the parsed config at all. A key variable that is set but empty (or only spaces) counts as missing, so building fails at startup with `NAME is not set` instead of the provider answering 401 later.

## Validation

`Config::from_value` (called by `load`) uses a strict schema: **unknown keys are errors** and messages carry the exact path, so a typo cannot silently disable a safeguard.

```rust
use ruxiq_config::{Config, Format, StringSource};

let bad = StringSource::new("agent:\n  model: { provider: ollama, model: m, temprature: 0.2 }\n", Format::Yaml);
let err = Config::load(&[&bad]).await.unwrap_err();
println!("{err}");     // invalid configuration at `agent.model.temprature`: unknown field `temprature`, expected one of …
```

Cross-field checks: model name required; provider a name (`ollama`, `openai`, `anthropic`, `gemini`, `catalog`, or one your code registers — resolved when building); temperature in 0–2; `max_steps ≥ 1`; not both `system_prompt` and `system_prompt_file`;
code languages in `python|shell|javascript`; each MCP server has exactly one of `command` or `url`; risk threshold and cache `when` values; schedules have exactly one of
`cron`/`every_secs` and refer to defined agents; queue `fallbacks` refer to defined agents; every workflow node does exactly one of `tool`/`task`/`agent`/`approval`/`set`.

## Building: `Catalog` and `App`

Config declares *what*; your code supplies *things config can only refer to by name*: custom tools, models, model providers, guards, approvers, context providers, tool selectors, workflow tasks, observers. That is the `Catalog`. Whatever you register fits in exactly where the built-in equivalent does.

```rust
use std::sync::Arc;
use ruxiq_config::{Catalog, Config, Format, StringSource};
use ruxiq_obs::Metrics;
use ruxiq_tools::{FnTool, NoArgs, ToolError};

let catalog = Catalog::new()
    .tool(Arc::new(FnTool::new("lookup_order", "Looks up an order.", |_: NoArgs| async move { Ok::<_, ToolError>("shipped") }).read_only()))
    .llm("corp-model", Arc::new(ruxiq_testkit::ScriptedLlm::new(vec![])))     // provider: catalog, model: corp-model
    .observer(Arc::new(Metrics::new()));                                              // attached to every agent built

let cfg = Config::load(&[&StringSource::new(
    "agent:\n  name: support\n  model: { provider: catalog, model: corp-model }\n  tools: { use: [lookup_order] }\n",
    Format::Yaml,
)])
.await?;
let app = cfg.build(&catalog).await?;
let agent = app.agent("support").expect("defined above");
let report = agent.run("where is order 7?").await?;
```

`Config::build` builds every agent first, then every workflow and graph (which can refer to the agents). `App { agents, workflows, graphs }` with `agent(name)` / `workflow(name)` / `graph(name)`. Building does the real work —
connects MCP servers, opens files and databases, probes sandboxes, loads plugins — so failures surface at startup (`ruxiq check --build` runs exactly this).

What config builds for an agent: the model (`provider`), `AgentConfig` from `limits`, a `ToolRegistry` from `tools` (catalog tools + built-in confined tools + MCP servers + plugin tools), an
`ApprovalPolicy` from `approval`, guards from `guards` (feature `sec`), and a `CachedLlm` from `cache` (feature `cache`). Using a section whose feature is compiled out is an **error**, not
a silent skip.

### Your own components

| Register in code | Refer to it in the file | Trait / signature | Check it with |
|---|---|---|---|
| `.tool(tool)` | `tools.use = ["name"]`, workflow `tool:` nodes | `ruxiq_tools::Tool` | `conformance::tool` |
| `.llm("name", llm)` | `model = { provider = "catalog", model = "name" }` | `ruxiq_models::llm::LLM` | `conformance::llm` |
| `.llm_provider("name", factory)` | `model = { provider = "name", model = "…", options = {…} }` | `Fn(&ModelSpec) -> Result<Arc<dyn LLM>, String>` | `conformance::llm` |
| `.guard("name", guard)` | `guards.use = ["name"]` (after the built-in guards) | `ruxiq_agent::Guard` | `conformance::guard` |
| `.approver("name", approver)` | `approval.approver = "name"` | `ruxiq_agent::Approver` | |
| `.hook("name", hook)` | `hooks = ["a", "b"]` (run in this order) | `ruxiq_agent::Hook` | |
| `.credentials("name", provider)` | `tools.openapi[].credentials_provider = "name"` | `ruxiq_tools::CredentialProvider` | |
| `.context_provider("name", p)` | `context = ["a", "b"]` (in order; a failing one is logged and skipped) | `ruxiq_agent::ContextProvider` | |
| `.tool_selector("name", s)` | `tools.selector = "name"` (at most `max_tools`, default 8) | `ruxiq_tools::ToolSelector` | |
| `.task("name", f)` | workflow and graph nodes `task: name` with `args` | `Fn(TaskCall) -> Future<Output = Result<Value, String>>` | |
| `.graph_node("name", node)` | graph nodes `node = "name"` | `ruxiq_graph::Node<JsonState>` | |
| `.router("name", f)` | graph routes `router = "name"` | `Fn(&JsonState) -> impl Into<Next>` | |
| `.reducer("name", f)` | graph state fields `reducer = "name"` | `Fn(Value, Value) -> Result<Value, String>` | |
| `.checkpoints(s)` | every graph | `ruxiq_graph::CheckpointStore` | `conformance::checkpoint_store` |
| `.observer(o)`, `.run_store(s)` | every agent | `Observer`, `RunStore` | `conformance::run_store` |
| `.embedder("name", model)` | `knowledge.<kb>.embedding = { provider = "catalog", model = "name" }` | `ruxiq_models::embedding::EmbeddingModel` | `conformance::embedding` |
| `.vector_store("kb", s)`, `.keyword_index("kb", i)` | `[knowledge.kb]` (instead of `sqlite`) | `ruxiq_rag::VectorStore`, `KeywordIndex` | `conformance::vector_store`, `keyword_index` |
| `.memory_store(s)` | `[memory]` | `ruxiq_memory::MemoryStore` | `conformance::memory_store` |
| `.cache(c)` | `[cache]` | `ruxiq_cache::Cache` | `conformance::cache` |
| `.sessions(s)`, `.artifacts(a)` | `[sessions]`, `[artifacts]` | `ruxiq_session::SessionStore`, `ArtifactStore` | `conformance::session_store`, `artifact_store` |
| `.limits(b)` | `limits.shared = true` | `ruxiq_tools::RateLimitBackend` | `conformance::rate_limit_backend` |
| `.workflow_store(s)` | workflows run through `App::engine()` | `ruxiq_workflow::StateStore` | `conformance::state_store` |

(`conformance::*` are in `ruxiq-testkit`; see `testkit.md`.)

A provider you register is used like a built-in one. The factory receives the whole `model` section, including free-form `options` that the built-in providers ignore:

```rust
use std::sync::Arc;
use ruxiq_config::{Catalog, Config, Format, StringSource};
use ruxiq_models::llm::LLM;

let catalog = Catalog::new().llm_provider("in-house", |spec| {
    let region = spec.options.get("region").and_then(|v| v.as_str()).unwrap_or("eu");
    let _ = (region, &spec.model, &spec.base_url, &spec.api_key_env); // build your client from these
    Ok(Arc::new(ruxiq_testkit::ScriptedLlm::new(vec![])) as Arc<dyn LLM>)
});
let cfg = Config::load(&[&StringSource::new(
    "agent:\n  model: { provider: in-house, model: summarizer-2, api_key_env: INHOUSE_KEY, options: { region: us } }\n",
    Format::Yaml,
)])
.await?;
let _app = cfg.build(&catalog).await?;
```

Memory recall is a context provider: `.context_provider("memories", Arc::new(MemoryContext::new(manager, "assistant")))`, then `context = ["memories"]` (see `agent.md`).

A workflow task gets the node's rendered `args`, the workflow `inputs`, earlier `nodes` outputs and the `run_id`; its result is the node's output:

```rust
use ruxiq_config::Catalog;
use serde_json::json;

let catalog = Catalog::new().task("score", |call| async move {
    let text = call.args["text"].as_str().unwrap_or_default().to_string();
    Ok(json!({ "score": text.len(), "run": call.run_id }))
});
```

```yaml,config
workflows:
  review:
    nodes:
      - id: score
        task: score
        args: { text: "{{inputs.draft}}" }
```

Names that are not registered fail the build with the list of names that are (`guard \`nope\` is not defined; known: pii-strict`).

## Schema reference

**Top level**: `agent` (one agent, named `agent.name` or `agent`), `agents` (map), `workflows` (map), `graphs` (map), `store`, `queue`, `plugins`, and the services sections `memory`, `knowledge`, `cache`, `sessions`, `artifacts`, `limits` (next section).

**`store`**: at most one of `runs_dir` (a directory, one file per run) or `postgres` (a connection string; write it as `${DATABASE_URL}`), plus an optional `schema` for Postgres. `workflows` (a directory; not with `postgres`, where workflow state is in the database) keeps workflow state so runs can be resumed. `threads` (a SQLite file) keeps the threads of graphs on one host, alone or next to `runs_dir`; with `postgres` they are in the database, and without either in memory. Every agent saves its runs there. `Config::build` opens `runs_dir` itself; for `postgres` your code passes the connected store to `Catalog::run_store` and, for graphs, `Catalog::checkpoints` (the CLI does), and building without it is an error. The connection string is redacted from `Debug` output.

**`agents.<name>`**: `name`, `system_prompt` | `system_prompt_file`, `model`, `limits`, `tools`, `approval`, `guards`, `cache`, `context` (registered context providers, in order), `hooks` (registered hooks, in order), `output_key` (the state key a session runner or graph workflow saves the answer under). The system prompt may use `{key}`, `{key?}` and `{artifact.name}` placeholders, filled in by session runners and workflows (see `agent.md`).

**`model`**: `provider` (`ollama`, `openai`, `anthropic`, `gemini`, `catalog`, or a registered provider), `model`, `host`/`port` (Ollama), `base_url` (any provider's endpoint; Ollama also reads `OLLAMA_HOST`, and the file wins), `project`/`location` (Gemini on Vertex AI, with application-default credentials; `location` defaults to `global`), `api_key_env` (preferred) or `api_key`, `temperature`, `max_tokens`, `thinking` (`off`, `low`, `medium`, `high` or a token budget; checked when loading), `options` (free-form, for registered providers). `check` rejects a setting the chosen built-in provider would not use, such as `host` with `openai` or `project` with `anthropic`.
Default key variables: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`); for Ollama a key is sent only when `api_key`/`api_key_env` is set.

**`limits`**: `max_steps`, `max_tool_calls`, `max_calls_per_step`, `parallel_tools`, `tool_concurrency`, `max_total_tokens`, `max_cost`, `context_tokens`, `summarize_over`, `model_timeout_secs`, `model_retries`,
`max_consecutive_tool_errors`, `max_identical_calls`, `stream` — the `AgentConfig` fields; see `agent.md`. Also `model_rate: { per_second, burst, key }`:
paces this agent's model calls (`key` defaults to `<provider>/<model>`; agents with the same key share the budget, across processes with `limits.shared`).

**`tools`**:

| Key | Meaning |
|---|---|
| `use` | Names of catalog tools to give this agent. |
| `files: { root, writable }` | Confined file tools under `root` (read-only unless `writable`). |
| `http: { hosts, max_bytes }` | HTTP fetch limited to `hosts` (all *public* hosts if empty — SSRF protections always apply). |
| `shell: { allow, cwd, timeout_secs, env, inherit_env }` | Run only the listed programs; no shell interpretation. Programs get a cleared environment: `env` sets variables, `inherit_env` passes named ones through. |
| `sql: { path, writable, tables, max_rows }` | SQLite access with table allow-list and row cap. |
| `code: { languages, timeout_secs, memory_mb, network, allow_weak_isolation }` | Sandboxed code execution; refuses to run without a sandbox unless `allow_weak_isolation`. |
| `search: { searxng, max_results }` | Web search through a SearXNG instance. |
| `mcp: [ { name, command | url, args, env, cwd, bearer_token_env, headers, timeout_secs } ]` | MCP servers; tools appear as `{name}__{tool}`. |
| `openapi: [ { spec, base_url, only, exclude, prefix, allow_private, credentials, basic, credentials_provider, max_bytes, timeout_secs } ]` | Tools from an OpenAPI 3.0/3.1 document (a file, or an `https://` URL). `credentials` maps a security scheme to the environment variable holding its token or key; `basic` maps a scheme to `[user variable, password variable]`; `credentials_provider` names a registered `CredentialProvider` used instead (per-user tokens). See `tools.md`. |
| `max_tools` | Offer the model at most this many tools. |
| `selector` | A registered tool selector that picks the tools for each task (up to `max_tools`, default 8). |

**`approval`**: `require` (always ask; `prefix*` patterns), `deny: [{tool, reason}]`, `allow` (never ask), `risk_threshold` (`none|sensitive|dangerous`, default `dangerous`), `approver` (a registered approver decides inline instead of the run stopping to wait).

**`guards`**: `pii`, `injection` (booleans), `allow_tools`, `deny_tools`, `forbid_arguments: [{tool, pattern, reason}]` (`tool: "*"` = all), `max_input_chars`, `ban: [regex]`, `rate_limit: {per_second, burst}`, `use` (registered guards, run after the built-in ones).

**`cache`**: `ttl_secs`, `max_entries` (1000), `when` (`always` | `zero_temperature`, default `always` — consider `zero_temperature` for anything user-facing). With a top-level `[cache]` section, agents use that shared cache instead of one of their own.

**`memory`** (agent): `recall` (default `true`: relevant memories are added to the context before each run), `tools` (`remember`, `recall`, `forget`), `limit` (memories recalled). Needs a top-level `[memory]`.

**`knowledge`** (agent): knowledge bases this agent can search; each becomes a `search_<name>` tool.

**`artifacts`** (agent): `true` gives the agent `save_artifact`, `load_artifact` and `list_artifacts`. Needs `[artifacts]`, and the agent must be run through a session runner (`App::runner`).

**`plugins`**: `dirs` (directories whose subdirectories are plugins), `namespaced` (prefix tools with the plugin name), `grant_network` (plugin names allowed the network their manifest asks for), `grant_read_paths` (host directories plugins may ask to read), `allow_unsandboxed` (run plugins without a sandbox, where none exists or a manifest turns it off — leave off).

## Services: memory, knowledge, cache, sessions, artifacts

These sections declare the stateful services agents share. Each is kept in **PostgreSQL** when `store.postgres` is set (the `ruxiq`
command line connects and passes the stores; your own program passes them to the `Catalog`, and building without them is an error), in
the **local file** the section names, or **in memory**. `App` exposes what was built: `app.memory`, `app.knowledge`, `app.sessions`,
`app.artifacts`, `app.workflow_store`, `app.runner(agent)` and `app.engine()`.

```yaml,config
memory:
  sqlite: data/memory.db            # omit for in memory; not with store.postgres

knowledge:
  handbook:                         # [a-z0-9_]{1,48}
    embedding: { provider: ollama, model: nomic-embed-text }   # or openai / gemini (api_key_env, base_url, dimensions) / catalog
    sqlite: data/handbook.db        # vectors and, with hybrid, the keyword index; omit for in memory
    hybrid: true                    # vector + keyword search, fused
    sources: [docs/handbook, "s3://acme-docs/handbook"]        # what `ruxiq knowledge sync handbook` ingests
    top_k: 5
    description: Searches the employee handbook.

cache:
  max_entries: 10000                # one cache for every agent with a `cache` section

sessions:
  sqlite: data/sessions.db
  auto_create: true                 # a turn in an unknown session starts it (default)

artifacts:
  dir: data/artifacts               # or s3: { bucket, region, endpoint, prefix, kms_key } (feature s3); omit both for in memory (or Postgres)
  max_bytes: 10485760
  allow: [text/plain, application/pdf]

limits:
  shared: true                      # tool limits and breakers, guards.rate_limit and limits.model_rate across processes

agents:
  helpdesk:
    model: { provider: ollama, model: qwen3:4b }
    memory: { recall: true, tools: true, limit: 5 }
    knowledge: [handbook]
    artifacts: true
    cache: { ttl_secs: 600, when: zero_temperature }
    limits: { model_rate: { per_second: 2, burst: 4 } }
```

| Section | Local | With `store.postgres` | Catalog entry |
|---|---|---|---|
| `[memory]` | `SqliteStore` (`sqlite`) or `InMemoryStore` | `ruxiq_memories` | `memory_store` |
| `[knowledge.<name>]` | `SqliteVectorStore` + `SqliteKeywordIndex` in one file, or in memory | pgvector + full text, collection `<name>` | `vector_store`, `keyword_index` (per name), `embedder` |
| `[cache]` | `MemoryCache` | `ruxiq_cache` | `cache` |
| `[sessions]` | `SqliteSessions` or `InMemorySessions` | `ruxiq_sessions` | `sessions` |
| `[artifacts]` | `FsArtifacts` (`dir`), `S3Artifacts` (`s3`) or in memory, inside `LimitedArtifacts` | `ruxiq_artifacts` unless `dir`/`s3` is set | `artifacts` |
| `limits.shared` | needs `Catalog::limits` | `ruxiq_rate_buckets`, `ruxiq_breakers` | `limits` |
| workflow state | `store.workflows` | `ruxiq_workflow_states` | `workflow_store` |

`App::sync_knowledge(name)` brings a knowledge base up to date with its `sources`: new and changed documents are ingested and documents
whose files or objects are gone are removed. A source is a local file or directory, or `s3://bucket/prefix` (feature `s3`; credentials,
region and `AWS_ENDPOINT_URL` come from the standard AWS variables).

```rust
use ruxiq_config::{Catalog, Config, Format, StringSource};

let cfg = Config::load(&[&StringSource::new(
    "knowledge:\n  notes:\n    embedding: { provider: ollama, model: nomic-embed-text }\n    sources: [./notes]\n",
    Format::Yaml,
)])
.await?;
let app = cfg.build(&Catalog::new()).await?;
for (source, report) in app.sync_knowledge("notes").await? {
    println!("{source}: {} added, {} removed", report.ingest.chunks_added, report.removed.len());
}
```

## Workflows in config and templates

```yaml,config+
workflows:
  triage:
    max_parallel: 4
    compensate_on_failure: false
    nodes:
      - id: classify
        agent: support
        input: "Classify this ticket as billing/tech/other: {{inputs.text}}"
      - id: fetch
        tool: lookup_order
        args: { id: "{{inputs.order_id}}" }
        retry: { attempts: 3, base_delay_ms: 500 }
        timeout_secs: 20
        after: []
      - id: notes
        map: "{{inputs.attachments}}"                  # fan-out; use {{item}} inside
        concurrency: 4
        agent: support
        input: "Summarise: {{item}}"
        after: [classify]
      - id: escalate
        approval: "Escalate order {{inputs.order_id}} ({{nodes.classify.text}})?"
        when: "{{nodes.classify.text}} contains billing"
        after: [classify, fetch]
      - id: result
        set: { category: "{{nodes.classify.text}}", order: "{{nodes.fetch}}" }
        after: [escalate]
        trigger: any_success                           # all_success (default) | any_success | all_done
        allow_failure: true
```

Each node does exactly one of `tool` (+ `args`), `task` (a registered function, + `args`), `agent` (+ `input`), `approval` (prompt text) or `set` (a value built from templates), plus the common `after`, `when`, `retry`, `timeout_secs`, `allow_failure`, `trigger`, and optionally `map` + `concurrency`
(not on approvals). Workflow semantics (state, resume, approvals, compensation) are those of `ruxiq-workflow`.

**Templates** (`ruxiq_config::template`): `{{inputs.x}}` (workflow inputs), `{{nodes.id}}` / `{{nodes.id.field}}` (finished nodes' outputs; agent nodes expose `text`, `status`, `tokens`), `{{item}}` inside `map`. A string that is **exactly one template keeps the
value's type** (a number stays a number); templates inside longer text become text. Paths walk objects by key and arrays by index (`items.0.name`). A missing path is an error naming it, except in `when` conditions and
shown prompts, where it renders empty. **Conditions** are `A op B` with `==`, `!=`, `>`, `>=`, `<`, `<=`, `contains` (numeric comparison when both sides are numbers); with no operator, text is true unless empty, `false`, `0` or `null`. The operator is the one you wrote: text filled in from a template is never read as one.

```rust
use ruxiq_config::template::{condition, render_str};
use serde_json::json;

let ctx = json!({ "inputs": { "n": 3 }, "nodes": { "score": 91 } });
assert_eq!(render_str("{{inputs.n}}", &ctx)?, json!(3));                 // type kept
assert_eq!(render_str("n is {{inputs.n}}", &ctx)?, json!("n is 3"));
assert!(condition("{{nodes.score}} >= 90", &ctx));
```

## Graphs in config

A graph (`graph.md`) over a state of named fields. The example loops until a person accepts:

```yaml,config+
graphs:
  post:
    recursion_limit: 20
    client_fields: [task]                 # what callers of a server may set (default: every field)
    state:
      task: {}                            # replaced by updates; null until set
      draft: {}
      feedback: { default: "" }
      log: { reducer: append, default: [] }
    nodes:
      - id: write
        agent: support
        input: "{{state.task}} {{state.feedback}}"
        update: { draft: "{{result.text}}", log: ["{{result.text}}"] }
      - id: review
        interrupt: { question: "Publish?", draft: "{{state.draft}}" }
        output: feedback
    edges:
      - { from: START, to: write }
      - { from: write, to: review }
    routes:
      - from: review
        cases: [{ when: "{{state.feedback}} == ok", to: END }]
        else: write
```

**`state`**: each field has a `reducer` (`replace` by default, `append`, `merge`, `add`, or one registered with `Catalog::reducer`) and a `default`. Nodes can only write declared fields.

**`nodes`**: each does exactly one of these.

| Key | Does | `result` |
|---|---|---|
| `agent` + `input` | Runs an agent. | `text`, and `json` when the text is JSON |
| `agent` + `chat: field` | The agent continues the conversation in a field with `reducer: append`, a list of `{role, content}`. | (updates the field itself) |
| `tool` + `args` | Calls a catalog tool, for the caller of the graph (with full permissions when there is none, as in workflows). | what it returns |
| `task` + `args` | Runs a function from `Catalog::task`; `inputs` is the state. | what it returns |
| `graph` + `args` | Runs another graph with `args` as its input. | its final state |
| `interrupt: value` | Stops and asks. | the answer |
| `node: name` | Runs a node from `Catalog::graph_node`. | (updates the state itself) |
| `set: {field: value}` | Updates fields from templates. | — |

`output: field` stores the result (an agent's text); `update: {field: template}` builds an update from `{{result…}}`, `{{state…}}` and `{{item}}`. `retry: {attempts, base_delay_ms}` and `timeout_secs` as in workflows.

**`edges`**: `from` and `to` are names or lists. Several in `to` run at the same time; several in `from` are waited for together (a join). `START` and `END` are the ends.

**`routes`** leave a node (or `START`) depending on the state: `cases` with `else` (default `END`); `each: "{{state.items}}"` with `to: node`, which runs the node once per item with `{{item}}`; or `router: name` with `to: [possible, targets]`, a function from `Catalog::router`.

**Graph settings**: `recursion_limit` (25), `max_concurrency` (16), `client_fields`, `interrupt_before`, `interrupt_after`.

The whole state is visible to callers of a served graph: leave out of it what they must not see, and leave fields that decide things (`approved`) out of `client_fields`.

## Queue and schedules

`queue` configures the durable job system used by `ruxiq worker` / `ruxiq enqueue` (see `worker.md`): `path` (SQLite file shared by all workers **on one host**, default `ruxiq-jobs.db`; leave it out with `store.postgres`, where the queue lives in the database), `workers` (4), `lease_secs`, `per_tenant_limit`,
`breaker_threshold` + `breaker_cooldown_secs` (stop an agent's jobs after N consecutive failures), `default_timeout_secs`, `fallbacks` (`primary: fallback` agent tried once when the primary runs out of attempts), `schedules`
(each: `name`, `cron` (five fields, **UTC**) **or** `every_secs`, `agent`, `input`, `tenant`, `priority`, `max_attempts`, `no_overlap`).

**What configuration does not cover**: memory, RAG, caches shared between processes and workflow state are wired in code (tools and models through the `Catalog`; stores through the library API, see `store-postgres.md`).

## Reloading

`Reloadable::new(vec![Box::new(FileSource::new(..)), …])` holds the merged settings; `reload()` re-reads, **keeps the working settings if the new ones are invalid**, and publishes changes to `watch()` subscribers.

```rust
use ruxiq_config::{Config, FileSource, Reloadable};

let settings = Reloadable::new(vec![Box::new(FileSource::new("ruxiq.yaml"))]).await?;
let mut changes = settings.watch();
tokio::spawn(async move {
    while changes.changed().await.is_ok() {
        let value = changes.borrow().clone();
        match Config::from_value(value) {
            Ok(cfg) => println!("config changed: {} agents (rebuild and swap them in)", cfg.agents.len()),
            Err(e) => eprintln!("ignoring invalid config: {e}"),
        }
    }
});
// trigger on SIGHUP, a file watcher, or a timer:
let changed = settings.reload().await?;
println!("changed: {changed}");
```

Reloading changes *settings*; you decide how to apply them (rebuild the `App` and swap an `ArcSwap`/`RwLock`). In-flight runs keep the agent they started with.

## Errors

`ConfigError`: `Io{path,message}`, `Parse{source_name,message}`, `MissingEnv(NAME)`, `Invalid{path,message}` (schema and cross-field problems — the path is the key), `Unresolved(msg)` (something refers to a catalog entry or a
compiled-out feature that does not exist), `Build{what,message}` (a component failed to start: MCP server unreachable, sandbox missing, bad regex).

## Production notes

- **Keep secrets out of files**: `api_key_env` and `${VAR}` only; check config into git, not credentials.
- **Layer by environment**: committed `ruxiq.yaml` → per-environment file → `EnvSource` last. Make the production layer small and explicit.
- **Run `ruxiq check --build` in CI** against the production config so a bad key, unreachable MCP server or missing sandbox fails the pipeline, not the first request.
- **Treat config as code**: it grants capabilities (`shell`, `files.writable`, `http.hosts`). Review diffs the way you review code, and prefer allow-lists (`hosts`, `allow`, `tables`) to open settings.
- **Share state through the database**: with several replicas, set `store.postgres` so memory, knowledge, sessions, caches and limits are the same for every replica; local files are per host.
- **Fail closed on features**: building with a section whose Cargo feature is off is an error — good; do not "fix" it by removing the guard section.
