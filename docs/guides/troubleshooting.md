# Troubleshooting and FAQ

Common errors, what causes them, and the fix. Messages in quotes are the ones Ruxiq prints. For behaviour that is deliberate rather than a bug, see [known-limits.md](known-limits.md).

## Contents

1. [Building and dependencies](#building-and-dependencies)
2. [Configuration](#configuration)
3. [Models](#models)
4. [Agent runs](#agent-runs)
5. [Tools and the sandbox](#tools-and-the-sandbox)
6. [Servers and authentication](#servers-and-authentication)
7. [Workflows, graphs and jobs](#workflows-graphs-and-jobs)
8. [Retrieval and memory](#retrieval-and-memory)
9. [Tests](#tests)
10. [Operations](#operations)
11. [FAQ](#faq)

## Building and dependencies

| Symptom | Cause | Fix |
|---|---|---|
| `error[E0658]` or "requires rustc 1.90" | Toolchain older than the minimum supported Rust version | `rustup update`; Ruxiq needs Rust 1.90 or newer (edition 2024) |
| "cannot find `ruxiq-graph` (or `ruxiq` with the `graph` feature) in Cargo.toml" | The derive can't find the crate it generates code for (renamed dependency, or the feature is off) | Turn on the feature, or say where it is: `#[graph(crate = "my_alias")]` / `#[tool(crate = "…")]` |
| A type or module "not found" in `ruxiq::…` | The umbrella crate's feature for it is off | Enable it, e.g. `ruxiq = { version = "0.1", features = ["agent", "rag"] }` (see [ruxiq.md](../modules/ruxiq.md)) |
| Can't construct a struct with `Foo { .. }`, "cannot create non-exhaustive struct" | Options and reports are `#[non_exhaustive]` so fields can be added without breaking you | Use the constructor and builder methods (`Foo::new().x(..)`), or `Foo::default()` and assign fields |
| Very slow builds, or the disk fills up | `target/` grows large with many features and test binaries | `cargo clean` now and then; `CARGO_INCREMENTAL=0` in CI; enable only the features you use |

## Configuration

| Symptom | Cause | Fix |
|---|---|---|
| An unknown-field error at load | A misspelled key. Unknown keys are refused, never ignored | Fix the spelling; the error names the field and its location |
| "`guard` `nope` is not defined; known: pii-strict" (same for tools, hooks, providers…) | The file names something your code didn't register on the `Catalog` | Register it (`Catalog::guard("nope", ..)`), or fix the name |
| "caching is not compiled in; enable the `cache` feature of ruxiq-config" (also `sessions`, `builtin-tools`, …) | The file uses a section whose feature is off. That's an error, not a silent skip | Enable the named feature of `ruxiq-config` (or the `ruxiq` umbrella) |
| "environment variable `X` is not set (use `${X:-default}` to give it a default)" | A `${X}` placeholder has no value | Set it in the environment or your secret manager, or give a default |
| "OPENAI_API_KEY is not set" (or `ANTHROPIC_API_KEY`, or your `api_key_env`) at startup | The key variable is missing **or empty**. A blank key fails at startup instead of causing 401s later | Set the variable to the real key |
| "max_steps must be at least 1" | `limits.max_steps: 0` | Use 1 or more (default 12) |
| "unknown file type; use .toml, .yaml, .yml or .json" | The config file has another extension | Rename it, or use `StringSource` with an explicit `Format` |
| A secret appears in an error | It can't: substitution happens after parsing, inside string values only, and errors show the `${NAME}` placeholder | If you see one, report it as a security bug |

Run `ruxiq check` (schema and references) and `ruxiq check --build` (also connects MCP servers, opens stores, probes sandboxes) to catch all of these before deploying.

## Models

| Symptom | Cause | Fix |
|---|---|---|
| Connection refused to `localhost:11434` | Ollama isn't running, or listens elsewhere | `ollama serve`; set `host` / `port` / `base_url` in the model section |
| 401 / 403 from a provider | Wrong or expired key, or the key lacks access to the model | Check the key's variable and the model name |
| 429, retries, then failure | Provider rate limit | Lower concurrency; set `model_retries`; add a fallback model (`Router`) or a shared limit (`limits.shared`) |
| `ModelError::Unsupported` | The model or provider lacks a feature you asked for (tools, JSON schema, images, thinking settings) | Use a model that has it, or drop the option. See the per-provider notes in [known-limits.md](known-limits.md#models) |
| Anthropic rejects `Thinking::Off` | Current models don't accept it | Leave thinking unset, or use `Low` |
| Tool calls come back as plain text | The model is too small or doesn't support tool calling | Use a tool-capable model; keep tool descriptions short and the tool count low (`tools.selector`, `max_tools`) |
| Costs are zero | The model layer reports **usage**, not money | Attach `ruxiq_obs` cost tracking with your prices ([obs.md](../modules/obs.md)) |

## Agent runs

| Status or error | Meaning | Fix |
|---|---|---|
| `RunStatus::WaitingApproval` | A tool needs a person (risk threshold, or `approval.require`) | Answer with `agent.resume(state, decisions, ..)`, or register an `Approver` |
| `RunStatus::LimitReached { limit: Steps }` | The model used every step without finishing | Raise `max_steps`, improve the prompt, or `continue_run` for a fresh allowance |
| `LimitReached { limit: Tokens / Cost / ToolCalls }` | A budget ran out | Raise the budget, or enable context fitting (`context_tokens`, `summarize_over`) |
| `RunStatus::Failed { reason: "stopped by a hook: …" }` | A hook returned `Abort` | See the hook's reason |
| A guard blocked the input or output | `ruxiq-sec` or your guard matched | Check the guard's reason in the run; tune or remove it |
| The model keeps calling the same failing tool | It gets the error back, but its retries don't help | Make the error message say what to change; mark permanent failures `ToolError::failed` |
| `AgentError::State` on resume | You answered a call that wasn't pending, or resumed a run that isn't waiting | Use `report.pending_approvals[..].call_id`; resume only `WaitingApproval` runs |
| `AgentError::Config` at `build()` | Invalid settings (for example `max_steps: 0`); `AgentError::Tool` for a tool that fails to register | The message names the setting |

## Tools and the sandbox

| Symptom | Cause | Fix |
|---|---|---|
| `ToolError::InvalidInput("unknown argument `cty` …")` | The model misspelled an argument. Unknown arguments are refused so typos don't pass silently | Nothing; the model gets the error and corrects itself. If it recurs, improve the parameter descriptions |
| `ToolError::Denied` | The caller's `Principal` lacks a permission the tool requires | Grant it (`Principal::grant("orders:refund")`, or the token's scopes / roles) |
| "could not start the sandbox (`bwrap`): …" | bubblewrap isn't installed, or user namespaces are disabled (some containers) | Install `bubblewrap`, allow unprivileged user namespaces, or run the code tool in a separate locked-down container |
| HTTP tool refuses an address | Egress protection blocks private and loopback addresses by default | Add the host to the allow-list. `allow_private_addresses()` turns the check off: **DEVELOPMENT ONLY - NOT SECURE FOR PRODUCTION** |
| HTTP tool ignores `HTTPS_PROXY` | Egress-guarded clients connect directly so the address check can't be bypassed | Expected. See [known-limits.md](known-limits.md#tools) |
| `ToolError::Timeout` | The tool's `timeout` passed | Raise it, or make the tool `long_running` and run it as a job |
| An MCP server fails at startup | The command isn't on `PATH`, or it needs an environment variable | Run the command by hand; pass variables with `env: { NAME: "${NAME}" }` |

## Servers and authentication

| Symptom | Cause | Fix |
|---|---|---|
| "refusing to serve plaintext on 0.0.0.0:8080: pass --tls-cert and --tls-key, or --insecure-plaintext if TLS is terminated in front" | Non-loopback addresses need TLS | Give a certificate, or terminate TLS at a load balancer and pass `--insecure-plaintext` |
| 401 "unknown API key" | The key isn't registered | Register it with a `Principal` that has a subject or tenant |
| 403 for a valid key or token | The credentials carry neither a subject nor a tenant, so the run would have no owner | Give the key a subject (`Principal::anonymous().subject("billing")`). `allow_anonymous(true)` is for local use: **DEVELOPMENT ONLY - NOT SECURE FOR PRODUCTION** |
| "the token is for a different audience" | The JWT's `aud` doesn't match the configured audience | Issue tokens for your API's audience, or fix `--audience` |
| "JwtAuthenticator has no audience configured; refusing every token" | Ruxiq never accepts tokens without checking the audience | Set the audience |
| Tokens with an empty `sub` or tenant are refused | Empty identity claims are treated as missing | Fix the identity provider's claim mapping |
| A2A: every message is refused (401) | "A2A server has no authenticator" | Set `.authenticator(..)` on the A2A server |
| A2A: JSON-RPC error -32000 (busy) | The server holds its maximum of unfinished tasks | Retry later, raise `max_tasks`, or add instances with a shared `TaskStore` |
| Can't see or cancel another user's run | Runs belong to their owner (tenant + subject) | Expected: tenant isolation |
| Cancel answers "not found" on another instance | The instances don't share a `RunStore` | Share one (`PostgresStore`) |

## Workflows, graphs and jobs

| Symptom | Cause | Fix |
|---|---|---|
| Workflow `Failed`: "progress could not be saved (…); stopped so no more work runs unrecorded — fix the store and resume" | The state store failed (disk full, database down). The run stops so side effects aren't repeated after a crash | Fix the store, then `Engine::resume` |
| `resume` refuses the definition | The new definition is missing nodes the saved run hasn't finished | Resume with a definition that still has those nodes |
| Graph: `GraphError::Conflict` | Two nodes of one step wrote the same `replace` field | Give the field a reducer (`append`, `merge`, `add`), or route so only one writes it |
| Graph stops with the recursion limit | Routing never reaches `END` (default limit: 25 steps) | Fix the route condition, or raise `recursion_limit` |
| Graph: conflict when two processes advance one thread | Only one process may advance a thread at a time | Send a thread's requests to one instance |
| Jobs run twice | Delivery is at-least-once: a worker crashed or its lease expired mid-job | Make job handlers idempotent; lengthen the lease for long jobs |
| One tenant's jobs wait behind another's | Per-tenant concurrency limits apply per pool process | Set per-tenant limits; run more workers |
| Scheduled runs missing after an outage | Occurrences missed while every worker was down aren't back-filled; a clock jump forward skips missed occurrences rather than enqueueing a burst | Enqueue catch-up jobs yourself if you need them ([worker.md](../modules/worker.md)) |

## Retrieval and memory

| Symptom | Cause | Fix |
|---|---|---|
| Poor search results in tests | `HashEmbedder` matches words, not meaning | Expected in tests; use a real embedding model for quality |
| Filtered pgvector searches return fewer than `top_k` | pgvector older than 0.8 has no iterative index scans | Upgrade pgvector |
| Slow search over many chunks with SQLite | `SqliteVectorStore` is brute force (about 100k chunks) | Use `PgVectorStore`, `QdrantVectorStore` or your own `VectorStore` |
| Re-ingesting re-embeds everything | Content or chunking settings changed, so chunk hashes differ | Expected when content changes; unchanged chunks are skipped |
| A user sees another tenant's documents or memories | Data was written without a tenant or scope, or a custom store ignores it | Always pass the `Principal` or scope; run the conformance suite on custom stores |

## Tests

| Symptom | Cause | Fix |
|---|---|---|
| "the scripted model ran out of replies" | The agent made more model calls than you scripted. Often a real bug: a loop, or a missing tool result | Check `llm.prompts()` to see what it was asked; script the extra reply only if the behaviour is right |
| A `ruxiq-testkit` conformance function "not found" | Its feature is off | Enable it, e.g. `features = ["jobs"]` ([testkit.md](../modules/testkit.md)) |
| A crate's tests don't compile alone in this repository | They use a conformance suite behind a feature | `cargo test -p ruxiq-workflow --features ruxiq-testkit/workflow` (likewise `jobs`, `a2a`) |
| Rate-limit or lease tests take seconds | They use real time | Expected |
| PostgreSQL tests are skipped | They're `#[ignore]` and need a database | `scripts/test-postgres.sh` |

## Operations

| Symptom | Cause | Fix |
|---|---|---|
| `ruxiq serve` / `worker` doesn't stop at once | On Ctrl-C or SIGTERM it drains running work first (30 s by default) | Give the supervisor a termination grace period longer than the drain and your longest tool call |
| Memory grows over days | Sessions, checkpoints and finished runs are kept until deleted; there's no automatic expiry yet | Delete old threads, sessions and runs on a schedule (a cron job through `ruxiq-worker`) |
| Traces don't appear | No OTLP endpoint, or the exporter can't reach the collector | Set the endpoint and check the collector logs ([obs.md](../modules/obs.md)) |
| Limits differ between instances | Without a shared `RateLimitBackend`, limits are per process | `limits.shared = true` with `PostgresStore` |

## FAQ

**Do I need a GPU or a paid API to try Ruxiq?**
No. Use Ollama with a small local model, or `ScriptedLlm` for tests. The examples in `crates/ruxiq/examples` run with either.

**Which crates do I need?**
For one agent with tools: `ruxiq` with features `agent` and `tools`, or `ruxiq-agent` + `ruxiq-tools` + `ruxiq-models` directly. Add features as you add needs. The table at the end of [integration-recipes.md](integration-recipes.md) maps needs to features.

**Can I use Ruxiq from Python or TypeScript?**
Not directly; there are no bindings yet. Run `ruxiq serve` (HTTP/SSE/WebSocket), gRPC or A2A, and call it from any language.

**Is it safe to let the model run code or shell commands?**
Only through the built-in confined tools: code runs in the bubblewrap sandbox with no network, and shell and file tools are restricted to an allow-list and a root directory. Keep risky tools behind approvals. Heuristic guards reduce risk but aren't a sandbox.

**How do I run more than one instance?**
Use `ruxiq-store-postgres` for runs, jobs, workflow state, checkpoints, sessions, caches and limits, so every instance shares state. See the production guide and [store-postgres.md](../modules/store-postgres.md).

**Where do secrets go?**
In environment variables injected by your platform or secret manager (AWS Secrets Manager, Azure Key Vault, GCP Secret Manager, Kubernetes secrets). Config files refer to them as `api_key_env: NAME` or `${NAME}`, never by value.

**How stable is the API?**
It's 0.1. Until 1.0, a minor release (0.2.0) may change APIs and a patch release won't. `CHANGELOG.md` lists every change, and `api/*.txt` snapshots record the public API of each crate.

**Where do I report a bug or a security issue?**
Bugs: the issue tracker. Security issues: privately, as described in `SECURITY.md`.
