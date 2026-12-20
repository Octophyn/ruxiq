# `ruxiq-tools` — tools, the registry, and built-in tools

A *tool* is something an agent can do: look up a record, call an API, run a query, write a file. This crate defines what a
tool is, the **registry** that executes tools under a uniform set of safety policies, and a library of ready-made tools
that are confined by construction.

- Crate: `ruxiq-tools` · umbrella features: `tools`, `tools-fs`, `tools-shell`, `tools-http`, `tools-openapi`, `tools-code`, `tools-sql`, `tools-builtin`
- Cargo features of the crate: `fs`, `shell`, `http`, `openapi` (includes `http`), `code`, `sql`, `builtin` (= all of those)
- Depends on: `ruxiq-models` (only for `ToolDefinition`)

## Contents

1. [Concepts](#concepts)
2. [Defining a tool](#defining-a-tool)
3. [Per-tool policies](#per-tool-policies)
4. [The registry and the execution pipeline](#the-registry-and-the-execution-pipeline)
5. [Errors](#errors)
6. [Who is calling: `Principal` and permissions](#who-is-calling-principal-and-permissions)
7. [Choosing which tools a model sees](#choosing-which-tools-a-model-sees)
8. [Health, statistics and lifecycle](#health-statistics-and-lifecycle)
9. [Built-in tools](#built-in-tools)
10. [The sandbox](#the-sandbox)
11. [Writing tools well](#writing-tools-well)
12. [Production notes](#production-notes)

## Concepts

| Type | What it is |
|---|---|
| `Tool` | The trait: `spec()` describes it, `call(&ToolContext, Value)` runs it, `health()` probes it. |
| `ToolSpec` | Name, description, JSON Schema for arguments, and every policy: permissions, risk, timeout, retry, rate limit, concurrency, cost, output size. |
| `FnTool<I, O>` | Builds a `Tool` from an async function with typed arguments `I` and typed result `O`; the schema is derived from `I`. |
| `ToolRegistry` | Holds tools and is the **only** place that executes them, applying all policies in a fixed order. Cheap to clone (shared state). |
| `ToolContext` | Per-call information: call id, `CancelToken`, `Principal` (who), free-form `metadata`, and `spend` — a tool that calls models or other agents records their tokens and cost there (`ctx.spend.record(usage, cost)`) so the calling agent's budgets cover them. |
| `ToolOutput` | A `serde_json::Value`; text or structured. `to_model_text()` is what a model sees. |
| `ToolError` | Why a call produced no result; most variants are explained to the model so it can adapt. |
| `Risk` | `Safe` < `Sensitive` < `Dangerous`: drives human-approval policy in agents. |

The central design decision: **tools describe their policies; the registry enforces them.** A tool author states "this is
read-only, idempotent, times out after 10 s, needs `reports:read`", and does not re-implement validation, retries or
cancellation. That keeps tools small and the safety behaviour uniform.

## Defining a tool

### With `#[tool]` (shortest)

Write a documented function. The macro adds `<name>_tool()`, which returns an `FnTool`: the doc comment becomes the description, the parameters become the schema, and `# Arguments` lines become their descriptions. The full reference is in [macros.md](macros.md).

```rust,items
use ruxiq_tools::{tool, ToolError};

/// Finds a customer record by email.
///
/// # Arguments
/// * `email` - The customer's email address.
#[tool(read_only, idempotent, tag = "crm")]
async fn lookup_customer(email: String) -> Result<serde_json::Value, ToolError> {
    Ok(serde_json::json!({ "email": email, "plan": "pro" }))
}

fn crm_tools() -> Vec<std::sync::Arc<dyn ruxiq_tools::Tool>> {
    vec![std::sync::Arc::new(lookup_customer_tool())]
}
```

### With `FnTool` (typical)

Arguments are a `Deserialize + JsonSchema` struct; doc comments on fields become the descriptions the model reads.

```rust
use std::sync::Arc;
use ruxiq_tools::{FnTool, Risk, Tool, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Deserialize, JsonSchema)]
struct LookupArgs {
    /// The customer's email address.
    email: String,
}

let lookup: Arc<dyn Tool> = Arc::new(
    FnTool::new("lookup_customer", "Finds a customer record by email.", |args: LookupArgs| async move {
        // Return any Serialize value: it becomes JSON for the model.
        Ok::<_, ToolError>(serde_json::json!({ "email": args.email, "plan": "pro" }))
    })
    .tag("crm")
    .read_only()
    .idempotent()
    .risk(Risk::Safe),
);
assert_eq!(lookup.spec().name, "lookup_customer");
```

The error type must be `ToolError`; return `ToolError::failed(..)` for a permanent problem and `ToolError::transient(..)` for
one worth retrying (see [Errors](#errors)). Tools that take no arguments use `NoArgs`.

### With access to the call context

`FnTool::with_context` passes the `ToolContext` first. Use it to read who is calling, observe cancellation, or read run metadata.

```rust
use ruxiq_tools::{FnTool, ToolContext, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Deserialize, JsonSchema)]
struct ExportArgs {
    report: String,
}

let export = FnTool::with_context("export_report", "Exports a report for the current tenant.", |ctx: ToolContext, args: ExportArgs| async move {
    let tenant = ctx.principal.tenant.clone().ok_or_else(|| ToolError::failed("no tenant on this call"))?;
    // Long work should watch the token and stop early.
    tokio::select! {
        _ = ctx.cancel.cancelled() => Err(ToolError::Cancelled),
        out = async { Ok::<_, ToolError>(format!("{tenant}:{}", args.report)) } => out,
    }
})
.permission("reports:export");
```

`ctx.metadata` holds whatever the caller put in the run options (the agent adds `run_id`); `ctx.call_id` identifies the
call in logs and traces.

### By implementing `Tool`

Do this when the tool holds state (a connection pool), needs a custom health probe, or computes its spec dynamically.

```rust,items
use async_trait::async_trait;
use ruxiq_tools::{Health, Tool, ToolContext, ToolError, ToolOutput, ToolSpec};
use serde_json::{Value, json};

pub struct Ping {
    spec: ToolSpec,
}

impl Ping {
    pub fn new() -> Self {
        let mut spec = ToolSpec::new(
            "ping_service",
            "Checks that the billing service answers.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
        );
        spec.read_only = true;
        spec.idempotent = true;
        spec.timeout_ms = Some(2_000);
        Self { spec }
    }
}

#[async_trait]
impl Tool for Ping {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    // By the time `call` runs, the registry has checked permissions and validated `input` against the schema.
    async fn call(&self, _ctx: &ToolContext, _input: Value) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::text("pong"))
    }

    async fn health(&self) -> Health {
        Health::Healthy // or Degraded(reason) / Unhealthy(reason)
    }
}
```

**Names** must be 1–64 characters of `[A-Za-z0-9_-]` (`ToolSpec::validate_name`): the strictest rule any model provider
imposes. Registration rejects anything else.

## Per-tool policies

Every policy lives on `ToolSpec` and has a builder method on `FnTool`:

| Policy | `FnTool` method | Default | Effect |
|---|---|---|---|
| Permissions | `.permission("x")` | none | Caller's `Principal` must hold all of them, else `ToolError::Denied`. |
| Risk | `.risk(Risk::…)` | `Safe` | Agents ask a human before `Dangerous` calls by default. |
| Read-only | `.read_only()` | false | Documents that nothing outside the process changes. |
| Idempotent | `.idempotent()` | false | **Only idempotent tools are retried automatically.** |
| Timeout | `.timeout(d)` | registry default (30 s) | Hard limit per attempt. |
| Retry | `.retry(RetryPolicy::exponential(n, base))` | none | `n` total attempts with backoff, for retryable errors of idempotent tools. |
| Rate limit | `.rate_limit(per_sec, burst)` | none | Token bucket; over-limit calls return `RateLimited { retry_after }`. |
| Concurrency | `.max_concurrency(n)` | unlimited | A semaphore around the tool. |
| Cost | `.cost(units)` | 0 | Abstract cost per call; surfaced in `ToolRun::cost` and metrics. |
| Output size | `.max_output_bytes(n)` (minimum 64) | 16 KiB | Longer output is cut (on a character boundary) and a `…[truncated N bytes]` marker is appended before it reaches the model. |
| Version | `.version("1.2.0")` | `1.0.0` | Shown in listings; `registry.update` returns the replaced version. |
| Tags | `.tag("crm")` | none | Used by selectors and filters. |

```rust
use std::time::Duration;
use ruxiq_tools::{FnTool, NoArgs, RetryPolicy, Risk, ToolError};

let charge = FnTool::new("charge_card", "Charges the customer's card.", |_: NoArgs| async move { Ok::<_, ToolError>("charged") })
    .permission("billing:charge")
    .risk(Risk::Dangerous)          // agents will ask a person first
    .timeout(Duration::from_secs(15))
    .max_concurrency(4)
    .rate_limit(2.0, 5)             // 2 calls/second, bursts of 5
    .cost(1.0);                     // NOT idempotent: never retried automatically

let fetch = FnTool::new("fetch_rate", "Gets an exchange rate.", |_: NoArgs| async move { Ok::<_, ToolError>(1.08) })
    .read_only()
    .idempotent()
    .retry(RetryPolicy::exponential(3, Duration::from_millis(200)));
```

> **Retries and side effects.** Retrying a non-idempotent tool can double-charge a card. The registry therefore retries
> *only* tools declared `idempotent`. If you mark a tool idempotent, make it true (use an idempotency key at the remote end).

## The registry and the execution pipeline

```rust
use std::sync::Arc;
use ruxiq_tools::{FnTool, NoArgs, Principal, ToolContext, ToolError, ToolRegistry};
use serde_json::json;

let registry = ToolRegistry::new();
registry.register(Arc::new(FnTool::new("hello", "Says hello.", |_: NoArgs| async move { Ok::<_, ToolError>("hello") })))?;

let ctx = ToolContext::new("call-1").with_principal(Principal::anonymous().subject("alice").tenant("acme"));
let run = registry.execute("hello", json!({}), &ctx).await?;

println!("{} (attempts: {}, took {:?}, cost {})", run.text, run.attempts, run.elapsed, run.cost);
```

`execute` applies, **in this order**:

1. **Lookup** — unknown name → `NotFound`.
2. **Enabled** — a disabled tool → `Disabled`.
3. **Permissions** — missing permission → `Denied`.
4. **Validation** — arguments checked against the JSON Schema (all problems up to five, with instance paths) → `InvalidInput`.
5. **Cancellation** — an already-cancelled context stops here → `Cancelled`.
6. **Rate limit** — `RateLimited { retry_after }`.
7. **Circuit breaker** — open → `CircuitOpen { retry_after }`; half-open lets one probe through.
8. **Concurrency permit** — waits for a free slot (the wait is cancellable).
9. **Attempts** — each attempt races the tool against its timeout and the cancel token, and catches panics (a panic is a
   non-retryable `Failed`, not a crashed process). Retryable failures of idempotent tools are retried with backoff.
10. **Output limits** — the output is rendered as text and truncated to `max_output_bytes`; `ToolRun::truncated` says if it was.

`ToolRun` carries `output`, `text` (model-facing), `truncated`, `attempts`, `elapsed` and `cost`.

Registry management is thread-safe through `&self`:

| Method | Purpose |
|---|---|
| `register(tool)` / `register_all(tools)` | Add. Fails on a duplicate or invalid name/schema. |
| `update(tool)` | Replace a registered tool (hot-swap a new version); returns the old version string. |
| `remove(name)` | Forget a tool. |
| `set_enabled(name, bool)` / `is_enabled` | Hide a tool and refuse calls without forgetting it. |
| `list()` / `spec(name)` / `contains` / `len` | Introspection (enabled tools only for `list`). |
| `definitions(&names)` / `all_definitions()` | `ToolDefinition`s to hand to a model. |
| `select(selector, task, limit)` | See [selection](#choosing-which-tools-a-model-sees). |
| `stats(name)` / `circuit_open(name)` / `check_health()` | See [health](#health-statistics-and-lifecycle). |

`RegistryConfig` (for `ToolRegistry::with_config`):

| Field | Default | Meaning |
|---|---|---|
| `default_timeout` | `Some(30 s)` | Applied to tools without their own timeout. `None` = unbounded. |
| `breaker_threshold` | 5 | Consecutive *tool faults* that open the circuit. `0` disables breaking. |
| `breaker_cooldown` | 30 s | How long the circuit stays open before a probe. |
| `health_check_timeout` | 5 s | Per-tool bound for `check_health`. |

Bad arguments and permission failures do **not** count against a tool's health (`ToolError::is_tool_fault`): only real
faults (failures, timeouts) trip the breaker. After the cooldown one call is let through as a trial; its result closes or reopens the
circuit, and a trial that never reports back (its caller was cancelled) is released after another cooldown.

### Limits shared by many processes

By default rate limits and breakers live in the process. `ToolRegistry::with_limits(config, backend)` keeps them in a
`RateLimitBackend` instead, so every registry (in every process) using the same backend shares each tool's budget and circuit
(keys `tool:<name>` and `tool-breaker:<name>`). `LocalLimits` is the in-process backend; `PostgresStore` from `ruxiq-store-postgres`
shares them through the database. The same backend serves `RequestLimiter::backend` (`ruxiq-sec`) and agents'
`model_rate_limit` (`ruxiq-agent`).

```rust
use std::sync::Arc;
use ruxiq_tools::{LocalLimits, RegistryConfig, ToolRegistry};

let limits = Arc::new(LocalLimits::new());
let a = ToolRegistry::with_limits(RegistryConfig::default(), limits.clone());
let b = ToolRegistry::with_limits(RegistryConfig::default(), limits);
// a tool registered in both now has one budget and one circuit
let _ = (a, b);
```

Your own backend (Redis, a gateway) implements three calls: `acquire(key, RateLimit) -> Admission` (`Granted` or `Wait(duration)`),
`breaker_allow(key, BreakerConfig) -> Admission` and `breaker_record(key, Outcome, BreakerConfig)`. Check it with
`ruxiq_testkit::conformance::rate_limit_backend`. When the backend fails, calls go ahead and a warning is logged (limits fail open).

## Errors

| `ToolError` | Meaning | Retried? | Counts as tool fault? |
|---|---|---|---|
| `InvalidInput(msg)` | Arguments violate the schema. | no | no |
| `Failed { message, retryable }` | The tool ran and failed. `ToolError::failed` ⇒ `retryable: false`; `ToolError::transient` ⇒ `true`. | if retryable | yes |
| `Timeout(d)` | An attempt exceeded its limit. | yes | yes |
| `Cancelled` | The call's `CancelToken` fired. | no | no |
| `Denied(msg)` | Missing permission, or a guard/policy refused. | no | no |
| `RateLimited { retry_after }` | Local rate limit. | no | no |
| `CircuitOpen { retry_after }` | Too many recent faults. | no | no |
| `NotFound(name)` / `Disabled(name)` | Unknown/disabled tool. | no | no |
| `InvalidDefinition(msg)` | Bad tool at registration. | — | — |

Agents turn these into model-readable messages (for example "invalid arguments (…); fix and call again", "rate limited,
try in N seconds") so the model can adapt instead of the run failing.

## Who is calling: `Principal` and permissions

```rust
use ruxiq_tools::Principal;

let alice = Principal::anonymous().subject("alice").tenant("acme").grant("reports:read").grant("reports:export");
assert!(alice.missing(&["reports:read".to_string()]).is_none());
assert_eq!(alice.missing(&["billing:charge".to_string()]), Some("billing:charge"));

let root = Principal::superuser();            // holds "*": passes every check
assert!(root.missing(&["anything".to_string()]).is_none());
```

A `Principal` is just `{ subject, tenant, permissions }`. It is produced by authentication (`ruxiq-auth`, `ruxiq-serve`) and
carried to every tool call, where `tenant` lets a tool scope its data access. `Principal::anonymous()` has no permissions, so
it can use only tools that require none.

**Wildcards.** A *granted* permission may contain `*` segments (permissions are `:`-separated): `agents:*:run` covers `agents:support:run` (a middle `*` is exactly one segment),
a trailing `*` covers the rest (`refunds:*` covers `refunds:write` and `refunds:admin:read`), and the lone `*` covers everything. *Required* permissions are always literal, and `*` inside
a segment is not a pattern. The check is `ruxiq_tools::permission_matches(granted, required)`.

```rust
use ruxiq_tools::{Principal, permission_matches};

assert!(permission_matches("agents:*:run", "agents:support:run"));
assert!(!permission_matches("agents:*:run", "agents:support:approve"));
let ops = Principal::anonymous().grant("reports:*");
assert!(ops.missing(&["reports:export".to_string()]).is_none());
```

## Choosing which tools a model sees

Sending hundreds of tool definitions to a model wastes tokens and degrades tool choice. A `ToolSelector` narrows the list
per task:

| Selector | Behaviour |
|---|---|
| `AllTools` | Everything, in name order, up to the limit. |
| `TagSelector(vec!["crm".into()])` | Tools carrying any of the tags. |
| `KeywordSelector::new()` | IDF-weighted match of the task's words against tool names, tags and descriptions. `.fallback_all(false)` offers nothing when nothing matches (default: offer some). |

```rust
use ruxiq_tools::{KeywordSelector, ToolRegistry};

fn offer(registry: &ToolRegistry, task: &str) -> Vec<String> {
    registry.select(&KeywordSelector::new(), task, 8)      // at most 8 tool names
}
```

Implement `ToolSelector` to use embeddings or a classifier. Agents accept a selector through
`AgentBuilder::tool_selector(selector, limit)`.

## Health, statistics and lifecycle

```rust
use ruxiq_tools::ToolRegistry;

async fn report(registry: &ToolRegistry) {
    for (name, health) in registry.check_health().await {           // probes run concurrently, each time-boxed
        println!("{name}: usable = {}", health.is_usable());
    }
    if let Some(s) = registry.stats("lookup_customer") {
        println!("{} calls, {} failed, {} retries, avg {} ms", s.calls, s.failures, s.retries, s.total_ms / s.calls.max(1));
    }
    println!("circuit open: {}", registry.circuit_open("lookup_customer"));
}
```

`Health` is `Healthy`, `Degraded(reason)` or `Unhealthy(reason)`; `is_usable()` is false only for `Unhealthy`. A probe that
panics or does not answer within `health_check_timeout` is reported `Unhealthy`.

Hot-swapping: `registry.update(new_tool)` replaces a tool atomically (calls in flight finish on the old one);
`set_enabled(name, false)` is a kill switch that refuses new calls immediately.

## Built-in tools

All are behind cargo features and **confined by construction**: you decide the box, the model cannot widen it.

### Files (`fs`)

```rust
use ruxiq_tools::builtin::{file_tools, read_only_file_tools};
use ruxiq_tools::ToolRegistry;

let registry = ToolRegistry::new();
// read_file + list_dir confined to ./workspace
registry.register_all(read_only_file_tools("./workspace")?)?;
// or add write_file (marked Sensitive; creates parent directories):
// registry.register_all(file_tools("./workspace")?)?;
```

Absolute paths, `..` components and symlinks that lead outside the root are refused (the deepest existing ancestor of a path
is canonicalised and checked). Reads are limited to 1 MiB.

### Shell (`shell`)

```rust
use ruxiq_tools::builtin::ShellTool;
use std::time::Duration;

let git = ShellTool::new(["git", "ls", "cat"]).cwd("/srv/repo").timeout(Duration::from_secs(20));
```

Programs are run **directly, never through a shell**: `$(…)`, `;`, pipes and globs are inert text. Only allow-listed bare
program names run (no `/`), with stdin closed, a timeout, and capped output. The tool is `Dangerous`, so agents ask first.
Do not allow-list interpreters (`bash`, `python`, `node`) or programs that run others (`env`, `xargs`, `find -exec`): use
`CodeTool` and its sandbox for code execution.

Programs start with a **cleared environment**, so API keys and other secrets in your process's environment never reach
them: only `PATH`, `HOME`, `USER`, `LOGNAME`, the locale (`LANG`, `LC_ALL`, `LC_CTYPE`), `TZ`, `TMPDIR`, `TERM` and, on
Windows, the system variables programs need to start are passed through. Give programs what they need explicitly:

```rust
use ruxiq_tools::builtin::ShellTool;

let git = ShellTool::new(["git"])
    .env("GIT_TERMINAL_PROMPT", "0") // set a variable
    .inherit_env(["SSH_AUTH_SOCK"]); // pass one through from this process, when set
```

Anything passed this way is visible to every program the agent runs, so never pass credentials the agent should not see.

### HTTP GET (`http`)

```rust
use ruxiq_tools::builtin::HttpGetTool;

let web = HttpGetTool::new().allow_hosts(["en.wikipedia.org", "docs.rs"]).max_bytes(128 * 1024);
```

Only `http`/`https`; loopback, private, link-local, carrier-grade-NAT and cloud-metadata addresses are refused after DNS
resolution; **redirects are not followed** (an open redirect is the classic SSRF bypass) — the model is told where the page
redirected and may decide to call again; body and time are capped; retried on transient failures (it is idempotent).
The address is checked again when the connection is made, against the addresses the client actually connects to, so a
hostile DNS server cannot answer "public" to the check and "private" to the connection (DNS rebinding). Because of that
check the client ignores `HTTP(S)_PROXY` settings; call `allow_private_addresses()` if requests must go through a proxy
or reach internal hosts.

### REST, GraphQL, search, browser (`http`)

`RestTool` declares one endpoint; the developer fixes the host, the model supplies only declared parameters, which are
encoded into their place (path values percent-encoded, query pairs form-encoded, body fields as JSON).

```rust
use ruxiq_tools::builtin::{Method, ParamType, RestTool};

let get_user = RestTool::new("get_user", "Fetches a user by id.", Method::GET, "https://api.example.com/users/{id}")
    .path_param("id", "The user id")
    .query_param("fields", "Comma-separated fields to return", ParamType::String, false)
    .bearer_token(&std::env::var("API_TOKEN")?);

let create_user = RestTool::new("create_user", "Creates a user.", Method::POST, "https://api.example.com/users")
    .body_field("name", "Full name", ParamType::String, true)
    .body_field("admin", "Make an administrator", ParamType::Boolean, false);
```

Risk follows the method: `GET`/`HEAD` are `Safe`, read-only, idempotent and retried; `PUT` is idempotent and `Sensitive`;
`POST`/`PATCH` are `Sensitive`; `DELETE` is `Dangerous`. HTTP statuses map to errors the agent's recovery layer understands:
401/403 → an auth-looking failure, 429 → `RateLimited` (honouring `Retry-After`), 5xx → transient, other 4xx → permanent.

`GraphQlTool` sends a **fixed** query with declared variables (the model cannot write queries); `mutation`s are `Sensitive`:

```rust
use ruxiq_tools::builtin::{GraphQlTool, ParamType};

let issue = GraphQlTool::new(
    "get_issue",
    "Fetches an issue by number.",
    "https://api.github.com/graphql",
    "query($n: Int!) { repository(owner: \"acme\", name: \"app\") { issue(number: $n) { title state } } }",
)
.variable("n", "Issue number", ParamType::Integer, true)
.bearer_token("ghp_…");
```

`SearchTool` wraps a `SearchProvider` (the included `SearxngProvider` talks to a self-hosted SearXNG with JSON output).
Search results are untrusted web text: pair it with the injection guard from `ruxiq-sec`.

```rust
use ruxiq_tools::builtin::{SearchTool, SearxngProvider};

let search = SearchTool::new(SearxngProvider::new("http://searxng.internal:8080")).max_results(5);
```

`BrowserTool` renders a page in headless Chromium (for pages built by JavaScript) and returns its visible text
(`html_to_text` is public if you need the same cleaning). It checks only the *starting* URL; the browser follows redirects and
loads sub-resources itself, so it is weaker than `HttpGetTool` — use it with `allow_hosts`.

### OpenAPI (`openapi`)

`OpenApiToolset` turns an OpenAPI 3.0 or 3.1 document (JSON or YAML) into tools, one per operation, named after the
`operationId`. The model fills in the operation's parameters and JSON body; the server, the path template and the
credentials come from the document and your code.

```rust
use std::sync::Arc;
use ruxiq_tools::EnvCredentials;
use ruxiq_tools::builtin::OpenApiToolset;

let spec = r#"
openapi: 3.0.3
info: { title: Pets, version: "1" }
servers: [ { url: "https://pets.example.com/v1" } ]
components:
  securitySchemes:
    api_key: { type: apiKey, in: header, name: X-Api-Key }
security: [ { api_key: [] } ]
paths:
  /pets/{id}:
    get:
      operationId: getPet
      summary: Fetches a pet by id.
      parameters: [ { name: id, in: path, required: true, schema: { type: integer } } ]
    delete:
      operationId: deletePet
      parameters: [ { name: id, in: path, required: true, schema: { type: integer } } ]
"#;
let tools = OpenApiToolset::parse(spec)?
    .exclude(["deletePet"])                                         // or .only([...])
    .credentials(Arc::new(EnvCredentials::new().token("api_key", "PETS_API_KEY")))
    .name_prefix("pets_")                                           // pets_getPet
    .tools()?;
assert_eq!(tools.len(), 1);
```

`OpenApiToolset::from_file(path)` reads a file; `from_url(url).await` downloads one over HTTPS from a public address (at
most 8 MiB). `base_url` overrides the document's server, `timeout` and `max_bytes` (256 KiB by default) cap each call.

| Topic | Behaviour |
|---|---|
| Risk | Follows the method: `GET`/`HEAD`/`OPTIONS` safe and read-only, `DELETE` dangerous, the rest sensitive, so approval policies apply as for other tools. |
| Parameters | Path, query, header and cookie parameters and a JSON request body, with schemas from the document (local `$ref`s resolved, 3.0 `nullable` converted). Path values are percent-encoded into their segment; `.`, `..` and empty values are refused, so a request never leaves the base path. |
| Security | API keys (header, query or cookie), HTTP bearer and basic, OAuth2 and OpenID Connect tokens (sent as bearer). The first alternative in `security` whose credentials are all available is used. `Authorization`, `Cookie` and `Content-Type` parameters in the document are ignored. |
| Network | HTTPS to public addresses only, checked at connection time; `allow_private_addresses()` permits internal services and plain HTTP. Redirects are not followed. |
| Errors | As for `RestTool`: 401/403, 429 with `Retry-After`, 5xx transient, other 4xx permanent. |

In configuration: `[tools] openapi = [{ spec = "pets.yaml", only = ["getPet"], credentials = { api_key = "PETS_API_KEY" } }]`
(see [config](config.md)).

### Credentials

Tools that call other services get secrets from a `CredentialProvider`, asked for each call by security-scheme name. It
sees the call's `ToolContext`, so it can return the calling user's own token: from a vault, an OAuth token store, or an
extension your code attached to the run.

| Provider | Use |
|---|---|
| `EnvCredentials::new().token(scheme, VAR).basic(scheme, USER_VAR, PASSWORD_VAR)` | Environment variables, read at call time so rotated secrets are picked up. |
| `StaticCredentials::new().with(scheme, Credential::token(..))` | Tests, or secrets your code already holds. |
| your own | Implement `CredentialProvider`; register it in configuration with `Catalog::credentials`. |

```rust,items
use async_trait::async_trait;
use ruxiq_tools::{Credential, CredentialProvider, ToolContext, ToolError};

/// Each user's own OAuth token, from a store your app keeps.
pub struct PerUserTokens;

#[async_trait]
impl CredentialProvider for PerUserTokens {
    async fn credential(&self, scheme: &str, ctx: &ToolContext) -> Result<Option<Credential>, ToolError> {
        if scheme != "oauth" {
            return Ok(None);
        }
        let Some(user) = ctx.principal.subject.as_deref() else { return Ok(None) };
        Ok(Some(Credential::token(format!("token-of-{user}"))))   // look it up for real
    }
}
```

`Credential`'s `Debug` output never shows the secret, and credentials never appear in tool schemas, so the model cannot
see or choose them.

### SQL (`sql`)

```rust
use ruxiq_tools::builtin::{sql_tools, SqlTool};
use ruxiq_tools::ToolRegistry;
use std::time::Duration;

let db = SqlTool::open("/data/app.db", false)?        // false = read-only
    .allow_tables(["orders", "customers"])           // everything else is refused by SQLite itself
    .max_rows(100)
    .timeout(Duration::from_secs(3));

let registry = ToolRegistry::new();
registry.register_all(sql_tools(db))?;                // run_sql + describe_database
```

Least privilege is enforced by **SQLite's authorizer**, not by parsing SQL text: a read-only database is opened read-only,
`ATTACH`/`DETACH` and most pragmas are denied, `load_extension` is unavailable, one statement per call, values are bound as
parameters (`{"sql": "SELECT … WHERE id = ?", "params": [7]}`), results are capped and flagged `truncated`, a statement that
runs too long is interrupted, and no string or blob may exceed `.max_value_bytes(n)` (default 1 MiB — one `printf` or `zeroblob`
could otherwise allocate a gigabyte in a single step). A table allow-list also blocks joins and sub-queries into other tables. `run_sql` is `Sensitive`
when read-only and `Dangerous` when writable. Call `SqlTool::execute` / `describe` directly from Rust when you need the
same engine outside an agent. For PostgreSQL/MySQL write a `Tool` over your pool and reuse the same ideas (read-only role,
statement timeout, row cap).

### Code execution (`code`)

```rust
use ruxiq_tools::builtin::sandbox::Limits;
use ruxiq_tools::builtin::CodeTool;
use std::time::Duration;

let mut limits = Limits::default();
limits.timeout = Duration::from_secs(10);
limits.memory_mb = 256;
limits.network = false;
let python = CodeTool::python().limits(limits);
```

`CodeTool::python()`, `shell()` and `node()` run model-written code in a [sandbox](#the-sandbox). They are `Dangerous`. The tool
**refuses to run** when the machine offers no real isolation, unless you opt in with `allow_weak_isolation()`.

`ContainerTool` runs the program in Docker or Podman instead — no network, read-only root, all capabilities dropped,
`no-new-privileges`, unprivileged user, memory/CPU/process limits:

```rust
use ruxiq_tools::builtin::ContainerTool;

let tool = ContainerTool::new("podman", "docker.io/library/python:3-slim", ["python3", "-I", "-"])
    .memory("256m")
    .cpus("1")
    .name("run_in_container");
println!("{}", tool.run_args().join(" ")); // inspect the exact policy
```

## The sandbox

`ruxiq_tools::builtin::sandbox` is public so other crates (plugins use it) can confine programs. `detect()` picks the
strongest available isolation:

| `Isolation` | Mechanism | Guarantees |
|---|---|---|
| `Bubblewrap` | `bwrap`: new mount, PID, IPC, UTS and network namespaces | Private filesystem view (system dirs read-only + a scratch dir), no network unless allowed, dies with the parent. |
| `Unshare` | `unshare -rn` | No network. Filesystem still visible. |
| `Limits` | `ulimit` only | Resource limits and a clean environment; **no** isolation. |

All modes also apply `ulimit` caps (memory, CPU seconds, file size, open files), a scratch working directory, a cleared
environment, a wall-clock timeout (the process tree dies with the sandbox) and bounded output. `Bubblewrap` (and `Unshare`
without network) also caps the sandbox's own processes, so a fork bomb stops at `max_processes` (64) instead of filling the
machine; if that cap cannot be set, the program is not started (exit status 126). `Limits` has `timeout`, `memory_mb`, `cpu_secs`, `max_file_mb`, `max_open_files`, `max_processes`, `network`,
`max_output`, `read_only_paths` and `env`.

```rust
use ruxiq_tools::builtin::sandbox::{self, Isolation, Limits};

let isolation = sandbox::detect().await;
println!("isolation on this machine: {isolation:?}");
if isolation != Isolation::Limits {
    let out = sandbox::run(isolation, &Limits::default(), "python3", &["-c".into(), "print(6*7)".into()], b"").await?;
    assert!(out.stdout.contains("42"));
}
```

Linux only. On macOS/Windows `detect()` returns `Limits`, and code tools refuse to run without `allow_weak_isolation()`.
Containers are the portable alternative.

## Writing tools well

- **Describe for the model, not for yourself.** The description is the model's only documentation; state what the tool does,
  when to use it, and what the arguments mean (doc comments on the argument struct).
- **Small, sharp tools beat one big one.** `get_order`, `list_orders`, `cancel_order` are chosen more reliably than `orders(action, …)`.
- **Return what the model needs, not everything.** Trim records, paginate, and prefer structured JSON over prose; the
  registry truncates, but a tool that returns 100 KiB wastes tokens before it is cut.
- **Make errors actionable.** `ToolError::failed("no customer with that email")` lets the model try another email;
  `ToolError::failed("error")` teaches it nothing.
- **Mark risk honestly.** If a call spends money, deletes data or sends messages to people, it is `Dangerous` — that is what
  makes approval policies work without per-tool configuration.
- **Idempotency is a promise.** Only declare it when repeating the call is safe.
- **Respect cancellation.** Long operations should `select!` on `ctx.cancel.cancelled()`.
- **Do not trust arguments beyond the schema.** The schema guarantees shape, not meaning: a `path` string is still a path
  you must confine; an `id` still needs an authorisation check against `ctx.principal`.

### Testing a tool

Tools are plain async code; test them through a registry so policies are exercised too:

```rust
use std::sync::Arc;
use ruxiq_tools::{FnTool, ToolContext, ToolError, ToolRegistry};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize, JsonSchema)]
struct Add { a: i64, b: i64 }

let registry = ToolRegistry::new();
registry.register(Arc::new(FnTool::new("add", "Adds.", |x: Add| async move { Ok::<_, ToolError>(x.a + x.b) })))?;
let ctx = ToolContext::default();

assert_eq!(registry.execute("add", json!({"a": 2, "b": 3}), &ctx).await?.text, "5");
// validation is part of the contract:
assert!(matches!(registry.execute("add", json!({"a": "two"}), &ctx).await, Err(ToolError::InvalidInput(_))));
```

For a tool you publish or share, also run `ruxiq_testkit::conformance::tool(tool, ToolOptions::new().example(…))` (feature `tools`): it
checks the spec, that schema-invalid inputs never reach the tool, that your examples succeed (also concurrently), cancellation if you claim
it, and health (see `testkit.md`). Register it with `Catalog::tool` to use it from configuration.

## Production notes

- Register tools once at startup into a registry shared by all agents (it is `Clone` and cheap); give each agent only the
  tools it needs through `AgentBuilder` and approval/guard policies — a registry is a *catalogue*, not an authorisation.
- Set `RegistryConfig::default_timeout` explicitly. An unbounded tool blocks a run, a worker, and ultimately a request.
- Put the strongest controls where the damage is: read-only database roles, API tokens scoped to the tool's purpose, file
  roots on a dedicated volume. The registry's checks are the second line, not the first.
- Watch `stats()` and `circuit_open()` (or the metrics in `ruxiq-obs`): an open circuit is a dependency outage announcing itself.
- Treat tool **output** as untrusted input to the model. Anything from the web, a database or a file can carry instructions
  aimed at your agent. Use the injection and PII guards from `ruxiq-sec` on tool output.
