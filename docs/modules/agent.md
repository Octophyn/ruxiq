# `ruxiq-agent` — the agent runtime

The agent is the loop that makes a model useful: it asks the model what to do, runs the tools the model requests, feeds the
results back, and repeats until the model answers — while enforcing limits, asking for approval, recovering from failures,
and keeping its whole progress in a plain data structure that can be saved, inspected, rolled back and resumed.

- Crate: `ruxiq-agent` · umbrella feature: `agent` (`agent-memory` adds memory recall)
- Cargo feature: `memory` (provides `MemoryContext`, recalling `ruxiq-memory` memories into each turn)
- Depends on: `ruxiq-models`, `ruxiq-tools`

## Contents

1. [The loop](#the-loop)
2. [Building an agent](#building-an-agent)
3. [Running it](#running-it)
4. [Run state and status](#run-state-and-status)
5. [Limits and failure detection](#limits-and-failure-detection)
6. [Human approval](#human-approval)
7. [Guardrails](#guardrails)
8. [Hooks, placeholders, extensions, long-running tools](#hooks)
9. [Failure recovery](#failure-recovery)
10. [Context management and memory](#context-management-and-memory)
11. [Events and observers](#events-and-observers)
12. [Persistence, replay, fork and rollback](#persistence-replay-fork-and-rollback)
13. [Execution modes](#execution-modes)
14. [Patterns: typed output, planning, reflection](#patterns-typed-output-planning-reflection)
15. [Testing agents](#testing-agents)
16. [Production notes](#production-notes)

## The loop

One *step* is one model call plus the tool calls it asks for. A *turn* is everything triggered by one user message.

```text
user message ──► build prompt (system + summary + recalled memories + fitted history + chosen tools)
                      │
                      ▼
                 model call ──(stream or not)──► reply: text and/or tool calls
                      │
        no tool calls?│  tool calls?
              ▼       ▼
        final answer   for each call: plan ► guard ► [approval] ► execute (registry) ► recover ► guard output
        (guarded)             │
                              └──► append results ──► next step   (until answer, a limit, a failure or a pause)
```

Properties worth knowing up front:

- **Tool-call ids are kept when usable**: a provider's id stays (providers that check replayed turns need it unchanged);
  an empty, malformed or repeated id is replaced with `call_N`, so providers that reuse or omit ids cannot corrupt history.
- **Reasoning travels with the turn**: the model's reasoning, thought signatures and provider data are kept on the
  assistant messages, so providers that require them back (Anthropic, Gemini) get them on the next step.
- **History is always valid**: a tool call is never left without a result (calls refused for any reason get an explanatory
  result), because providers reject dangling calls.
- **Everything is in `RunState`**, so a run can stop at any step boundary — for approval, a pause, a deploy — and continue later.

## Building an agent

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_models::llm::{LLM, Ollama, OllamaConfig};
use ruxiq_tools::{FnTool, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Deserialize, JsonSchema)]
struct TimeArgs {
    /// An IANA time zone, e.g. "Europe/Oslo".
    zone: String,
}

let llm: Arc<dyn LLM> = Arc::new(Ollama::new(OllamaConfig::new("qwen3:4b"))?);

let agent = Agent::builder(llm)
    .name("assistant")
    .system_prompt("You are a helpful assistant. Use tools when they help.")
    .tool(Arc::new(
        FnTool::new("current_time", "The current time in a time zone.", |a: TimeArgs| async move {
            Ok::<_, ToolError>(format!("12:00 in {}", a.zone))
        })
        .read_only(),
    ))
    .max_steps(8)
    .build()?;

assert_eq!(agent.name(), "assistant");
```

`AgentBuilder` methods (all optional except the model):

| Method | Purpose |
|---|---|
| `name`, `system_prompt` | Identity and instructions. |
| `tool(Arc<dyn Tool>)`, `registry(ToolRegistry)` | Tools. `registry` shares a registry across agents; `tool` adds to it. |
| `config(AgentConfig)` | Set every limit at once (see [Limits](#limits-and-failure-detection)). |
| `max_steps`, `max_total_tokens`, `max_cost`, `temperature`, `stream` | Common settings. |
| `thinking(Thinking)` | Reasoning effort for models that support it (`AgentConfig::thinking`). |
| `attachment_policy(AttachmentPolicy)` | What attachments runs accept (default: common images, PDFs and audio up to their size limits, no URLs). |
| `context_tokens`, `summarize_over`, `token_counter` | [Context management](#context-management-and-memory). |
| `tool_selector(selector, limit)` | Offer only the most relevant tools per task. |
| `approval_policy`, `approver` | [Human approval](#human-approval). |
| `guard(Arc<dyn Guard>)` | [Guardrails](#guardrails) (repeatable). |
| `recovery(RecoveryPolicy)` | [Failure recovery](#failure-recovery). |
| `context_provider(provider)` | Add text (e.g. memories) to each turn's system prompt. |
| `observer(Arc<dyn Observer>)` | [Events](#events-and-observers) (repeatable). |
| `run_store(store)` | [Persistence](#persistence-replay-fork-and-rollback). |
| `principal(Principal)` | The identity tools run as by default. |

`config(AgentConfig)` **replaces the whole configuration** (including `name`, `system_prompt` and any `max_steps(..)` set before it), so call it first or put those fields inside the config. `max_steps(n)` clamps to at least 1; a config with `max_steps: 0` makes `build()` fail with `AgentError::Config`. `build()` fails with `AgentError::Config` for invalid settings and with `AgentError::Tool` if a
tool's name or schema is invalid.

## Running it

```rust
use std::sync::Arc;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::{Agent, RunOptions, RunStatus};

let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Hello!")]))).build()?;

// 1. The simple call.
let report = agent.run("Say hello").await?;
assert_eq!(report.status, RunStatus::Completed);
assert_eq!(report.text(), Some("Hello!"));
println!("{} steps, {} tokens, run {}", report.steps, report.usage.total_tokens, report.run_id);
```

All entry points:

| Method | Use |
|---|---|
| `run(input)` / `run_with(input, RunOptions)` | Run from scratch. |
| `reply(state, input, opts)` | Continue a conversation with a new user message. |
| `resume(state, decisions, opts)` | Answer approval requests of a run in `WaitingApproval`. |
| `continue_run(state, opts)` | Continue a `Paused` run, retry a `Failed` one from where it stopped, or grant a fresh step allowance after `LimitReached(Steps)`. |
| `stream` / `stream_reply` / `stream_resume` | Same, in a background task, returning a `RunStream` of events. |
| `start(input)` + `step(&mut state, &opts)` | One step at a time (debuggers, step-through UIs). |
| `spawn`, `run_batch`, `schedule`, `on_events` | [Execution modes](#execution-modes). |
| `run_typed`, `run_plan`, `run_reflective` | [Patterns](#patterns-typed-output-planning-reflection). |
| `replay_from`, `load_run`, `runs_awaiting_approval` | [Persistence](#persistence-replay-fork-and-rollback). |

### `RunOptions`

```rust
use ruxiq_agent::{RunControl, RunOptions};
use ruxiq_tools::Principal;

let control = RunControl::new();           // keep a clone to cancel or pause from elsewhere
let opts = RunOptions::new()
    .control(control.clone())
    .principal(Principal::anonymous().subject("alice").tenant("acme").grant("orders:read"))
    .metadata("request_id", "req-123")     // reaches every tool in ToolContext::metadata
    .metadata("traceparent", "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"); // joins a distributed trace

// images, audio or documents sent with the input: checked against the agent's attachment policy first,
// and a run whose attachment breaks it is refused before the model sees anything
// let opts = opts.attach(ruxiq_models::prompt::Attachment::image(bytes, "image/png"));

// from another task:  control.cancel();   // abandons the model call and running tools
//                     control.pause();    // stops after the current step; continue_run resumes
```

`RunControl::cancel()` takes effect immediately (the model call and running tools are abandoned and their futures dropped);
`pause()` takes effect at the next step boundary. Both are shared by clones.

### Streaming

```rust
use std::sync::Arc;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::{Agent, AgentEvent, RunOptions};
use futures_util::StreamExt;

let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("streamed words arrive one by one")]))).stream(true).build()?);

let mut run = agent.stream("go", RunOptions::new());
while let Some(event) = run.next().await {
    match event {
        AgentEvent::TextDelta { delta, .. } => print!("{delta}"),
        AgentEvent::ToolCallStarted { tool, .. } => eprintln!("\n[calling {tool}]"),
        _ => {}
    }
}
let report = run.finish().await?;       // always call finish: it returns the final RunReport
```

`stream(true)` on the builder makes the model stream its reply so `TextDelta` events appear; without it you still get all other
events. Dropping a `RunStream` does **not** stop the run; use `RunControl::cancel` for that.

## Run state and status

`RunReport` (what every call returns) carries the answer and, crucially, the `state` to continue from:

| Field | Meaning |
|---|---|
| `run_id` | Stable id (`run_<hex>_<n>`). |
| `status` | See below. |
| `output` | The final answer when `Completed`. |
| `pending_approvals` | `Vec<ApprovalRequest>` when `WaitingApproval`. |
| `usage`, `steps` | Tokens and model round trips. |
| `state` | The full `RunState`. |

`RunStatus`:

| Status | Meaning | What to do |
|---|---|---|
| `Running` | In progress (only seen in states, not final reports). | — |
| `Completed` | The model gave a final answer. | `reply` to continue the conversation. |
| `WaitingApproval` | Tool calls need a person. | `resume(state, decisions, …)`. |
| `Paused` | Stopped on request (or after a rollback). | `continue_run`. |
| `Cancelled` | `RunControl::cancel` was called. | Terminal. |
| `Failed { reason }` | Gave up: model error, repeated tool failures, blocked by a guard, empty replies, escalation abort. | Inspect; `continue_run` retries. |
| `LimitReached { limit }` | `Steps`, `ToolCalls`, `Tokens` or `Cost` limit. | Raise the limit and `continue_run`. |

Problems *during* a run are statuses, not `Err`s: a flaky model ends a run as `Failed` with a resumable state. `Err(AgentError)`
means the call itself was invalid — `Config`, `State` (resuming a finished run, answering approvals that were never asked),
`Store`, or a propagated `Tool`/`Model` error from the pattern helpers.

Every run records its **owner** (`RunState::owner`, a `RunOwner { tenant, subject }` taken from the starting principal; none for anonymous runs). `state.accessible_by(&principal)` is true for the owner and for same-tenant
operators holding `runs:manage` (the `*` superuser may manage any tenant); servers use it so one caller cannot read, approve or cancel another's runs.

`RunState` is `Serialize + Deserialize`: messages, per-step records (`StepRecord` with the calls, their outcomes, durations,
attempts and token usage), counters, the in-flight step, the active tool names, any summary and recalled context.

## Limits and failure detection

`AgentConfig` (defaults shown). Set with `AgentBuilder::config(..)` or the individual builder methods.

| Field | Default | Meaning |
|---|---|---|
| `max_steps` | 12 | Model round trips **per user turn**. On the last allowed step the model is called *without tools*, forcing an answer. |
| `max_tool_calls` | 64 | Tool calls over the whole run; beyond this, calls get "not executed" results and tools are withheld. |
| `max_calls_per_step` | 8 | Calls past this in one reply are skipped (with an explanation). |
| `parallel_tools` / `tool_concurrency` | true / 4 | Run one step's calls concurrently. |
| `max_identical_calls` | 2 | The same tool+arguments may be called this often; further repeats are refused with advice (loop detection). |
| `max_consecutive_tool_errors` | 3 | Consecutive steps where **every** call failed before the run gives up (`Failed`). |
| `max_total_tokens` / `max_cost` | none | `LimitReached(Tokens/Cost)`. Cost is the sum of `ToolSpec::cost`. Both include what tools spent for the run through `ToolContext::spend` (e.g. an `AgentTool`'s sub-agent). |
| `model_timeout` / `model_retries` | 120 s / 2 | Per model attempt, enforced by the agent for every model (built in or your own): a call that runs past the timeout, or fails with a retryable error (network, timeout, rate limit, 5xx), is tried again. For a streamed reply they cover opening the stream; a stream that breaks after text arrived fails the step. |
| `temperature`, `max_output_tokens` | none | Passed to the model. |
| `context_tokens`, `reserve_tokens` | none / 1024 | See [context](#context-management-and-memory). |
| `summarize_over`, `keep_turns` | none / 2 | See [context](#context-management-and-memory). |
| `max_tools` | 64 | Tools offered when no selector narrows them. |
| `stream` | false | Stream the model's reply. |

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_agent::{Agent, AgentConfig};
use ruxiq_testkit::ScriptedLlm;

// change the settings you care about; everything else keeps its default
let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![])))
    .name("research")
    .system_prompt("You research topics thoroughly.")
    .configure(|c| {
        c.max_steps = 20;
        c.max_total_tokens = Some(200_000);
        c.max_cost = Some(50.0);
        c.model_timeout = Some(Duration::from_secs(90));
    })
    .build()?;

// or build a whole configuration (new fields may appear in minor releases, so start from the default)
let mut config = AgentConfig::default();
config.name = "research".into();
config.max_steps = 20;
let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).config(config).build()?;
```

**Pacing model calls.** `.model_rate_limit(key, per_second, burst)` makes the agent wait for a token before each model call; agents
with the same `key` share the budget (a provider quota, say). `.limits(backend)` keeps the budget in a `RateLimitBackend`, by default
in the process; with `PostgresStore` it is shared by every replica. A wait honours cancellation, and a step that cannot get a token
within `model_timeout` (or 60 s) fails instead of hanging.

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_tools::LocalLimits;

let quota = Arc::new(LocalLimits::new());
let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![])))
    .model_rate_limit("openai", 5.0, 10)   // 10 at once, then 5 a second, across agents using the key
    .limits(quota)
    .build()?;
```

Failure detection built into the loop: empty model replies are nudged once and then fail the run; identical repeated calls are
refused; consecutive all-failed steps end the run; a model error ends the run `Failed` with the reason; refused/skipped calls
always get explanatory tool results so the history stays valid.

## Human approval

Approval has two parts: a **policy** (which calls need a person, which are forbidden) and a **way to ask** (inline `Approver`
or stop-and-resume).

```rust
use ruxiq_agent::ApprovalPolicy;
use ruxiq_tools::Risk;

let policy = ApprovalPolicy::new()                      // default: ask for Dangerous tools
    .deny("drop_*", "never allowed from an agent")      // first matching rule wins; `prefix*` patterns
    .allow("run_report")                                // never ask, whatever its risk
    .require("send_email")                              // always ask
    .require_if("transfer_funds", "large transfer", |args| args["amount"].as_f64().unwrap_or(0.0) > 1000.0)
    .risk_threshold(Some(Risk::Sensitive));             // ask for Sensitive and Dangerous tools with no rule
```

Evaluation order: rules in the order added (first match wins) → risk threshold (default `Dangerous`; `None` disables) → allow.
`ApprovalPolicy::allow_all()` never asks. A `Deny` becomes a tool result telling the model not to retry.

### Stop and resume (stateless servers, UIs, chat)

Without an approver the run stops in `WaitingApproval`; the report lists the requests; you answer later with `resume`.

```rust
use std::sync::Arc;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::{Agent, Decision, RunOptions, RunStatus};
use ruxiq_tools::{FnTool, NoArgs, Risk, ToolError};
use serde_json::json;

let wipe = FnTool::new("wipe_cache", "Deletes the cache.", |_: NoArgs| async move { Ok::<_, ToolError>("wiped") }).risk(Risk::Dangerous);
let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::call("wipe_cache", json!({})), Reply::text("Cache cleared.")])))
    .tool(Arc::new(wipe))
    .build()?;

let report = agent.run("clear the cache").await?;
assert_eq!(report.status, RunStatus::WaitingApproval);

let request = &report.pending_approvals[0];            // tool, arguments, reason, risk, call_id
println!("approve {} with {}?", request.tool, request.arguments);

// The state is plain data: store it, show the request in a UI, answer minutes or days later.
let finished = agent
    .resume(report.state, vec![(request.call_id.clone(), Decision::Approve)], RunOptions::new())
    .await?;
assert_eq!(finished.text(), Some("Cache cleared."));
```

`Decision` is `Approve`, `ApproveWith { arguments }` (the person edited the arguments; they are validated like any others) or
`Deny { reason }`. Unanswered requests keep the run waiting. Answering a call that was never asked is `AgentError::State`.

### Inline approver

For interactive tools (a terminal, a Slack bot) implement `Approver`; the run never stops:

```rust,items
use async_trait::async_trait;
use ruxiq_agent::{ApprovalRequest, Approver, Decision};

pub struct AskInSlack;

#[async_trait]
impl Approver for AskInSlack {
    async fn decide(&self, request: &ApprovalRequest) -> Decision {
        // post the request, wait for a button press (with your own timeout!), map to a Decision
        if request.tool == "send_email" { Decision::Approve } else { Decision::Deny { reason: "not on the allow list".into() } }
    }
}
```

`AutoApprove` and `AutoDeny(reason)` exist for tests and trusted automation. **Always put a timeout inside your approver**: the run
waits as long as `decide` does.

## Guardrails

A `Guard` is a checkpoint where untrusted data crosses the model boundary. Every method defaults to *allow*, so a guard
overrides only what it cares about:

| Method | Checks | `Block` effect |
|---|---|---|
| `check_input(text, ctx)` | the user's message, before the model sees it | The run ends `Failed`; the text never enters history (a blocked `reply` leaves the earlier conversation intact). |
| `check_tool_call(tool, args, ctx)` | tool arguments, just before execution (after approval, including edited arguments) | The call becomes a denial the model is told about. |
| `check_tool_output(tool, text, ctx)` | what a tool returned, before the model sees it | The model sees "withheld by a security policy". |
| `check_output(text, ctx)` | the final answer | The run ends `Failed`; no output is returned. |

Each returns a `GuardVerdict`: `Allow`, `Rewrite(new_text)` (continue with this text instead — redaction) or `Block(reason)`.
Guards run in registration order; rewrites chain; the first block wins. `GuardContext` gives `agent`, `run_id` and `principal`.
The `ruxiq-sec` crate provides ready-made guards (PII, prompt injection, tool policy, content policy, rate limits).

```rust,items
use async_trait::async_trait;
use ruxiq_agent::{Guard, GuardContext, GuardVerdict};

/// Keeps one forbidden word out of answers.
pub struct NoSecrets;

#[async_trait]
impl Guard for NoSecrets {
    async fn check_output(&self, text: &str, _ctx: &GuardContext<'_>) -> GuardVerdict {
        if text.contains("PROJECT-FALCON") { GuardVerdict::Block("mentions an internal codename".into()) } else { GuardVerdict::Allow }
    }
}
```

## Hooks

Hooks are your code at six points of a run, able to change what happens there. Where
a guard only allows, rewrites or blocks text, a hook can edit requests and arguments, answer in place of the model or a
tool, replace results, or stop the run.

| Point | Gets | `Replace(x)` means | Runs |
|---|---|---|---|
| `before_agent` | the user's message, to edit | answer `x` without calling the model | once per turn |
| `after_agent` | the final answer | answer `x` instead | once per completed turn |
| `before_model` | the request (system prompt, messages, tools), to edit | use `x` as the model's reply without calling it | every step |
| `after_model` | the model's reply | use `x` instead | every step |
| `before_tool` | the tool's arguments, to edit | do not run the tool; `x` is its result | every call |
| `after_tool` | what became of the call (`CallOutcome`) | `x` is its result | every call that ran or was replaced |

Each returns a `HookAction`: `Continue`, `Replace(x)` or `Abort(reason)`. `Abort` ends the run `Failed` with
`stopped by a hook: <reason>`.

**Order.** Hooks run in the order they were added. At a *before* point the first `Replace` or `Abort` ends the round,
so later hooks are not asked; edits made by earlier hooks are seen by later ones. At an *after* point each hook sees the
result as the earlier ones left it. Guards check what actually crosses into or out of the model, so they run *after*
the hooks: on the edited input, the final arguments, the final tool result and the final answer. A hook cannot get
past a guard.

`HookContext` gives `agent`, `run_id`, `principal`, `step` (model and tool hooks), the run's `metadata` and its
`extensions`.

For hooks made of plain functions use `FnHook`:

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, FnHook, HookAction, ModelResponse};
use ruxiq_testkit::{Reply, ScriptedLlm};

let hook = FnHook::new()
    // answer greetings without asking the model
    .before_model(|req, _| match req.messages.last() {
        Some(m) if m.content.trim().eq_ignore_ascii_case("hi") => HookAction::Replace(ModelResponse::text("Hello!")),
        _ => HookAction::Continue,
    })
    // keep tools away from production
    .before_tool(|_, args, _| {
        if args.to_string().contains("prod") {
            HookAction::Replace("Refused: production databases are off limits.".into())
        } else {
            HookAction::Continue
        }
    })
    // add a footer to every answer
    .after_agent(|answer, _| HookAction::Replace(format!("{answer}\n-- the support bot")));

let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![])))
    .hook(Arc::new(hook))
    .build()?;
let report = agent.run("hi").await?;
assert_eq!(report.text(), Some("Hello!\n-- the support bot"));
```

For hooks with their own state (a cache, a client), implement the `Hook` trait; every method defaults to `Continue`:

```rust,items
use async_trait::async_trait;
use ruxiq_agent::{Hook, HookAction, HookContext, ModelRequest, ModelResponse};

/// Gives every request the caller's locale.
pub struct Locale;

#[async_trait]
impl Hook for Locale {
    async fn before_model(&self, request: &mut ModelRequest, ctx: &HookContext<'_>) -> HookAction<ModelResponse> {
        if let Some(locale) = ctx.metadata.get("locale").and_then(|v| v.as_str()) {
            request.system.push_str(&format!("\nAnswer in the locale {locale}."));
        }
        HookAction::Continue
    }
}
```

Hooks also run in graph nodes (`ModelNode::hook`, `ToolsNode::hook`, see [graph](graph.md)) and come from
configuration through `Catalog::hook` (see [config](config.md)).

### Instruction placeholders

The system prompt may contain placeholders, filled in for each run from `RunOptions::vars`:

| Placeholder | Becomes |
|---|---|
| `{key}` or `{state.key}` | the value `key` (text as is, anything else as JSON); keys may have a prefix such as `user:name` |
| `{artifact.name}` | the text of the artifact `name` |
| `{key?}`, `{artifact.name?}` | the same, or nothing when there is no such value |
| `{{` … `}}`, braces around anything else (JSON, code) | left as written |

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, InstructionVars, RunOptions};
use ruxiq_testkit::{Reply, ScriptedLlm};

let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("ok")])))
    .system_prompt("Help {user:name}. House rules: {artifact.rules.md} Tone: {tone?}.")
    .build()?;
let vars = InstructionVars::new().set("user:name", "Ada").artifact("rules.md", "Be kind.");
agent.run_with("hello", RunOptions::new().vars(vars)).await?;
```

Without `vars` the prompt is used as written. With `vars`, a placeholder without `?` whose value is missing stops the
run before the model is called. Values are inserted once and never read again, so text from users cannot add
placeholders. The [session runner](session.md) fills the vars from session state and artifacts.

### Extensions

`RunOptions::extension(value)` attaches any `Send + Sync + 'static` value to a run. Tools read it with
`ctx.extension::<T>()`, hooks with `ctx.extensions.get::<T>()`. Use it for per-request handles that do not belong in
the prompt: a database transaction, a tenant's client, the session (`SessionHandle`).

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, RunOptions};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, ToolContext, ToolError};
use serde_json::json;

struct Tenant(&'static str);

let who = FnTool::with_context("tenant", "The caller's tenant", |ctx: ToolContext, _: NoArgs| async move {
    Ok::<_, ToolError>(ctx.extension::<Tenant>().map_or("none", |t| t.0).to_string())
});
let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("tenant", json!({})), Reply::text("done")]));
let agent = Agent::builder(llm).tool(Arc::new(who)).build()?;
agent.run_with("which tenant?", RunOptions::new().extension(Tenant("acme"))).await?;
```

Extensions live only for the run; they are not saved with `RunState`. Pass them again when you `resume`, `reply` or
`continue_run`.

### Long-running tools

A tool marked `long_running()` (or with `ToolSpec::long_running` set) starts work that finishes later: a refund, a
human review, a batch job. Its immediate result is an interim one; the model is told the call is still running and the
run can complete. The call is kept in `RunState::pending_tools` until you deliver the final result:

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, RunOptions};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, ToolError};
use serde_json::json;

let refund = FnTool::new("refund", "Starts a refund", |_: NoArgs| async move {
    Ok::<_, ToolError>("ticket 42 opened")
})
.long_running();
let llm = Arc::new(ScriptedLlm::new(vec![
    Reply::call("refund", json!({})),
    Reply::text("Your refund is in progress."),
    Reply::text("Your refund went through."),
]));
let agent = Agent::builder(llm).tool(Arc::new(refund)).build()?;

let report = agent.run("refund me").await?;
let call_id = report.pending_tools()[0].call_id.clone();   // save the state; this may take days

let report = agent.complete_tool(report.state, &call_id, "refunded 30 EUR", RunOptions::new()).await?;
assert_eq!(report.text(), Some("Your refund went through."));
```

The final result passes the agent's tool-output guards. A call id can be completed once.

## Failure recovery

The registry retries idempotent tools on transient errors. `RecoveryPolicy` handles what retrying cannot. Tool errors are first
*classified* (`classify(&ToolError) -> FailureClass`): `Transient`, `Timeout`, `RateLimited`, `Auth`, `InvalidInput`, `Unavailable`,
`Permanent`, `Cancelled`. Messages that look like 401/403/"unauthorized"/"token expired" are `Auth` even when the tool called them
retryable.

| Failure | Recovery action |
|---|---|
| `Auth` | `refresh_auth(refresher)`: call your `AuthRefresher`; if it returns true, retry the call once. |
| `InvalidInput` | `repair_arguments()`: ask the model once to correct the arguments against the schema, retry without spending an agent step. |
| `Unavailable` | `alternate("primary", ["backup"])`: try the alternates in order with the same arguments; the model is told which tool answered. |
| `RateLimited` | Wait out `retry_after` up to `max_rate_limit_wait` (default 2 s) and retry once. |
| Still failing (`Permanent`, `Auth`, `Unavailable` by default; change with `escalate_on`) | `escalate_to(escalator)`: your `Escalator` returns `Continue` (tell the model), `Abort(reason)` (end the run `Failed`) or `Substitute(text)` (a person supplies the result). |

Each action emits an `AgentEvent::Recovery` and is counted by the metrics crate.

```rust
use std::sync::Arc;
use async_trait::async_trait;
use ruxiq_agent::{Agent, Escalation, EscalationInfo, Escalator, FailureClass, RecoveryPolicy};
use ruxiq_testkit::ScriptedLlm;

struct PageOnCall;

#[async_trait]
impl Escalator for PageOnCall {
    async fn escalate(&self, info: EscalationInfo) -> Escalation {
        eprintln!("tool {} failed permanently: {} (tried: {:?})", info.tool, info.error, info.attempted);
        Escalation::Continue
    }
}

let policy = RecoveryPolicy::new()
    .alternate("search_primary", ["search_backup"])
    .repair_arguments()
    .escalate_to(Arc::new(PageOnCall))
    .escalate_on([FailureClass::Permanent]);

let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).recovery(policy).build()?;
```

## Context management and memory

Long conversations outgrow the model's window. The agent has three tools, used together:

1. **Fitting** (`context_tokens(n)`): before each model call, drop the oldest turns until system prompt + tools + history fit
   `n - reserve_tokens`. Tool calls are never separated from their results, the latest user turn is always kept, and the history
   always starts on a user message. If the current turn alone is too large, old tool results in it are shortened; if it still does not fit, the step fails (`Failed`, "the input does not fit the context window" with the token counts) instead of sending a request the model would cut or reject.
2. **Summarising** (`summarize_over(tokens)`, `keep_turns` = 2): when the conversation exceeds the threshold, the model writes a summary of everything before
   the last `keep_turns` turns; it is added to the system prompt and only newer messages are sent. The original messages stay
   in the state, so rollback and fork still work (rolling back before the summarised region discards the summary). Summarising
   failures are logged and the run carries on without. `agent.compact(&mut state, keep_turns)` does it on demand. The summary's
   tokens are counted in the run's usage (and argument repairs by a `RecoveryPolicy` with the tool call that needed them).
3. **Providers** (`context_provider`): text added to the system prompt at the start of each user turn — typically recalled memories.

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;

let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![])))
    .context_tokens(32_000)         // the model's window, minus nothing: reserve_tokens (1024) is subtracted for you
    .summarize_over(20_000)         // summarise before fitting has to drop anything
    .build()?;
```

Token counting uses `ApproxCounter` (~4 characters per token) by default; implement `TokenCounter` with a real tokenizer for
tighter budgets and pass it to `token_counter(Box::new(..))`.

### Writing a context provider

`ContextProvider` supplies text for the system prompt at the start of each user turn (`Ok(None)` adds nothing; an `Err(String)` is logged and the turn goes ahead without it):

```rust,items
use async_trait::async_trait;
use ruxiq_agent::ContextProvider;
use ruxiq_tools::Principal;

pub struct ProductFacts;

#[async_trait]
impl ContextProvider for ProductFacts {
    async fn provide(&self, input: &str, principal: &Principal, _run_id: &str) -> Result<Option<String>, String> {
        // look up what is relevant to `input` for this caller (tenant!) and return it as plain text
        Ok(input.contains("price").then(|| format!("Prices for tenant {:?} are listed in EUR.", principal.tenant)))
    }
}
```

### Recalling memories (feature `memory`)

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, MemoryContext};
use ruxiq_testkit::ScriptedLlm;
use ruxiq_memory::{InMemoryStore, MemoryManager};

let memory = Arc::new(MemoryManager::new(Arc::new(InMemoryStore::new())));
let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![])))
    .context_provider(Arc::new(MemoryContext::new(memory, "assistant").limit(5)))
    .build()?;
```

`MemoryContext` recalls as the run's principal (subject = user, tenant), so one user's memories never reach another's prompt. A
failing provider is logged and the turn goes ahead without it.

### Tool selection

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_tools::KeywordSelector;

// With hundreds of tools, offer only the 8 that best match each task.
let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![])))
    .tool_selector(Arc::new(KeywordSelector::new()), 8)
    .build()?;
```

Tools used earlier in a conversation stay available on later turns, so a follow-up can still use them.

## Events and observers

Every run emits `AgentEvent`s, to the `RunStream` (if streaming) and to registered `Observer`s:

| Event | Fields | When |
|---|---|---|
| `RunStarted` | `run_id`, `traceparent` | A run (or turn) begins. |
| `StepStarted` | `step` | Before a model call. |
| `TextDelta` | `step`, `delta` | Streamed model text (needs `stream(true)`). |
| `ReasoningDelta` | `step`, `delta` | Streamed model reasoning, when the model shares it (needs `stream(true)`). Not part of the answer. |
| `ModelReplied` | `step`, `text`, `tool_calls`, `usage` | A model reply arrived. |
| `ToolCallStarted` | `step`, `call_id`, `tool`, `arguments` | A call begins executing. |
| `ToolCallFinished` | `step`, `call_id`, `tool`, `outcome`, `duration_ms`, `cost` | A call ended. |
| `Recovery` | `step`, `call_id`, `tool`, `class`, `action` | A recovery action ran. |
| `ApprovalRequired` / `ApprovalDecided` | requests / call id + decision | Approval flow. |
| `RunFinished` | `run_id`, `status`, `output` | The run stopped (any status). |

All are `Serialize` (tagged `"event": "snake_case_name"`), which is what the HTTP, gRPC and log outputs use.

```rust,items
use ruxiq_agent::{AgentEvent, Observer};

/// Counts tool calls per agent. `on_event` is called inline from the run: keep it quick and never block.
pub struct ToolCounter(pub std::sync::atomic::AtomicU64);

impl Observer for ToolCounter {
    fn on_event(&self, _agent: &str, event: &AgentEvent) {
        if matches!(event, AgentEvent::ToolCallStarted { .. }) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    // Override `on_run_event(agent, run_id, event)` instead when several runs of one agent overlap
    // and you need to tell them apart (the OpenTelemetry exporter does).
}
```

A panicking observer is caught and cannot take down a run.

## Persistence, replay, fork and rollback

Give the agent a `RunStore` and it saves the state after every step and when it stops:

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, FileRunStore, InMemoryRunStore, RunStore};
use ruxiq_testkit::ScriptedLlm;

let store: Arc<dyn RunStore> = Arc::new(FileRunStore::open("./runs").await?);   // one JSON file per run, atomic writes
let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).run_store(store).build()?;

// after a restart, in a fresh process:
for waiting in agent.runs_awaiting_approval().await? {
    println!("run {} still needs an answer", waiting.run_id);
}
if let Some(state) = agent.load_run("run_abc").await? {
    let _ = agent.continue_run(state, Default::default()).await;
}
let _in_memory = InMemoryRunStore::new();       // for tests
```

`FileRunStore` validates run ids (letters, digits, `-`, `_`) so ids cannot escape the directory. A run that was saved *mid-step*
(the process died) continues from that step and **its tool calls may run again** — use idempotent tools or approvals for anything that
must not repeat. Implement `RunStore` (`save`, `load`, `delete`, `list`; optionally `request_cancel` / `take_cancel_request` to let a cancel reach a run executing in another process) to use a database, and check it with `ruxiq_testkit::conformance::run_store`. `ruxiq-store-postgres` provides a shared one.

Inspecting and rewinding, all on plain data:

```rust
use ruxiq_agent::RunState;

fn inspect(state: &RunState) -> Result<(), Box<dyn std::error::Error>> {
    for entry in state.timeline() {                       // step, text, calls [(tool, ok|error|denied|skipped|pending)], tokens
        println!("step {}: {:?}", entry.step, entry.calls);
    }
    let before_step_2 = state.state_at(2)?;               // same run id, read-only view of the past
    let branch = state.fork_at(2, "run_experiment_1")?;   // independent copy under a new id, left Paused
    let mut rewound = state.clone();
    rewound.rollback_to(2)?;                              // discard step 2 onward; status Paused
    let _ = (before_step_2, branch);
    Ok(())
}
```

`agent.replay_from(&state, step, opts)` forks from `step` and runs forward on a new run id — try the same past with a different
model, prompt or tools and compare. Replay re-runs the live agent; it does not replay recorded model or tool outputs, so tools with side
effects run again.

## Execution modes

Besides `run`: background runs, batches, in-process schedules and event triggers. (For durable queues that survive restarts,
use `ruxiq-worker`.)

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::{Agent, RunControl, RunOptions, Schedule};
use tokio::sync::mpsc;

let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new((0..20).map(|i| Reply::text(format!("done {i}"))).collect()))).build()?);

// Background: returns immediately.
let handle = agent.spawn("summarise the inbox", RunOptions::new());
let report = handle.wait().await?;

// Batch: many inputs, at most 4 at a time, results in input order; one failure does not affect the rest.
let results = agent.run_batch(vec!["a".into(), "b".into(), "c".into()], 4, RunOptions::new()).await;
assert_eq!(results.len(), 3);

// Scheduled: every 10 minutes, never overlapping; stop() cancels the run in progress too.
let job = agent.schedule(
    Schedule::every(Duration::from_secs(600)).max_runs(3),
    |n| format!("daily digest #{n}"),
    |outcome| println!("{:?}", outcome.map(|r| r.status)),
);
// job.stop();  let runs = job.join().await;

// Event-triggered: one run per event, at most 2 at once; the job ends when the sender is dropped.
let (tx, rx) = mpsc::channel::<String>(16);
let triggered = agent.on_events(rx, |event| event.starts_with("alert:").then(|| event), 2, |outcome| { let _ = outcome; });
tx.send("alert: disk full".to_string()).await?;
drop(tx);
triggered.join().await;
```

These are in-process conveniences. They do not survive a restart, do not coordinate between processes, and run on the caller's
runtime; for production job processing prefer the durable queue in `ruxiq-worker`.

## Patterns: typed output, planning, reflection

**Typed final answers** — `run_typed::<T>(input, opts, repairs)` puts the JSON Schema of `T` in the prompt, parses the final
answer (tolerating code fences and surrounding prose), and if it does not parse tells the model the error and asks again, up to
`repairs` times:

```rust
use std::sync::Arc;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::{Agent, RunOptions};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Debug, Deserialize, JsonSchema)]
struct Verdict {
    approve: bool,
    reason: String,
}

let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("```json\n{\"approve\": true, \"reason\": \"looks fine\"}\n```")]))).build()?;
let typed = agent.run_typed::<Verdict>("Review this change.", RunOptions::new(), 2).await?;
assert!(typed.value.approve);
```

**Plan and execute** — `plan(task)` asks for up to eight steps (a JSON array, or a numbered list as a fallback); `run_plan(task, opts)`
plans, then performs the steps in one continuing conversation, stopping at the first that does not complete (`PlanReport`:
`plan`, `completed_steps`, `report`). For dependency-aware planning with budgets, workers and replanning use `ruxiq-plan`.

**Reflection** — `run_reflective(input, opts, max_rounds)` runs the agent, has the model review its own answer ("reply exactly OK if
correct and complete, otherwise list the problems"), and revises until the review passes or the rounds run out. Review calls are
counted in the report's `usage` and against `max_total_tokens`. Judges are noisy: use it where a second look genuinely helps, and
measure with `ruxiq-eval`.

## Testing agents

`ruxiq_testkit` provides `ScriptedLlm` — a model that plays back canned `Reply`s and records every `Prompt` it receives —
so agent behaviour is tested without a network:

```rust
use std::sync::Arc;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::{Agent, CallOutcome};
use ruxiq_tools::{FnTool, NoArgs, ToolError};
use serde_json::json;

let llm = Arc::new(ScriptedLlm::new(vec![
    Reply::call("lookup", json!({})).with_usage(100, 20),   // step 1: the model asks for a tool
    Reply::text("It is 42."),                               // step 2: the final answer
]));
let agent = Agent::builder(llm.clone())
    .tool(Arc::new(FnTool::new("lookup", "Looks things up.", |_: NoArgs| async move { Ok::<_, ToolError>(42) })))
    .build()?;

let report = agent.run("what is it?").await?;
assert_eq!(report.text(), Some("It is 42."));
assert!(matches!(report.state.steps[0].calls[0].outcome, CallOutcome::Ok { .. }));

// Assert on what the model was shown:
let second_prompt = &llm.prompts()[1];
assert!(second_prompt.history.iter().any(|m| m.content == "42"));
assert_eq!(llm.calls(), 2);
```

`Reply::calls(vec![("a", json!({})), ("b", json!({}))])` asks for several tools in one step; `ScriptedLlm::then_fail("down")`
scripts a model error. The script is shared by concurrent users of the model, so for concurrency tests write a stateless
model (see `ruxiq-models`' "Writing your own provider").

## Production notes

- **Set limits explicitly.** `max_steps`, `max_total_tokens`, `max_cost`, `model_timeout` are your blast-radius controls. Defaults
  are for development.
- **Approvals fail closed.** Without an approver a run stops; make sure something reads `runs_awaiting_approval()` and a human
  can answer. An unanswered approval is a stuck run, not a hidden risk.
- **Persist runs** (`run_store`) for anything that can wait on people, survive a deploy, or needs an audit trail. Prune finished runs.
- **Guard both ends**: user input in, tool output in, answer out. Tool output is the usual prompt-injection vector.
- **Observability**: register `ruxiq-obs` metrics + OTLP exporter as observers; they cost almost nothing.
- **Idempotency**: assume any tool call may run twice (mid-step crash, replay). Design side-effecting tools accordingly.
- **Model choice**: small local models struggle with tool schemas and long histories. Use `ruxiq-eval` to measure before you ship, and
  `run_typed`/guards to contain bad output.
- **Sessions**: for conversations across turns with scoped state and artifacts, run agents through `ruxiq-session`'s
  `Runner` (see [session](session.md)).
- **Concurrency**: `Agent` is `Send + Sync`; share one `Arc<Agent>` across requests. All per-run state lives in `RunState`.
