# `ruxiq-obs` — metrics, cost, logs and traces

Observability for agents, fed by the agent's `Observer` hook (so it costs almost nothing and cannot break a run — a panicking observer is
caught). Three independent observers; register any combination:

| Observer | Gives you | Output |
|---|---|---|
| `Metrics` | Counters and latency histograms per agent and tool; estimated token cost | Prometheus text, or `snapshot()` for code |
| `JsonlLog` | Every event as one JSON line | an append-only audit file |
| `OtlpExporter` (feature `otlp`) | Distributed traces: run → step → model call / tool call | OpenTelemetry collector (OTLP/HTTP JSON) |

- Crate: `ruxiq-obs` · umbrella features: `obs`, `obs-otlp`
- Depends on: `ruxiq-agent`

## Contents

1. [Metrics and cost](#metrics-and-cost)
2. [Prometheus exposition](#prometheus-exposition)
3. [Event log](#event-log)
4. [Distributed tracing (OTLP)](#distributed-tracing-otlp)
5. [Combining observers](#combining-observers)
6. [Writing your own observer](#writing-your-own-observer)
7. [Production notes](#production-notes)

## Metrics and cost

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_obs::{Metrics, Pricing};

// Prices are per MILLION tokens: (prompt, completion). Cost is estimated from the usage the model reports.
let metrics = Arc::new(
    Metrics::new()
        .pricing(Pricing::new(0.25, 1.25))                          // default for every agent
        .agent_pricing("premium", Pricing::new(3.0, 15.0)),         // per-agent override (by agent name)
);

let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("hi").with_usage(1000, 200)])))
    .name("support")
    .observer(metrics.clone())
    .build()?;
agent.run("hello").await?;

let stats = metrics.agent("support").expect("agent has run");
println!("runs {}, steps {}, model calls {}", stats.runs_started, stats.steps, stats.model_calls);
println!("tokens {} (prompt {}, completion {}), cost ${:.5}", stats.total_tokens(), stats.prompt_tokens, stats.completion_tokens, stats.total_cost());
println!("run latency p95 ≤ {:?} ms", stats.run_latency.quantile_ms(0.95));
for (tool, t) in &stats.tools {
    println!("{tool}: {} calls, {} ok, {} errors, {} denied, p95 ≤ {:?} ms", t.calls, t.ok, t.errors, t.denied, t.latency.quantile_ms(0.95));
}
```

`AgentStats`: `runs_started`, `runs_finished` (map status → count), `steps`, `model_calls`, `prompt_tokens`, `completion_tokens`, `token_cost`, `approvals_{requested,approved,denied}`,
`run_latency` (`Histogram`), `recoveries` (map class → count), `tools` (map name → `ToolStats { calls, ok, errors, denied, skipped, cost, latency }`).
`total_cost()` is token cost **plus declared tool costs** (`ToolSpec::cost`). `metrics.snapshot()` returns every agent.

`Histogram` has fixed buckets: `observe`, `count`, `sum_ms`, `max_ms`, `mean_ms`, `quantile_ms(q)` (the upper bound of the bucket holding the quantile — a conservative estimate), `cumulative()`.

Cost is an **estimate** from reported usage and your configured prices; reconcile against provider invoices. Models that report no usage (some local ones) show zero tokens.

## Prometheus exposition

`metrics.render_prometheus()` returns the text exposition format. Serve it from your own route, or use `ruxiq-serve`, which exposes it at `/metrics` when you give it a `Metrics`.

```rust
use std::sync::Arc;
use axum::{Router, routing::get};
use ruxiq_obs::Metrics;

let metrics = Arc::new(Metrics::new());
let app: Router = Router::new().route("/metrics", get({
    let m = metrics.clone();
    move || async move { m.render_prometheus() }
}));
let _ = app;
```

Series (all labelled by `agent`; others add `status`, `kind`, `tool` or `class` as noted): `ruxiq_runs_started_total`, `ruxiq_runs_finished_total{status}`, `ruxiq_steps_total`, `ruxiq_model_calls_total`,
`ruxiq_tokens_total{kind}`, `ruxiq_cost_total`, `ruxiq_tool_calls_total`, `ruxiq_tool_errors_total`, `ruxiq_tool_denied_total`, `ruxiq_recoveries_total{class}`,
`ruxiq_approvals_requested_total`, plus latency histograms. Label cardinality is bounded by your agent and tool names — never by user input.

Useful alerts: error ratio `ruxiq_runs_finished_total{status="failed"}` over total; p95 run latency; `ruxiq_cost_total` rate (budget burn);
`ruxiq_tool_denied_total` spikes (policy or attack); `ruxiq_recoveries_total` growth (a tool dependency is degrading).

## Event log

`JsonlLog::open(path)` appends every `AgentEvent` as one JSON line `{"at_ms", "agent", "run_id", "event"}` — an audit trail you can `grep`, ship to your log pipeline, or replay offline.

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_obs::JsonlLog;

let log = Arc::new(JsonlLog::open("./agent-events.jsonl")?.include_text_deltas());   // deltas are off by default (they are voluminous)
let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).observer(log.clone()).build()?;
// ... on shutdown:
log.flush();
```

Events include tool **arguments and outputs** and model text. Treat the file like any store of user data: restrict access, rotate, and apply retention. For PII-sensitive deployments, redact (`ruxiq-sec`) before data reaches the observer or log only metadata.

## Distributed tracing (OTLP)

With the `otlp` feature, `OtlpExporter` sends each run as a trace to any OpenTelemetry collector (Jaeger, Tempo, Honeycomb, Datadog, …) via OTLP/HTTP JSON:

```text
agent.run
 ├─ agent.step
 │   ├─ model.call
 │   └─ tool.search_docs
 └─ agent.step
     └─ model.call
```

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_obs::OtlpExporter;

// Create it inside a Tokio runtime: it exports in the background.
let otlp = Arc::new(OtlpExporter::new("http://otel-collector:4318", "my-agent-service"));
let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).observer(otlp.clone()).build()?;
// On shutdown, wait until finished spans are delivered:
otlp.flush().await;
```

**Joining an existing trace**: pass the incoming W3C `traceparent` in the run metadata and the agent's trace becomes a child of the caller's span. `ruxiq-serve`
does this automatically from the request header; the incoming value is echoed in `RunStarted.traceparent` (`null` when the caller sent none).

```rust
use ruxiq_agent::RunOptions;
use ruxiq_obs::TraceContext;

let incoming = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
let ctx = TraceContext::parse(incoming).expect("valid traceparent");
println!("trace {} parent {} sampled {}", ctx.trace_id, ctx.parent_span_id, ctx.sampled);
let opts = RunOptions::new().metadata("traceparent", incoming);          // the run joins that trace
// Continue the trace into a downstream service you call from a tool:
let header = TraceContext::header(&ctx.trace_id, "00f067aa0ba902b7");
println!("{header}");
let _ = opts;
```

Sub-agents (`ruxiq-multi`) inherit the metadata, so their runs nest under the parent's span.

## Combining observers

`AgentBuilder::observer` is repeatable:

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_obs::{JsonlLog, Metrics, OtlpExporter, Pricing};

let metrics = Arc::new(Metrics::new().pricing(Pricing::new(0.25, 1.25)));
let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![])))
    .observer(metrics.clone())
    .observer(Arc::new(JsonlLog::open("./events.jsonl")?))
    .observer(Arc::new(OtlpExporter::new("http://localhost:4318", "svc")))
    .build()?;
```

Share **one** `Metrics` across all agents of a process so a single endpoint reports everything.

## Writing your own observer

```rust,items
use ruxiq_agent::{AgentEvent, Observer};

/// Posts a message when any run ends in a non-completed state.
pub struct AlertOnFailure;

impl Observer for AlertOnFailure {
    fn on_event(&self, agent: &str, event: &AgentEvent) {
        self.on_run_event(agent, "?", event);        // `on_event` is required; this default-delegating form is the usual pattern
    }

    fn on_run_event(&self, agent: &str, run_id: &str, event: &AgentEvent) {
        if let AgentEvent::RunFinished { status, .. } = event {
            if !matches!(status, ruxiq_agent::RunStatus::Completed) {
                eprintln!("ALERT {agent}/{run_id} ended {status:?}");   // hand to a channel; never block here
            }
        }
    }
}
```

Observers are called inline in the run loop: keep them fast, send to a channel or a background task for anything that does I/O, and never panic on purpose.
`on_event` (agent name only) is required; override `on_run_event` as well when you need the run id (it defaults to calling `on_event`, and the runtime calls `on_run_event`).

## Production notes

- **Always register `Metrics`** — it is free and the first thing you will want during an incident. Set `Pricing` so cost dashboards exist from day one.
- **Alert on budget burn and denial spikes**, not just errors; agent failures are often slow-motion (rising steps per run, more recoveries).
- **Sample traces** at the collector, not in the app: traces are small but numerous in agent loops.
- **Keep PII out of telemetry.** Traces and logs include tool arguments; decide what leaves the process (redaction guards run before observers see tool output).
- **Flush on shutdown** (`otlp.flush().await`, `log.flush()`) or the last spans/lines may be lost.
- **Correlate**: put your request id in `RunOptions::metadata("request_id", …)`; tools see it, and you can find the run from a support ticket.
