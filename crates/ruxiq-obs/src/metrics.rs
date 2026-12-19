use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::time::Instant;

use ruxiq_agent::{AgentEvent, CallOutcome, Observer, RunStatus};
use serde::Serialize;

use crate::histogram::Histogram;

/// What tokens cost, per million. Cost is estimated from the token usage the model reports.
#[derive(Debug, Clone, Copy, Default)]
pub struct Pricing {
    /// Price of a million prompt (input) tokens.
    pub prompt_per_million: f64,
    /// Price of a million completion (output) tokens.
    pub completion_per_million: f64,
}

impl Pricing {
    /// Prices per million prompt and completion tokens, in your currency.
    pub fn new(prompt_per_million: f64, completion_per_million: f64) -> Self {
        Self {
            prompt_per_million,
            completion_per_million,
        }
    }
}

/// Counters for one tool.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ToolStats {
    /// Calls started.
    pub calls: u64,
    /// Calls that succeeded.
    pub ok: u64,
    /// Calls that failed.
    pub errors: u64,
    /// Calls refused by a policy, a guard or a person.
    pub denied: u64,
    /// Calls not run: over a limit, or a repeat of an identical call.
    pub skipped: u64,
    /// Cost the tool reported.
    pub cost: f64,
    /// How long calls took.
    #[serde(skip)]
    pub latency: Histogram,
}

/// Counters for one agent.
#[derive(Debug, Clone, Default)]
pub struct AgentStats {
    /// Runs started.
    pub runs_started: u64,
    /// Finished runs by status name (`completed`, `failed`, ...).
    pub runs_finished: BTreeMap<String, u64>,
    /// Steps taken over all runs.
    pub steps: u64,
    /// Calls to the model.
    pub model_calls: u64,
    /// Prompt (input) tokens used.
    pub prompt_tokens: u64,
    /// Completion (output) tokens used.
    pub completion_tokens: u64,
    /// What the tokens cost at the configured prices.
    pub token_cost: f64,
    /// Tool calls that waited for a person.
    pub approvals_requested: u64,
    /// Of those, approved.
    pub approvals_approved: u64,
    /// Of those, denied.
    pub approvals_denied: u64,
    /// How long runs took.
    pub run_latency: Histogram,
    /// Tool failures handled by the recovery policy, by failure class.
    pub recoveries: BTreeMap<String, u64>,
    /// Counters per tool, by name.
    pub tools: BTreeMap<String, ToolStats>,
}

impl AgentStats {
    /// Prompt plus completion tokens.
    pub fn total_tokens(&self) -> u64 {
        self.prompt_tokens + self.completion_tokens
    }

    /// Token cost plus declared tool costs.
    pub fn total_cost(&self) -> f64 {
        self.token_cost + self.tools.values().map(|t| t.cost).sum::<f64>()
    }
}

#[derive(Default)]
struct Inner {
    agents: BTreeMap<String, AgentStats>,
    // (agent, run id) -> when it started
    starts: HashMap<(String, String), Instant>,
}

/// Counts runs, steps, tokens, tool calls, approvals and latencies per agent, and estimates cost.
/// Register it with `AgentBuilder::observer`; read it with [`snapshot`](Self::snapshot) or
/// [`render_prometheus`](Self::render_prometheus).
#[derive(Default)]
pub struct Metrics {
    inner: Mutex<Inner>,
    pricing: Mutex<HashMap<String, Pricing>>,
    default_pricing: Mutex<Pricing>,
}

impl Metrics {
    /// Metrics with no prices set, so costs stay 0.
    pub fn new() -> Self {
        Self::default()
    }

    /// Token prices applied to every agent without its own price.
    pub fn pricing(self, p: Pricing) -> Self {
        *self
            .default_pricing
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = p;
        self
    }

    /// Token prices for one agent (by name).
    pub fn agent_pricing(self, agent: impl Into<String>, p: Pricing) -> Self {
        self.pricing
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(agent.into(), p);
        self
    }

    /// Counters of every agent seen so far, by name.
    pub fn snapshot(&self) -> BTreeMap<String, AgentStats> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .agents
            .clone()
    }

    /// Counters of the agent `name`, if it has been seen.
    pub fn agent(&self, name: &str) -> Option<AgentStats> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .agents
            .get(name)
            .cloned()
    }

    fn price_for(&self, agent: &str) -> Pricing {
        self.pricing
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(agent)
            .copied()
            .unwrap_or(
                *self
                    .default_pricing
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            )
    }

    /// Prometheus text exposition format.
    pub fn render_prometheus(&self) -> String {
        use std::fmt::Write;
        let snap = self.snapshot();
        let mut out = String::new();
        let counter = |out: &mut String, name: &str, help: &str, rows: Vec<(String, f64)>| {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} counter");
            for (labels, v) in rows {
                let _ = writeln!(out, "{name}{{{labels}}} {v}");
            }
        };
        let esc = |s: &str| {
            s.replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', "\\n")
        };
        let per_agent = |f: &dyn Fn(&AgentStats) -> f64| -> Vec<(String, f64)> {
            snap.iter()
                .map(|(a, s)| (format!("agent=\"{}\"", esc(a)), f(s)))
                .collect()
        };
        counter(
            &mut out,
            "ruxiq_runs_started_total",
            "Runs started.",
            per_agent(&|s| s.runs_started as f64),
        );
        let finished: Vec<_> = snap
            .iter()
            .flat_map(|(a, s)| {
                s.runs_finished.iter().map(move |(st, n)| {
                    (
                        format!("agent=\"{}\",status=\"{}\"", esc(a), esc(st)),
                        *n as f64,
                    )
                })
            })
            .collect();
        counter(
            &mut out,
            "ruxiq_runs_finished_total",
            "Runs finished, by status.",
            finished,
        );
        counter(
            &mut out,
            "ruxiq_steps_total",
            "Agent steps.",
            per_agent(&|s| s.steps as f64),
        );
        counter(
            &mut out,
            "ruxiq_model_calls_total",
            "Model replies.",
            per_agent(&|s| s.model_calls as f64),
        );
        let tokens: Vec<_> = snap
            .iter()
            .flat_map(|(a, s)| {
                [
                    ("prompt", s.prompt_tokens),
                    ("completion", s.completion_tokens),
                ]
                .map(|(k, n)| (format!("agent=\"{}\",kind=\"{k}\"", esc(a)), n as f64))
            })
            .collect();
        counter(&mut out, "ruxiq_tokens_total", "Tokens used.", tokens);
        counter(
            &mut out,
            "ruxiq_cost_total",
            "Estimated cost (token cost plus declared tool cost).",
            per_agent(&|s| s.total_cost()),
        );
        let tool_rows = |f: &dyn Fn(&ToolStats) -> f64| -> Vec<(String, f64)> {
            snap.iter()
                .flat_map(|(a, s)| {
                    s.tools.iter().map(move |(t, ts)| {
                        (format!("agent=\"{}\",tool=\"{}\"", esc(a), esc(t)), f(ts))
                    })
                })
                .collect()
        };
        counter(
            &mut out,
            "ruxiq_tool_calls_total",
            "Tool calls started.",
            tool_rows(&|t| t.calls as f64),
        );
        counter(
            &mut out,
            "ruxiq_tool_errors_total",
            "Tool calls that failed.",
            tool_rows(&|t| t.errors as f64),
        );
        counter(
            &mut out,
            "ruxiq_tool_denied_total",
            "Tool calls refused by policy or a person.",
            tool_rows(&|t| t.denied as f64),
        );
        let _ = writeln!(
            out,
            "# HELP ruxiq_tool_latency_ms Tool call latency.\n# TYPE ruxiq_tool_latency_ms histogram"
        );
        for (a, s) in &snap {
            for (t, ts) in &s.tools {
                let l = format!("agent=\"{}\",tool=\"{}\"", esc(a), esc(t));
                for (bound, n) in ts.latency.cumulative() {
                    let le = bound.map_or("+Inf".to_string(), |b| b.to_string());
                    let _ = writeln!(out, "ruxiq_tool_latency_ms_bucket{{{l},le=\"{le}\"}} {n}");
                }
                let _ = writeln!(
                    out,
                    "ruxiq_tool_latency_ms_sum{{{l}}} {}\nruxiq_tool_latency_ms_count{{{l}}} {}",
                    ts.latency.sum_ms(),
                    ts.latency.count()
                );
            }
        }
        let recoveries: Vec<_> = snap
            .iter()
            .flat_map(|(a, s)| {
                s.recoveries.iter().map(move |(c, n)| {
                    (
                        format!("agent=\"{}\",class=\"{}\"", esc(a), esc(c)),
                        *n as f64,
                    )
                })
            })
            .collect();
        counter(
            &mut out,
            "ruxiq_recoveries_total",
            "Tool failures handled by recovery, by class.",
            recoveries,
        );
        counter(
            &mut out,
            "ruxiq_approvals_requested_total",
            "Approvals asked for.",
            per_agent(&|s| s.approvals_requested as f64),
        );
        out
    }
}

fn status_name(s: &RunStatus) -> &'static str {
    s.as_str()
}

impl Observer for Metrics {
    fn on_event(&self, agent: &str, event: &AgentEvent) {
        let price = self.price_for(agent);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &mut *g;
        let stats = inner.agents.entry(agent.to_string()).or_default();
        match event {
            AgentEvent::RunStarted { run_id, .. } => {
                stats.runs_started += 1;
                inner
                    .starts
                    .insert((agent.to_string(), run_id.clone()), Instant::now());
            }
            AgentEvent::StepStarted { .. } => stats.steps += 1,
            AgentEvent::ModelReplied { usage, .. } => {
                stats.model_calls += 1;
                stats.prompt_tokens += usage.prompt_tokens;
                stats.completion_tokens += usage.completion_tokens;
                stats.token_cost += usage.prompt_tokens as f64 / 1e6 * price.prompt_per_million
                    + usage.completion_tokens as f64 / 1e6 * price.completion_per_million;
            }
            AgentEvent::ToolCallStarted { tool, .. } => {
                stats.tools.entry(tool.clone()).or_default().calls += 1
            }
            AgentEvent::ToolCallFinished {
                tool,
                outcome,
                duration_ms,
                cost,
                ..
            } => {
                let t = stats.tools.entry(tool.clone()).or_default();
                match outcome {
                    CallOutcome::Ok { .. } => t.ok += 1,
                    CallOutcome::Error { .. } => t.errors += 1,
                    CallOutcome::Denied { .. } => t.denied += 1,
                    CallOutcome::Skipped { .. } => t.skipped += 1,
                    _ => {}
                }
                t.cost += cost;
                t.latency.observe_ms(*duration_ms);
            }
            AgentEvent::ApprovalRequired { requests } => {
                stats.approvals_requested += requests.len() as u64
            }
            AgentEvent::ApprovalDecided { decision, .. } => {
                if matches!(decision, ruxiq_agent::Decision::Deny { .. }) {
                    stats.approvals_denied += 1;
                } else {
                    stats.approvals_approved += 1;
                }
            }
            AgentEvent::RunFinished { run_id, status, .. } => {
                *stats
                    .runs_finished
                    .entry(status_name(status).to_string())
                    .or_default() += 1;
                // a resumed run was not seen from its start, so it has no latency to record
                if let Some(start) = inner.starts.remove(&(agent.to_string(), run_id.clone())) {
                    stats.run_latency.observe(start.elapsed());
                }
            }
            AgentEvent::Recovery { class, .. } => {
                let label = serde_json::to_value(class)
                    .ok()
                    .and_then(|v| v.as_str().map(String::from))
                    .unwrap_or_else(|| "unknown".into());
                *stats.recoveries.entry(label).or_default() += 1;
            }
            _ => {}
        }
    }
}
