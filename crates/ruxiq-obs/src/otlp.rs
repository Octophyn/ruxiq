//! Traces for OpenTelemetry collectors, built from agent events.
//!
//! Each run becomes a trace: an `agent.run` span, an `agent.step` span per step with a `model.call` and one
//! `tool.<name>` span per tool call inside it. Spans are sent to the collector's `/v1/traces` endpoint
//! as OTLP/HTTP JSON when the run finishes. A run started with a W3C `traceparent` (see
//! [`TraceContext`]) joins the caller's trace, so a request that crosses services shows up as one trace.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use ruxiq_agent::{AgentEvent, CallOutcome, Observer, RunStatus};
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

/// A W3C trace context: which trace a request belongs to and which span called us.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceContext {
    /// The trace's id: 32 lowercase hex digits.
    pub trace_id: String,
    /// The calling span's id: 16 lowercase hex digits.
    pub parent_span_id: String,
    /// Whether the caller is recording this trace.
    pub sampled: bool,
}

impl TraceContext {
    /// Parses `00-<32 hex trace id>-<16 hex span id>-<2 hex flags>`.
    pub fn parse(traceparent: &str) -> Option<Self> {
        let p: Vec<&str> = traceparent.trim().split('-').collect();
        let hex = |s: &str, n: usize| {
            s.len() == n && s.chars().all(|c| c.is_ascii_hexdigit()) && s.chars().any(|c| c != '0')
        };
        (p.len() == 4 && p[0] == "00" && hex(p[1], 32) && hex(p[2], 16)).then(|| Self {
            trace_id: p[1].to_ascii_lowercase(),
            parent_span_id: p[2].to_ascii_lowercase(),
            sampled: u8::from_str_radix(p[3], 16)
                .map(|f| f & 1 == 1)
                .unwrap_or(true),
        })
    }

    /// The header to send downstream so the next service continues this trace from `span_id`.
    pub fn header(trace_id: &str, span_id: &str) -> String {
        format!("00-{trace_id}-{span_id}-01")
    }
}

static COUNTER: AtomicU64 = AtomicU64::new(1);

/// A pseudo-random 64-bit value (SplitMix64 over time and a counter). Trace ids need to be unique, not secret.
fn next_u64() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut z = nanos
        ^ COUNTER
            .fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed)
            .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) | 1
}

fn span_id() -> String {
    format!("{:016x}", next_u64())
}

fn trace_id() -> String {
    format!("{:016x}{:016x}", next_u64(), next_u64())
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

struct Span {
    id: String,
    parent: Option<String>,
    name: String,
    start: u64,
    end: u64,
    attrs: Vec<(String, Value)>,
    error: Option<String>,
}

impl Span {
    fn new(name: impl Into<String>, parent: Option<String>) -> Self {
        Self {
            id: span_id(),
            parent,
            name: name.into(),
            start: now_ns(),
            end: 0,
            attrs: vec![],
            error: None,
        }
    }

    fn attr(&mut self, k: &str, v: impl Into<Value>) {
        self.attrs.push((k.to_string(), v.into()));
    }

    fn finish(mut self) -> Self {
        self.end = now_ns().max(self.start);
        self
    }
}

struct RunTrace {
    trace_id: String,
    sampled: bool,
    root: Span,
    step: Option<Span>,
    model: Option<Span>,
    tools: HashMap<String, Span>,
    done: Vec<Span>,
    tokens: u64,
}

enum Msg {
    Export(Vec<(String, Vec<Span>)>),
    Flush(oneshot::Sender<()>),
}

/// An [`Observer`] that sends traces to an OpenTelemetry collector. Create it inside a Tokio runtime.
pub struct OtlpExporter {
    runs: Mutex<HashMap<String, RunTrace>>,
    tx: mpsc::UnboundedSender<Msg>,
    service: String,
}

fn attr_json(k: &str, v: &Value) -> Value {
    let value = match v {
        Value::String(s) => json!({"stringValue": s}),
        Value::Bool(b) => json!({"boolValue": b}),
        Value::Number(n) if n.is_i64() || n.is_u64() => json!({"intValue": n.to_string()}),
        other => json!({"stringValue": other.to_string()}),
    };
    json!({"key": k, "value": value})
}

fn span_json(trace: &str, s: &Span) -> Value {
    let mut v = json!({
        "traceId": trace, "spanId": s.id, "name": s.name, "kind": 1,
        "startTimeUnixNano": s.start.to_string(), "endTimeUnixNano": s.end.to_string(),
        "attributes": s.attrs.iter().map(|(k, v)| attr_json(k, v)).collect::<Vec<_>>(),
        "status": match &s.error { Some(m) => json!({"code": 2, "message": m}), None => json!({"code": 1}) },
    });
    if let Some(p) = &s.parent {
        v["parentSpanId"] = json!(p);
    }
    v
}

impl OtlpExporter {
    /// `endpoint` is the collector's base URL (`http://localhost:4318`) or its full `/v1/traces` URL.
    pub fn new(endpoint: &str, service_name: impl Into<String>) -> Self {
        let service = service_name.into();
        let url = if endpoint.ends_with("/v1/traces") {
            endpoint.to_string()
        } else {
            format!("{}/v1/traces", endpoint.trim_end_matches('/'))
        };
        let (tx, mut rx) = mpsc::unbounded_channel::<Msg>();
        let svc = service.clone();
        tokio::spawn(async move {
            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(10))
                .build()
                .expect("static client configuration");
            while let Some(msg) = rx.recv().await {
                match msg {
                    Msg::Flush(done) => {
                        let _ = done.send(());
                    }
                    Msg::Export(runs) => {
                        let spans: Vec<Value> = runs
                            .iter()
                            .flat_map(|(t, ss)| ss.iter().map(move |s| span_json(t, s)))
                            .collect();
                        let body = json!({"resourceSpans": [{
                            "resource": {"attributes": [attr_json("service.name", &json!(svc))]},
                            "scopeSpans": [{"scope": {"name": "ruxiq-obs"}, "spans": spans}],
                        }]});
                        // telemetry must never break the application: a failed export is logged and dropped
                        if let Err(e) = client
                            .post(&url)
                            .header("Content-Type", "application/json")
                            .body(body.to_string())
                            .send()
                            .await
                            .and_then(|r| r.error_for_status())
                        {
                            tracing_free_log(&format!("could not export traces: {e}"));
                        }
                    }
                }
            }
        });
        Self {
            runs: Mutex::new(HashMap::new()),
            tx,
            service,
        }
    }

    /// The `service.name` spans are reported under.
    pub fn service_name(&self) -> &str {
        &self.service
    }

    /// Waits until everything finished so far has been sent (call before shutting down).
    pub async fn flush(&self) {
        let (tx, rx) = oneshot::channel();
        if self.tx.send(Msg::Flush(tx)).is_ok() {
            let _ = rx.await;
        }
    }
}

fn tracing_free_log(msg: &str) {
    eprintln!("ruxiq-obs: {msg}");
}

impl Observer for OtlpExporter {
    fn on_event(&self, _agent: &str, _event: &AgentEvent) {}

    fn on_run_event(&self, agent: &str, current_run: &str, event: &AgentEvent) {
        let mut runs = self.runs.lock().unwrap_or_else(|e| e.into_inner());
        match event {
            AgentEvent::RunStarted {
                run_id,
                traceparent,
            } => {
                let ctx = traceparent.as_deref().and_then(TraceContext::parse);
                let mut root =
                    Span::new("agent.run", ctx.as_ref().map(|c| c.parent_span_id.clone()));
                root.attr("agent.name", agent);
                root.attr("agent.run_id", run_id.as_str());
                runs.insert(
                    run_id.clone(),
                    RunTrace {
                        trace_id: ctx.as_ref().map_or_else(trace_id, |c| c.trace_id.clone()),
                        sampled: ctx.as_ref().is_none_or(|c| c.sampled),
                        root,
                        step: None,
                        model: None,
                        tools: HashMap::new(),
                        done: vec![],
                        tokens: 0,
                    },
                );
            }
            AgentEvent::RunFinished { run_id, status, .. } => {
                let Some(mut t) = runs.remove(run_id) else {
                    return;
                };
                if let Some(s) = t.step.take() {
                    t.done.push(s.finish());
                }
                let mut root = t.root;
                root.attr(
                    "agent.status",
                    format!("{status:?}")
                        .split([' ', '{'])
                        .next()
                        .unwrap_or("")
                        .to_lowercase(),
                );
                root.attr("gen_ai.usage.total_tokens", t.tokens as i64);
                if let RunStatus::Failed { reason } = status {
                    root.error = Some(reason.clone());
                }
                t.done.push(root.finish());
                if t.sampled {
                    let _ = self.tx.send(Msg::Export(vec![(t.trace_id, t.done)]));
                }
            }
            other => {
                let Some(t) = runs.get_mut(current_run) else {
                    return;
                };
                match other {
                    AgentEvent::StepStarted { step } => {
                        if let Some(s) = t.step.take() {
                            t.done.push(s.finish());
                        }
                        let mut s = Span::new("agent.step", Some(t.root.id.clone()));
                        s.attr("agent.step", *step as i64);
                        let mut m = Span::new("model.call", Some(s.id.clone()));
                        m.attr("gen_ai.system", agent);
                        t.model = Some(m);
                        t.step = Some(s);
                    }
                    AgentEvent::ModelReplied {
                        tool_calls, usage, ..
                    } => {
                        if let Some(mut m) = t.model.take() {
                            m.attr("gen_ai.usage.input_tokens", usage.prompt_tokens as i64);
                            m.attr("gen_ai.usage.output_tokens", usage.completion_tokens as i64);
                            m.attr("agent.tool_calls_requested", tool_calls.len() as i64);
                            t.tokens += usage.total_tokens;
                            t.done.push(m.finish());
                        }
                    }
                    AgentEvent::ToolCallStarted { call_id, tool, .. } => {
                        let mut s = Span::new(
                            format!("tool.{tool}"),
                            t.step
                                .as_ref()
                                .map(|s| s.id.clone())
                                .or(Some(t.root.id.clone())),
                        );
                        s.attr("tool.name", tool.as_str());
                        s.attr("tool.call_id", call_id.as_str());
                        t.tools.insert(call_id.clone(), s);
                    }
                    AgentEvent::ToolCallFinished {
                        call_id,
                        outcome,
                        duration_ms,
                        cost,
                        ..
                    } => {
                        if let Some(mut s) = t.tools.remove(call_id) {
                            s.attr("tool.duration_ms", *duration_ms as i64);
                            if *cost > 0.0 {
                                s.attr("tool.cost", format!("{cost}"));
                            }
                            match outcome {
                                CallOutcome::Error { message } => {
                                    s.error = Some(message.chars().take(200).collect())
                                }
                                CallOutcome::Denied { reason } => {
                                    s.error = Some(format!("denied: {reason}"))
                                }
                                _ => {}
                            }
                            t.done.push(s.finish());
                        }
                    }
                    AgentEvent::Recovery { class, action, .. } => {
                        if let Some(s) = t.step.as_mut() {
                            s.attr(
                                "recovery",
                                format!(
                                    "{}: {action}",
                                    serde_json::to_value(class)
                                        .ok()
                                        .and_then(|v| v.as_str().map(String::from))
                                        .unwrap_or_default()
                                ),
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}
