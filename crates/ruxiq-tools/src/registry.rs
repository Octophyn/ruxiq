use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use futures_util::FutureExt;
use futures_util::future::join_all;
use ruxiq_models::tool::ToolDefinition;
use serde_json::Value;
use tokio::sync::Semaphore;
use tracing::Instrument;

use crate::error::ToolError;
use crate::limit::{Admission, BreakerConfig, Outcome, RateLimitBackend, acquire_or_grant};
use crate::policy::{CircuitBreaker, RateLimiter};
use crate::select::ToolSelector;
use crate::spec::{ToolContext, ToolOutput, ToolSpec};
use crate::tool::{Health, Tool};
use crate::validate::SchemaValidator;

/// Registry-wide defaults for the policies a tool does not set itself.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RegistryConfig {
    /// Applied to tools without their own timeout. `None` lets them run unbounded.
    pub default_timeout: Option<Duration>,
    /// Consecutive tool faults that open the circuit; 0 disables circuit breaking.
    pub breaker_threshold: u32,
    /// How long an open circuit refuses calls (default 30 s).
    pub breaker_cooldown: Duration,
    /// Longest a health check may take (default 5 s).
    pub health_check_timeout: Duration,
}

impl Default for RegistryConfig {
    fn default() -> Self {
        Self {
            default_timeout: Some(Duration::from_secs(30)),
            breaker_threshold: 5,
            breaker_cooldown: Duration::from_secs(30),
            health_check_timeout: Duration::from_secs(5),
        }
    }
}

/// Counters for one tool.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToolStats {
    /// Calls made.
    pub calls: u64,
    /// Calls that succeeded.
    pub successes: u64,
    /// Calls that failed.
    pub failures: u64,
    /// Extra attempts made by the retry policy.
    pub retries: u64,
    /// Time spent, over all calls, in milliseconds.
    pub total_ms: u64,
    /// The latest failure.
    pub last_error: Option<String>,
}

/// A successful tool call with how it went.
#[derive(Debug, Clone)]
pub struct ToolRun {
    /// What the tool returned.
    pub output: ToolOutput,
    /// What to show a model: the output as text, cut to the tool's `max_output_bytes`.
    pub text: String,
    /// Whether `text` was cut.
    pub truncated: bool,
    /// Attempts made.
    pub attempts: u32,
    /// How long it took.
    pub elapsed: Duration,
    /// The tool's cost for the call.
    pub cost: f64,
}

struct Entry {
    tool: Arc<dyn Tool>,
    spec: ToolSpec,
    validator: SchemaValidator,
    limiter: Option<RateLimiter>,
    breaker: Option<CircuitBreaker>,
    concurrency: Option<Arc<Semaphore>>,
    enabled: AtomicBool,
    stats: Mutex<ToolStats>,
}

struct Inner {
    tools: RwLock<HashMap<String, Arc<Entry>>>,
    config: RegistryConfig,
    /// Shared state for rate limits and breakers; `None` keeps it in each entry.
    limits: Option<Arc<dyn RateLimitBackend>>,
}

/// The set of tools available to agents, and the single place where calls are
/// made, so that every call gets the same policy treatment:
///
/// permission check, argument validation, rate limit, circuit breaker,
/// concurrency limit, timeout, cancellation, retries for idempotent tools,
/// and an output size cap.
///
/// Cloning is cheap and shares the same tools.
#[derive(Clone)]
pub struct ToolRegistry {
    inner: Arc<Inner>,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

fn truncate_to_bytes(text: &str, max: usize) -> (String, bool) {
    if text.len() <= max {
        return (text.to_owned(), false);
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    (
        format!("{}\n…[truncated {} bytes]", &text[..end], text.len() - end),
        true,
    )
}

impl ToolRegistry {
    /// An empty registry with the default settings.
    pub fn new() -> Self {
        Self::with_config(RegistryConfig::default())
    }

    /// An empty registry with `config`.
    pub fn with_config(config: RegistryConfig) -> Self {
        Self {
            inner: Arc::new(Inner {
                tools: RwLock::new(HashMap::new()),
                config,
                limits: None,
            }),
        }
    }

    /// A registry whose rate limits and circuit breakers keep their state in `backend`, so every process sharing
    /// it shares one budget per tool (keys `tool:<name>` and `tool-breaker:<name>`). A backend error lets the call
    /// through, and is logged. [`circuit_open`](Self::circuit_open) then reports only this process's view.
    pub fn with_limits(config: RegistryConfig, backend: Arc<dyn RateLimitBackend>) -> Self {
        Self {
            inner: Arc::new(Inner {
                tools: RwLock::new(HashMap::new()),
                config,
                limits: Some(backend),
            }),
        }
    }

    fn build(&self, tool: Arc<dyn Tool>) -> Result<Arc<Entry>, ToolError> {
        let spec = tool.spec().clone();
        if !ToolSpec::validate_name(&spec.name) {
            return Err(ToolError::InvalidDefinition(format!(
                "`{}` is not a valid tool name (use 1-64 letters, digits, `_` or `-`)",
                spec.name
            )));
        }
        if spec.description.trim().is_empty() {
            return Err(ToolError::InvalidDefinition(format!(
                "tool `{}` needs a description; the model chooses tools by it",
                spec.name
            )));
        }
        let validator = SchemaValidator::new(&spec.input_schema)?;
        let cfg = &self.inner.config;
        Ok(Arc::new(Entry {
            limiter: spec
                .rate_limit
                .map(|r| RateLimiter::new(r.per_second, r.burst)),
            breaker: (cfg.breaker_threshold > 0)
                .then(|| CircuitBreaker::new(cfg.breaker_threshold, cfg.breaker_cooldown)),
            concurrency: spec.max_concurrency.map(|n| Arc::new(Semaphore::new(n))),
            enabled: AtomicBool::new(true),
            stats: Mutex::new(ToolStats::default()),
            validator,
            spec,
            tool,
        }))
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, HashMap<String, Arc<Entry>>> {
        self.inner.tools.write().unwrap_or_else(|e| e.into_inner())
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, HashMap<String, Arc<Entry>>> {
        self.inner.tools.read().unwrap_or_else(|e| e.into_inner())
    }

    fn entry(&self, name: &str) -> Option<Arc<Entry>> {
        self.read().get(name).cloned()
    }

    /// Adds a tool. Fails if the name is taken (use [`update`](Self::update) to replace one),
    /// the name is not usable by model providers, or the schema is not valid JSON Schema.
    pub fn register(&self, tool: Arc<dyn Tool>) -> Result<(), ToolError> {
        let entry = self.build(tool)?;
        let mut tools = self.write();
        if tools.contains_key(&entry.spec.name) {
            return Err(ToolError::InvalidDefinition(format!(
                "a tool named `{}` is already registered",
                entry.spec.name
            )));
        }
        tools.insert(entry.spec.name.clone(), entry);
        Ok(())
    }

    /// Registers every tool, stopping at the first failure.
    pub fn register_all(
        &self,
        tools: impl IntoIterator<Item = Arc<dyn Tool>>,
    ) -> Result<(), ToolError> {
        tools.into_iter().try_for_each(|t| self.register(t))
    }

    /// Replaces a registered tool with a new version; returns the old version string.
    /// Counters and the enabled flag restart with the new definition.
    pub fn update(&self, tool: Arc<dyn Tool>) -> Result<String, ToolError> {
        let entry = self.build(tool)?;
        let mut tools = self.write();
        match tools.insert(entry.spec.name.clone(), entry.clone()) {
            Some(old) => Ok(old.spec.version.clone()),
            None => {
                tools.remove(&entry.spec.name);
                Err(ToolError::NotFound(entry.spec.name.clone()))
            }
        }
    }

    /// Forgets a tool; `false` if there was none.
    pub fn remove(&self, name: &str) -> bool {
        self.write().remove(name).is_some()
    }

    /// Hides a tool from selection and refuses calls to it, without forgetting it.
    pub fn set_enabled(&self, name: &str, enabled: bool) -> Result<(), ToolError> {
        let entry = self
            .entry(name)
            .ok_or_else(|| ToolError::NotFound(name.to_owned()))?;
        entry.enabled.store(enabled, Ordering::SeqCst);
        Ok(())
    }

    /// Whether the tool exists and is enabled.
    pub fn is_enabled(&self, name: &str) -> bool {
        self.entry(name)
            .is_some_and(|e| e.enabled.load(Ordering::SeqCst))
    }

    /// Number of tools.
    pub fn len(&self) -> usize {
        self.read().len()
    }

    /// Whether there are no tools.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether a tool has this name.
    pub fn contains(&self, name: &str) -> bool {
        self.read().contains_key(name)
    }

    /// The tool's spec.
    pub fn spec(&self, name: &str) -> Option<ToolSpec> {
        self.entry(name).map(|e| e.spec.clone())
    }

    /// Specs of all enabled tools, by name.
    pub fn list(&self) -> Vec<ToolSpec> {
        let mut specs: Vec<ToolSpec> = self
            .read()
            .values()
            .filter(|e| e.enabled.load(Ordering::SeqCst))
            .map(|e| e.spec.clone())
            .collect();
        specs.sort_by(|a, b| a.name.cmp(&b.name));
        specs
    }

    /// The model-facing definitions of the named tools (unknown or disabled names are skipped).
    pub fn definitions(&self, names: &[String]) -> Vec<ToolDefinition> {
        names
            .iter()
            .filter_map(|n| self.entry(n))
            .filter(|e| e.enabled.load(Ordering::SeqCst))
            .map(|e| {
                ToolDefinition::new(
                    e.spec.name.clone(),
                    e.spec.description.clone(),
                    e.spec.input_schema.clone(),
                )
            })
            .collect()
    }

    /// The model-facing definitions of every enabled tool.
    pub fn all_definitions(&self) -> Vec<ToolDefinition> {
        let names: Vec<String> = self.list().into_iter().map(|s| s.name).collect();
        self.definitions(&names)
    }

    /// Asks `selector` which enabled tools suit `task`.
    pub fn select(&self, selector: &dyn ToolSelector, task: &str, limit: usize) -> Vec<String> {
        selector.select(task, &self.list(), limit)
    }

    /// The tool's counters.
    pub fn stats(&self, name: &str) -> Option<ToolStats> {
        self.entry(name)
            .and_then(|e| e.stats.lock().ok().map(|s| s.clone()))
    }

    /// Whether the tool's circuit breaker is currently open.
    pub fn circuit_open(&self, name: &str) -> bool {
        self.entry(name)
            .and_then(|e| e.breaker.as_ref().map(CircuitBreaker::is_open))
            .unwrap_or(false)
    }

    /// Probes every enabled tool concurrently; a probe that does not answer in
    /// time counts as unhealthy.
    pub async fn check_health(&self) -> Vec<(String, Health)> {
        let limit = self.inner.config.health_check_timeout;
        let entries: Vec<Arc<Entry>> = self
            .read()
            .values()
            .filter(|e| e.enabled.load(Ordering::SeqCst))
            .cloned()
            .collect();
        let mut results = join_all(entries.into_iter().map(|e| async move {
            let health = tokio::time::timeout(limit, e.tool.health())
                .await
                .unwrap_or(Health::Unhealthy("health check timed out".into()));
            (e.spec.name.clone(), health)
        }))
        .await;
        results.sort_by(|a, b| a.0.cmp(&b.0));
        results
    }

    /// Calls a tool by name, applying every policy. Failures that the model can
    /// act on (bad arguments, denied, rate limited) come back as `Err` too, so
    /// callers decide how to present them.
    pub async fn execute(
        &self,
        name: &str,
        input: Value,
        ctx: &ToolContext,
    ) -> Result<ToolRun, ToolError> {
        let entry = self
            .entry(name)
            .ok_or_else(|| ToolError::NotFound(name.to_owned()))?;
        let span = tracing::info_span!("tool.call", tool = name, call_id = %ctx.call_id);
        let started = Instant::now();
        let result = self
            .execute_entry(&entry, input, ctx)
            .instrument(span)
            .await;

        if let Ok(mut stats) = entry.stats.lock() {
            stats.calls += 1;
            stats.total_ms += started.elapsed().as_millis() as u64;
            match &result {
                Ok(run) => {
                    stats.successes += 1;
                    stats.retries += u64::from(run.attempts.saturating_sub(1));
                }
                Err(e) => {
                    stats.failures += 1;
                    stats.last_error = Some(e.to_string());
                }
            }
        }
        result
    }

    async fn execute_entry(
        &self,
        entry: &Arc<Entry>,
        input: Value,
        ctx: &ToolContext,
    ) -> Result<ToolRun, ToolError> {
        let spec = &entry.spec;
        if !entry.enabled.load(Ordering::SeqCst) {
            return Err(ToolError::Disabled(spec.name.clone()));
        }
        if let Some(missing) = ctx.principal.missing(&spec.permissions) {
            return Err(ToolError::Denied(format!(
                "`{}` requires the `{missing}` permission",
                spec.name
            )));
        }
        entry.validator.check(&input)?;
        if ctx.cancel.is_cancelled() {
            return Err(ToolError::Cancelled);
        }
        if let Some(backend) = &self.inner.limits {
            return self
                .execute_shared(backend.as_ref(), entry, input, ctx)
                .await;
        }
        if let Some(limiter) = &entry.limiter {
            limiter
                .try_acquire()
                .map_err(|retry_after| ToolError::RateLimited { retry_after })?;
        }
        if let Some(breaker) = &entry.breaker {
            breaker
                .allow()
                .map_err(|retry_after| ToolError::CircuitOpen { retry_after })?;
        }
        // from here on the breaker has been consulted, so every path must report back to it
        let result = self.run_with_retries(entry, input, ctx).await;
        if let Some(breaker) = &entry.breaker {
            match &result {
                Ok(_) => breaker.record_success(),
                Err((e, _)) if e.is_tool_fault() => breaker.record_failure(),
                Err(_) => breaker.record_neutral(),
            }
        }
        result.map_err(|(e, _)| e)
    }

    /// The same policy with the limit and breaker state in a shared backend.
    async fn execute_shared(
        &self,
        backend: &dyn RateLimitBackend,
        entry: &Arc<Entry>,
        input: Value,
        ctx: &ToolContext,
    ) -> Result<ToolRun, ToolError> {
        let name = &entry.spec.name;
        if let Some(limit) = entry.spec.rate_limit
            && let Admission::Wait(retry_after) =
                acquire_or_grant(backend, &format!("tool:{name}"), limit).await
        {
            return Err(ToolError::RateLimited { retry_after });
        }
        let cfg = &self.inner.config;
        let breaker = (cfg.breaker_threshold > 0).then_some(BreakerConfig {
            threshold: cfg.breaker_threshold,
            cooldown: cfg.breaker_cooldown,
        });
        let key = format!("tool-breaker:{name}");
        if let Some(b) = breaker {
            match backend.breaker_allow(&key, b).await {
                Ok(Admission::Wait(retry_after)) => {
                    return Err(ToolError::CircuitOpen { retry_after });
                }
                Ok(Admission::Granted) => {}
                Err(e) => {
                    tracing::warn!(tool = %name, error = %e, "breaker backend failed; allowing the call")
                }
            }
        }
        let result = self.run_with_retries(entry, input, ctx).await;
        if let Some(b) = breaker {
            let outcome = match &result {
                Ok(_) => Outcome::Success,
                Err((e, _)) if e.is_tool_fault() => Outcome::Failure,
                Err(_) => Outcome::Neutral,
            };
            // keep the tool's own view in step, for circuit_open
            if let Some(local) = &entry.breaker {
                match outcome {
                    Outcome::Success => local.record_success(),
                    Outcome::Failure => local.record_failure(),
                    Outcome::Neutral => local.record_neutral(),
                }
            }
            if let Err(e) = backend.breaker_record(&key, outcome, b).await {
                tracing::warn!(tool = %name, error = %e, "breaker backend failed to record a call");
            }
        }
        result.map_err(|(e, _)| e)
    }

    async fn run_with_retries(
        &self,
        entry: &Arc<Entry>,
        input: Value,
        ctx: &ToolContext,
    ) -> Result<ToolRun, (ToolError, u32)> {
        let spec = &entry.spec;
        let _permit = match &entry.concurrency {
            Some(sem) => tokio::select! {
                biased;
                _ = ctx.cancel.cancelled() => return Err((ToolError::Cancelled, 0)),
                p = sem.clone().acquire_owned() => p.ok(),
            },
            None => None,
        };

        let started = Instant::now();
        let max_attempts = spec.retry.max_attempts.max(1);
        let mut attempt = 0;
        loop {
            attempt += 1;
            match self.attempt(entry, input.clone(), ctx).await {
                Ok(output) => {
                    let (text, truncated) =
                        truncate_to_bytes(&output.to_model_text(), spec.max_output_bytes);
                    return Ok(ToolRun {
                        output,
                        text,
                        truncated,
                        attempts: attempt,
                        elapsed: started.elapsed(),
                        cost: spec.cost,
                    });
                }
                // repeating a call is only safe when the tool says it is idempotent
                Err(e)
                    if attempt < max_attempts
                        && spec.idempotent
                        && e.is_retryable()
                        && !ctx.cancel.is_cancelled() =>
                {
                    let delay = spec.retry.delay(attempt);
                    tracing::debug!(tool = %spec.name, attempt, ?delay, error = %e, "retrying tool call");
                    tokio::select! {
                        biased;
                        _ = ctx.cancel.cancelled() => return Err((ToolError::Cancelled, attempt)),
                        _ = tokio::time::sleep(delay) => {}
                    }
                }
                Err(e) => return Err((e, attempt)),
            }
        }
    }

    async fn attempt(
        &self,
        entry: &Arc<Entry>,
        input: Value,
        ctx: &ToolContext,
    ) -> Result<ToolOutput, ToolError> {
        let limit = entry.spec.timeout().or(self.inner.config.default_timeout);
        // a panicking tool must not take the caller down with it
        let guarded = async {
            AssertUnwindSafe(entry.tool.call(ctx, input))
                .catch_unwind()
                .await
                .unwrap_or_else(|panic| {
                    let what = panic
                        .downcast_ref::<&str>()
                        .map(|s| (*s).to_owned())
                        .or_else(|| panic.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "unknown cause".into());
                    Err(ToolError::failed(format!("the tool crashed: {what}")))
                })
        };
        let call = async {
            match limit {
                Some(t) => tokio::time::timeout(t, guarded)
                    .await
                    .unwrap_or(Err(ToolError::Timeout(t))),
                None => guarded.await,
            }
        };
        tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => Err(ToolError::Cancelled),
            r = call => r,
        }
    }
}
