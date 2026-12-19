use std::collections::BTreeSet;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cancel::CancelToken;

/// How much harm a call could do. Agents use it to decide when to ask a human.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Risk {
    /// Read-only or trivially reversible.
    #[default]
    Safe,
    /// Changes state or reaches outside the system.
    Sensitive,
    /// Hard to undo: deletes data, spends money, runs arbitrary code.
    Dangerous,
}

/// How failed calls are retried.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetryPolicy {
    /// Total attempts, first included (1 means never retry).
    pub max_attempts: u32,
    /// Wait before the first retry, in milliseconds; doubled each time.
    pub base_delay_ms: u64,
    /// Longest wait, in milliseconds.
    pub max_delay_ms: u64,
}

impl RetryPolicy {
    /// Never retries.
    pub fn none() -> Self {
        Self {
            max_attempts: 1,
            base_delay_ms: 0,
            max_delay_ms: 0,
        }
    }

    /// Up to `max_attempts` attempts, waiting `base` and doubling up to 10 s.
    pub fn exponential(max_attempts: u32, base: Duration) -> Self {
        Self {
            max_attempts: max_attempts.max(1),
            base_delay_ms: base.as_millis() as u64,
            max_delay_ms: 10_000,
        }
    }

    /// Delay before retry number `attempt` (1-based: after the first failure, 1).
    pub fn delay(&self, attempt: u32) -> Duration {
        let exp = self
            .base_delay_ms
            .saturating_mul(1u64 << attempt.saturating_sub(1).min(20));
        Duration::from_millis(exp.min(self.max_delay_ms.max(self.base_delay_ms)))
    }
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self::none()
    }
}

/// Token-bucket limit on how often a tool may be called.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RateLimit {
    /// Steady calls per second.
    pub per_second: f64,
    /// Calls allowed in a burst before the steady rate applies.
    pub burst: u32,
}

/// Describes a tool: what the model sees, and the policies the registry enforces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    /// The name the model calls it by.
    pub name: String,
    /// What it does, for the model.
    pub description: String,
    /// Free-form version of the tool's behaviour or contract (e.g. semver).
    pub version: String,
    /// JSON Schema of the arguments object.
    pub input_schema: Value,
    /// JSON Schema of the result.
    pub output_schema: Option<Value>,
    /// Labels for selection and policy.
    pub tags: Vec<String>,
    /// Permissions a caller must hold to use this tool.
    pub permissions: Vec<String>,
    /// How much harm a mistaken call could do.
    pub risk: Risk,
    /// Does not change anything outside the process.
    pub read_only: bool,
    /// Repeating a call has the same effect as making it once, so retries are safe.
    pub idempotent: bool,
    /// Longest a call may take.
    pub timeout_ms: Option<u64>,
    /// How failures are retried.
    pub retry: RetryPolicy,
    /// How often it may be called.
    pub rate_limit: Option<RateLimit>,
    /// Most calls at the same time.
    pub max_concurrency: Option<usize>,
    /// Abstract cost units charged per call, for budgeting.
    pub cost: f64,
    /// Longer results are truncated before they reach the model.
    pub max_output_bytes: usize,
    /// The call starts work that finishes later: what it returns at once is an interim result (a ticket, a job id),
    /// and the final result is delivered with `Agent::complete_tool`.
    #[serde(default)]
    pub long_running: bool,
}

impl ToolSpec {
    /// A safe tool with no limits, no retries and a 16 KiB output cap.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            version: "1.0.0".into(),
            input_schema,
            output_schema: None,
            tags: vec![],
            permissions: vec![],
            risk: Risk::Safe,
            read_only: false,
            idempotent: false,
            timeout_ms: None,
            retry: RetryPolicy::none(),
            rate_limit: None,
            max_concurrency: None,
            cost: 0.0,
            max_output_bytes: 16 * 1024,
            long_running: false,
        }
    }

    /// The timeout as a duration.
    pub fn timeout(&self) -> Option<Duration> {
        self.timeout_ms.map(Duration::from_millis)
    }

    /// Names must be usable as function names by every model provider.
    pub fn validate_name(name: &str) -> bool {
        !name.is_empty()
            && name.len() <= 64
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    }
}

/// Who is calling a tool, and what they are allowed to do.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Principal {
    /// Who.
    pub subject: Option<String>,
    /// Which tenant.
    pub tenant: Option<String>,
    /// Granted permissions. `*` grants everything; `*` segments are wildcards (see [`permission_matches`]).
    pub permissions: BTreeSet<String>,
}

impl Principal {
    /// A caller with no permissions: may use only tools that require none.
    pub fn anonymous() -> Self {
        Self::default()
    }

    /// A caller allowed to use every tool.
    pub fn superuser() -> Self {
        Self::anonymous().grant("*")
    }

    /// Grants a permission.
    pub fn grant(mut self, permission: impl Into<String>) -> Self {
        self.permissions.insert(permission.into());
        self
    }

    /// Sets who.
    pub fn subject(mut self, subject: impl Into<String>) -> Self {
        self.subject = Some(subject.into());
        self
    }

    /// Sets the tenant.
    pub fn tenant(mut self, tenant: impl Into<String>) -> Self {
        self.tenant = Some(tenant.into());
        self
    }

    /// The first of `required` that this principal lacks, if any.
    pub fn missing<'a>(&self, required: &'a [String]) -> Option<&'a str> {
        if self.permissions.contains("*") {
            return None;
        }
        required
            .iter()
            .find(|p| !self.permissions.iter().any(|g| permission_matches(g, p)))
            .map(String::as_str)
    }
}

/// Whether a granted permission covers a required one.
///
/// Permissions are `:`-separated segments. A granted `*` segment matches exactly one segment
/// (`agents:*:run` covers `agents:support:run`); a **trailing** `*` matches one or more remaining
/// segments (`refunds:*` covers `refunds:write` and `refunds:admin:read`); a lone `*` covers everything.
/// Anything else must match exactly. Required permissions are never treated as patterns.
pub fn permission_matches(granted: &str, required: &str) -> bool {
    if granted == required || granted == "*" {
        return true;
    }
    let g: Vec<&str> = granted.split(':').collect();
    let r: Vec<&str> = required.split(':').collect();
    for (i, seg) in g.iter().enumerate() {
        let last = i + 1 == g.len();
        if *seg == "*" && last {
            return r.len() > i;
        }
        match r.get(i) {
            Some(x) if *seg == "*" || seg == x => {}
            _ => return false,
        }
    }
    g.len() == r.len()
}

/// Typed values that code running a tool hands to it, one per type: a session, a database handle, credentials.
/// Unlike `metadata` they are never shown to anyone or serialised.
///
/// ```
/// use ruxiq_tools::{Extensions, ToolContext};
///
/// struct Tenant(&'static str);
/// let ctx = ToolContext::new("call_1").with_extension(Tenant("acme"));
/// assert_eq!(ctx.extension::<Tenant>().map(|t| t.0), Some("acme"));
/// assert!(Extensions::new().get::<Tenant>().is_none());
/// ```
#[derive(Clone, Default)]
pub struct Extensions(
    std::sync::Arc<
        std::collections::HashMap<
            std::any::TypeId,
            std::sync::Arc<dyn std::any::Any + Send + Sync>,
        >,
    >,
);

impl Extensions {
    /// No values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `value`, replacing one of the same type.
    pub fn insert<T: Send + Sync + 'static>(&mut self, value: T) {
        std::sync::Arc::make_mut(&mut self.0)
            .insert(std::any::TypeId::of::<T>(), std::sync::Arc::new(value));
    }

    /// Adds `value`, replacing one of the same type.
    pub fn with<T: Send + Sync + 'static>(mut self, value: T) -> Self {
        self.insert(value);
        self
    }

    /// The value of type `T`.
    pub fn get<T: Send + Sync + 'static>(&self) -> Option<&T> {
        self.0
            .get(&std::any::TypeId::of::<T>())
            .and_then(|v| v.downcast_ref())
    }

    /// Number of values.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl std::fmt::Debug for Extensions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Extensions({} values)", self.0.len())
    }
}

/// Model tokens and cost spent so far through a [`Spend`] meter.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[non_exhaustive]
pub struct SpendTotals {
    /// Model tokens.
    pub usage: ruxiq_models::response::TokenUsage,
    /// Cost, in the unit of [`ToolSpec::cost`].
    pub cost: f64,
}

/// What a tool spent on the caller's behalf — an agent it ran, a model it called — so the
/// caller can count it against its own budgets. Clones share one meter.
#[derive(Debug, Clone, Default)]
pub struct Spend(std::sync::Arc<std::sync::Mutex<SpendTotals>>);

impl Spend {
    /// Adds model tokens and cost to the meter.
    pub fn record(&self, usage: ruxiq_models::response::TokenUsage, cost: f64) {
        let mut t = self.0.lock().unwrap_or_else(|e| e.into_inner());
        t.usage.add(usage);
        t.cost += cost;
    }

    /// Everything recorded so far.
    pub fn totals(&self) -> SpendTotals {
        *self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Everything a running tool may need to know about the call.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ToolContext {
    /// Identifies the call.
    pub call_id: String,
    /// Cancelled when the call should stop.
    pub cancel: CancelToken,
    /// Who the call is for.
    pub principal: Principal,
    /// The run's metadata.
    pub metadata: serde_json::Map<String, Value>,
    /// Values the caller's code passed down; see [`Extensions`].
    pub extensions: Extensions,
    /// Where a tool records model tokens and cost it spent for the caller; agents add it to the run's
    /// usage and cost, so their budgets cover delegated work.
    pub spend: Spend,
}

impl ToolContext {
    /// A context for `call_id` acting as a superuser; the registry and agents set the real principal.
    pub fn new(call_id: impl Into<String>) -> Self {
        Self {
            call_id: call_id.into(),
            cancel: CancelToken::new(),
            principal: Principal::superuser(),
            metadata: Default::default(),
            extensions: Extensions::default(),
            spend: Spend::default(),
        }
    }

    /// Sets the metadata.
    pub fn with_metadata(mut self, metadata: serde_json::Map<String, Value>) -> Self {
        self.metadata = metadata;
        self
    }

    /// Sets the extensions.
    pub fn with_extensions(mut self, extensions: Extensions) -> Self {
        self.extensions = extensions;
        self
    }

    /// Adds an extension.
    pub fn with_extension<T: Send + Sync + 'static>(mut self, value: T) -> Self {
        self.extensions.insert(value);
        self
    }

    /// A value of type `T` the caller passed down, if any.
    pub fn extension<T: Send + Sync + 'static>(&self) -> Option<&T> {
        self.extensions.get()
    }

    /// Sets who the call is for.
    pub fn with_principal(mut self, principal: Principal) -> Self {
        self.principal = principal;
        self
    }

    /// Sets the cancel token.
    pub fn with_cancel(mut self, cancel: CancelToken) -> Self {
        self.cancel = cancel;
        self
    }
}

impl Default for ToolContext {
    fn default() -> Self {
        Self::new("call")
    }
}

/// What a tool returned.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolOutput {
    /// The result.
    pub value: Value,
}

impl ToolOutput {
    /// A text result.
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            value: Value::String(text.into()),
        }
    }

    /// A JSON result.
    pub fn json(value: Value) -> Self {
        Self { value }
    }

    /// The form shown to a model: text as is, anything else as compact JSON.
    pub fn to_model_text(&self) -> String {
        match &self.value {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_delays_grow_and_cap() {
        let p = RetryPolicy {
            max_attempts: 5,
            base_delay_ms: 100,
            max_delay_ms: 450,
        };
        let d: Vec<u64> = (1..=5).map(|a| p.delay(a).as_millis() as u64).collect();
        assert_eq!(d, [100, 200, 400, 450, 450]);
        assert_eq!(RetryPolicy::none().delay(1), Duration::ZERO);
        assert_eq!(
            RetryPolicy::exponential(0, Duration::from_millis(5)).max_attempts,
            1
        );
    }

    #[test]
    fn principals_and_permissions() {
        let required = vec!["files:read".to_owned(), "net".to_owned()];
        assert_eq!(
            Principal::anonymous().missing(&required),
            Some("files:read")
        );
        assert_eq!(
            Principal::anonymous()
                .grant("files:read")
                .missing(&required),
            Some("net")
        );
        assert_eq!(
            Principal::anonymous()
                .grant("files:read")
                .grant("net")
                .missing(&required),
            None
        );
        assert_eq!(Principal::superuser().missing(&required), None);
        assert_eq!(Principal::anonymous().missing(&[]), None);
    }

    #[test]
    fn tool_names_must_suit_every_provider() {
        for ok in ["search", "get_weather", "kb-search", "A1"] {
            assert!(ToolSpec::validate_name(ok), "{ok}");
        }
        for bad in [
            "",
            "has space",
            "dots.not.ok",
            "x".repeat(65).as_str(),
            "emoji\u{1f600}",
        ] {
            assert!(!ToolSpec::validate_name(bad), "{bad}");
        }
    }

    #[test]
    fn outputs_render_for_models() {
        assert_eq!(ToolOutput::text("hi").to_model_text(), "hi");
        assert_eq!(
            ToolOutput::json(serde_json::json!({"a": 1})).to_model_text(),
            "{\"a\":1}"
        );
        assert!(Risk::Dangerous > Risk::Sensitive && Risk::Sensitive > Risk::Safe);
    }
}
