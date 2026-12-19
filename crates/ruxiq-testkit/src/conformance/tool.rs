//! The tool suite (feature `tools`): `conformance::tool(Arc::new(MyTool::new()), ToolOptions::new().example(..)).await`.
//!
//! It checks that a [`Tool`] can be registered and offered to every model provider, that its schema really guards it
//! (schema-invalid arguments are refused by the [`ToolRegistry`] before the tool runs), that valid example calls
//! succeed, that it stops when cancelled (if it says it does) and that its health probe answers promptly.
//! Failures panic with the scenario named in brackets.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_tools::{
    CancelToken, Health, SchemaValidator, Tool, ToolContext, ToolError, ToolOutput, ToolRegistry,
    ToolSpec,
};
use serde_json::{Map, Value, json};

/// Inputs and limits for the [`tool`] suite.
///
/// ```ignore
/// let opts = ToolOptions::new()
///     .example(json!({"city": "Paris"}))          // must succeed
///     .invalid(json!({"city": ""}))               // must be refused by the schema
///     .cancellable(json!({"city": "slow-city"})); // keeps the tool busy; it must stop when cancelled
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ToolOptions {
    /// Valid arguments; each must pass the schema and run successfully through a registry.
    pub examples: Vec<Value>,
    /// Arguments the schema must reject, on top of the ones the suite derives from the schema itself.
    pub invalid: Vec<Value>,
    /// Arguments that keep the tool busy for well over a second. If set, the tool claims to honour
    /// [`ToolContext::cancel`]: called directly and cancelled mid-call, it must return [`ToolError::Cancelled`]
    /// within `cancel_within`.
    pub cancellable: Option<Value>,
    /// How soon a cancelled call must return.
    pub cancel_within: Duration,
    /// Upper bound for `health()` (the registry's default health-check timeout is 5 s).
    pub health_within: Duration,
    /// Upper bound for each example call.
    pub call_within: Duration,
}

impl ToolOptions {
    /// No examples; 1 s to honour cancellation, 5 s for `health()`, 30 s per example call.
    pub fn new() -> Self {
        Self {
            examples: vec![],
            invalid: vec![],
            cancellable: None,
            cancel_within: Duration::from_secs(1),
            health_within: Duration::from_secs(5),
            call_within: Duration::from_secs(30),
        }
    }

    /// Adds valid arguments that must succeed.
    pub fn example(mut self, input: Value) -> Self {
        self.examples.push(input);
        self
    }

    /// Adds arguments the schema must reject.
    pub fn invalid(mut self, input: Value) -> Self {
        self.invalid.push(input);
        self
    }

    /// Claims cancellation support, with arguments that keep the tool busy.
    pub fn cancellable(mut self, input: Value) -> Self {
        self.cancellable = Some(input);
        self
    }

    /// How soon a cancelled call must return.
    pub fn cancel_within(mut self, limit: Duration) -> Self {
        self.cancel_within = limit;
        self
    }

    /// Upper bound for `health()`.
    pub fn health_within(mut self, limit: Duration) -> Self {
        self.health_within = limit;
        self
    }

    /// Upper bound for each example call.
    pub fn call_within(mut self, limit: Duration) -> Self {
        self.call_within = limit;
        self
    }
}

impl Default for ToolOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Counts the calls that reach the tool under test.
struct Probe {
    inner: Arc<dyn Tool>,
    calls: AtomicUsize,
}

#[async_trait]
impl Tool for Probe {
    fn spec(&self) -> &ToolSpec {
        self.inner.spec()
    }

    async fn call(&self, ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.call(ctx, input).await
    }

    async fn health(&self) -> Health {
        self.inner.health().await
    }
}

/// How long the cancellation scenario lets the tool run before cancelling it.
const CANCEL_AFTER: Duration = Duration::from_millis(50);

/// Checks a [`Tool`] against the contract the registry and agents rely on.
///
/// ```ignore
/// #[tokio::test]
/// async fn my_tool_conforms() {
///     let tool = Arc::new(MyTool::new());
///     ruxiq_testkit::conformance::tool(tool, ToolOptions::new().example(json!({"query": "rust"}))).await;
/// }
/// ```
///
/// Scenarios: the name is usable by every provider ([`ToolSpec::validate_name`]); the description is not blank; the
/// argument schema is a valid JSON Schema for an object (and the output schema, if any, is valid); the tool registers;
/// each example passes the schema and succeeds through a [`ToolRegistry`] within `call_within`; schema-invalid
/// arguments (derived from the schema — non-objects, missing required fields, wrong field types, unknown fields when
/// `additionalProperties` is false — plus your own) give [`ToolError::InvalidInput`] without reaching the tool; with
/// `cancellable`, a direct call cancelled mid-way returns [`ToolError::Cancelled`] within `cancel_within`; `health()`
/// answers within `health_within`; with several examples, they also succeed when run concurrently; the spec does not
/// change across calls.
pub async fn tool(subject: Arc<dyn Tool>, options: ToolOptions) {
    let spec = subject.spec().clone();
    let name = spec.name.clone();
    assert!(
        ToolSpec::validate_name(&name),
        "[spec] `{name}` is a name every provider accepts (1-64 letters, digits, `_` or `-`)"
    );
    assert!(
        !spec.description.trim().is_empty(),
        "[spec] the description is not blank: models choose tools by it"
    );
    assert!(
        spec.input_schema.is_object() && spec.input_schema.get("type") == Some(&json!("object")),
        "[spec] the argument schema describes an object (providers pass arguments as one): {}",
        spec.input_schema
    );
    let validator = SchemaValidator::new(&spec.input_schema)
        .unwrap_or_else(|e| panic!("[spec] the argument schema is valid JSON Schema: {e}"));
    if let Some(out) = &spec.output_schema {
        SchemaValidator::new(out)
            .unwrap_or_else(|e| panic!("[spec] the output schema is valid JSON Schema: {e}"));
    }
    assert!(
        spec.max_output_bytes > 0,
        "[spec] max_output_bytes leaves room for a result"
    );

    let probe = Arc::new(Probe {
        inner: subject.clone(),
        calls: AtomicUsize::new(0),
    });
    let registry = ToolRegistry::new();
    registry
        .register(probe.clone())
        .unwrap_or_else(|e| panic!("[register] the tool registers: {e}"));
    let ctx = ToolContext::new("conformance");

    for (i, input) in options.examples.iter().enumerate() {
        if let Err(e) = validator.check(input) {
            panic!("[example] example {i} is valid for the schema: {e}");
        }
        let before = probe.calls.load(Ordering::SeqCst);
        let run = tokio::time::timeout(
            options.call_within,
            registry.execute(&name, input.clone(), &ctx),
        )
        .await
        .unwrap_or_else(|_| {
            panic!(
                "[example] example {i} finishes within {:?}",
                options.call_within
            )
        });
        if let Err(e) = run {
            panic!("[example] example {i} ({input}) succeeds: {e}");
        }
        assert!(
            probe.calls.load(Ordering::SeqCst) > before,
            "[example] the call reached the tool"
        );
    }

    if options.examples.len() > 1 {
        let all = futures_util::future::join_all(
            options
                .examples
                .iter()
                .map(|input| registry.execute(&name, input.clone(), &ctx)),
        );
        let results = tokio::time::timeout(options.call_within, all)
            .await
            .unwrap_or_else(|_| {
                panic!(
                    "[concurrent] the examples run together within {:?}",
                    options.call_within
                )
            });
        for (i, r) in results.into_iter().enumerate() {
            if let Err(e) = r {
                panic!("[concurrent] example {i} succeeds alongside the others: {e}");
            }
        }
    }

    for (i, input) in options.invalid.iter().enumerate() {
        assert!(
            validator.check(input).is_err(),
            "[invalid] your invalid sample {i} ({input}) is rejected by the schema"
        );
    }
    let mut invalid = derived_invalid(&spec.input_schema, options.examples.first());
    invalid.retain(|v| validator.check(v).is_err());
    invalid.extend(options.invalid.iter().cloned());
    for input in invalid {
        let before = probe.calls.load(Ordering::SeqCst);
        let r = registry.execute(&name, input.clone(), &ctx).await;
        assert!(
            matches!(r, Err(ToolError::InvalidInput(_))),
            "[invalid] schema-invalid arguments {input} give InvalidInput, got {r:?}"
        );
        assert_eq!(
            probe.calls.load(Ordering::SeqCst),
            before,
            "[invalid] schema-invalid arguments {input} never reach the tool"
        );
    }

    if let Some(input) = &options.cancellable {
        if let Err(e) = validator.check(input) {
            panic!("[cancel] the cancellable input is valid for the schema: {e}");
        }
        let token = CancelToken::new();
        let ctx = ToolContext::new("conformance-cancel").with_cancel(token.clone());
        let canceller = async {
            tokio::time::sleep(CANCEL_AFTER).await;
            token.cancel();
        };
        let (r, ()) = tokio::time::timeout(CANCEL_AFTER + options.cancel_within, async {
            tokio::join!(subject.call(&ctx, input.clone()), canceller)
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "[cancel] a cancelled call returns within {:?}",
                options.cancel_within
            )
        });
        assert!(
            matches!(r, Err(ToolError::Cancelled)),
            "[cancel] a call cancelled mid-way returns Cancelled (is the input slow enough?), got {r:?}"
        );
    }

    assert_eq!(
        subject.spec(),
        &spec,
        "[spec] the spec stays the same for the tool's lifetime"
    );
    tokio::time::timeout(options.health_within, subject.health())
        .await
        .unwrap_or_else(|_| {
            panic!(
                "[health] health() answers within {:?}",
                options.health_within
            )
        });
}

/// Arguments the schema should reject: non-objects, a missing required field, wrong field types and an unknown field.
/// Built on `example` (when given) so only one thing is wrong at a time.
fn derived_invalid(schema: &Value, example: Option<&Value>) -> Vec<Value> {
    let mut out = vec![json!("not an object"), json!(42), json!(null), json!([])];
    let base: Map<String, Value> = example
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let required: Vec<&str> = schema
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    for key in &required {
        let mut v = base.clone();
        v.remove(*key);
        out.push(Value::Object(v));
    }
    for (key, prop) in schema
        .get("properties")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
    {
        let wrong = match prop.get("type").and_then(Value::as_str) {
            Some("string") => json!(12345),
            Some("integer" | "number" | "boolean" | "array" | "object") => {
                json!("a string where it should not be")
            }
            _ => continue,
        };
        let mut v = base.clone();
        v.insert(key.clone(), wrong);
        out.push(Value::Object(v));
    }
    if schema.get("additionalProperties") == Some(&json!(false)) {
        let mut v = base;
        v.insert("__conformance_unknown_field".into(), json!(true));
        out.push(Value::Object(v));
    }
    out
}
