use std::future::Future;
use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::future::BoxFuture;
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::error::ToolError;
use crate::spec::{RateLimit, RetryPolicy, Risk, ToolContext, ToolOutput, ToolSpec};

/// Result of a tool health probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Health {
    /// Working.
    Healthy,
    /// Working, but impaired (slow, partial).
    Degraded(String),
    /// Not working.
    Unhealthy(String),
}

impl Health {
    /// Whether the tool can be used (healthy or degraded).
    pub fn is_usable(&self) -> bool {
        !matches!(self, Health::Unhealthy(_))
    }
}

/// Something an agent can invoke.
///
/// Implement it for tools with their own state or protocol (an MCP bridge, a
/// database pool). For plain async functions use [`FnTool`].
///
/// Implementors must guarantee:
/// - `spec` returns the same spec for the tool's lifetime; set `idempotent` only if repeating a call is safe, since
///   the registry then retries retryable failures.
/// - Failures are reported as the fitting [`ToolError`]: `InvalidInput` for bad arguments, `Denied` for refused
///   access, `RateLimited` with a wait, and `Failed` with `retryable` set honestly ([`ToolError::transient`]);
///   the agent's recovery policy classifies failures by variant.
/// - Long work watches `ctx.cancel`; the registry also drops the call on cancellation or timeout, so nothing may
///   depend on `call` running to completion. A panic is caught and reported as a failure, but should not happen.
/// - Calls may run concurrently.
///
/// `health` defaults to [`Health::Healthy`]; override it with a cheap probe (it is subject to a timeout).
///
/// Check an implementation with `ruxiq_testkit::conformance::tool`.
#[async_trait]
pub trait Tool: Send + Sync {
    /// What the tool is and the policies that apply.
    fn spec(&self) -> &ToolSpec;

    /// Runs the tool. By the time this is called the registry has already
    /// checked permissions and validated `input` against the spec's schema.
    async fn call(&self, ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError>;

    /// A cheap probe of whether the tool can currently work.
    async fn health(&self) -> Health {
        Health::Healthy
    }
}

/// Arguments type for tools that take none.
#[derive(Debug, Clone, Copy, Default, serde::Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NoArgs {}

/// The JSON Schema of `T` as a plain object schema, without schemars' metadata.
pub fn schema_of<T: JsonSchema>() -> Value {
    let mut schema = serde_json::to_value(schemars::schema_for!(T))
        .unwrap_or_else(|_| serde_json::json!({"type": "object"}));
    if let Some(obj) = schema.as_object_mut() {
        obj.remove("$schema");
        obj.remove("title");
    }
    schema
}

type Handler<I, O> =
    Arc<dyn Fn(ToolContext, I) -> BoxFuture<'static, Result<O, ToolError>> + Send + Sync>;

/// A tool made from an async function with typed arguments and result.
///
/// The argument schema is generated from the argument type, so it can never
/// drift from what the function actually accepts.
///
/// ```ignore
/// #[derive(Deserialize, JsonSchema)]
/// struct Add { a: f64, b: f64 }
///
/// let add = FnTool::new("add", "Adds two numbers", |args: Add| async move { Ok(args.a + args.b) })
///     .read_only()
///     .idempotent();
/// ```
pub struct FnTool<I, O> {
    spec: ToolSpec,
    handler: Handler<I, O>,
    _types: PhantomData<fn(I) -> O>,
}

impl<I, O> FnTool<I, O>
where
    I: DeserializeOwned + JsonSchema + Send + 'static,
    O: Serialize + Send + 'static,
{
    /// A tool whose function takes just the arguments.
    pub fn new<F, Fut>(name: impl Into<String>, description: impl Into<String>, f: F) -> Self
    where
        F: Fn(I) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<O, ToolError>> + Send + 'static,
    {
        Self::with_context(name, description, move |_ctx, input| f(input))
    }

    /// A tool whose function also receives the [`ToolContext`] (caller identity, cancellation).
    pub fn with_context<F, Fut>(
        name: impl Into<String>,
        description: impl Into<String>,
        f: F,
    ) -> Self
    where
        F: Fn(ToolContext, I) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<O, ToolError>> + Send + 'static,
    {
        let mut input_schema = schema_of::<I>();
        if input_schema.get("type").is_none() {
            input_schema = serde_json::json!({"type": "object", "properties": {}});
        }
        Self {
            spec: ToolSpec::new(name, description, input_schema),
            handler: Arc::new(move |ctx, input| Box::pin(f(ctx, input))),
            _types: PhantomData,
        }
    }

    /// Sets the version.
    pub fn version(mut self, version: impl Into<String>) -> Self {
        self.spec.version = version.into();
        self
    }

    /// Adds a tag.
    pub fn tag(mut self, tag: impl Into<String>) -> Self {
        self.spec.tags.push(tag.into());
        self
    }

    /// A permission callers must hold to use this tool.
    pub fn permission(mut self, permission: impl Into<String>) -> Self {
        self.spec.permissions.push(permission.into());
        self
    }

    /// Sets the risk.
    pub fn risk(mut self, risk: Risk) -> Self {
        self.spec.risk = risk;
        self
    }

    /// Does not change anything outside the process.
    pub fn read_only(mut self) -> Self {
        self.spec.read_only = true;
        self
    }

    /// The call starts work that finishes later; what it returns is an interim result. See
    /// [`ToolSpec::long_running`].
    pub fn long_running(mut self) -> Self {
        self.spec.long_running = true;
        self
    }

    /// Repeating a call is harmless, so failed calls may be retried.
    pub fn idempotent(mut self) -> Self {
        self.spec.idempotent = true;
        self
    }

    /// Longest a call may take.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.spec.timeout_ms = Some(timeout.as_millis() as u64);
        self
    }

    /// How failures are retried (only when idempotent).
    pub fn retry(mut self, policy: RetryPolicy) -> Self {
        self.spec.retry = policy;
        self
    }

    /// At most `per_second` calls, with bursts of `burst`.
    pub fn rate_limit(mut self, per_second: f64, burst: u32) -> Self {
        self.spec.rate_limit = Some(RateLimit {
            per_second,
            burst: burst.max(1),
        });
        self
    }

    /// Most calls at the same time.
    pub fn max_concurrency(mut self, n: usize) -> Self {
        self.spec.max_concurrency = Some(n.max(1));
        self
    }

    /// Cost units per call.
    pub fn cost(mut self, cost: f64) -> Self {
        self.spec.cost = cost.max(0.0);
        self
    }

    /// Longest output shown to the model.
    pub fn max_output_bytes(mut self, n: usize) -> Self {
        self.spec.max_output_bytes = n.max(64);
        self
    }

    /// Documents the result type by generating its schema.
    pub fn output_schema(mut self) -> Self
    where
        O: JsonSchema,
    {
        self.spec.output_schema = Some(schema_of::<O>());
        self
    }
}

#[async_trait]
impl<I, O> Tool for FnTool<I, O>
where
    I: DeserializeOwned + JsonSchema + Send + 'static,
    O: Serialize + Send + 'static,
{
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        let args: I =
            serde_json::from_value(input).map_err(|e| ToolError::InvalidInput(e.to_string()))?;
        let out = (self.handler)(ctx.clone(), args).await?;
        let value = serde_json::to_value(out)
            .map_err(|e| ToolError::failed(format!("result could not be serialised: {e}")))?;
        Ok(ToolOutput { value })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize, JsonSchema)]
    struct Add {
        /// First addend.
        a: f64,
        b: f64,
    }

    #[derive(Serialize, JsonSchema)]
    struct Sum {
        total: f64,
    }

    fn add_tool() -> FnTool<Add, Sum> {
        FnTool::new("add", "Adds two numbers", |args: Add| async move {
            Ok(Sum {
                total: args.a + args.b,
            })
        })
    }

    #[test]
    fn the_schema_comes_from_the_argument_type() {
        let tool = add_tool();
        let schema = &tool.spec().input_schema;
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["required"], serde_json::json!(["a", "b"]));
        assert_eq!(schema["properties"]["a"]["type"], "number");
        assert_eq!(
            schema["properties"]["a"]["description"], "First addend.",
            "doc comments become descriptions"
        );
        assert!(schema.get("$schema").is_none() && schema.get("title").is_none());
    }

    #[tokio::test]
    async fn typed_arguments_in_typed_results_out() {
        let out = add_tool()
            .call(
                &ToolContext::default(),
                serde_json::json!({"a": 1.5, "b": 2}),
            )
            .await
            .unwrap();
        assert_eq!(out.value, serde_json::json!({"total": 3.5}));
        let bad = add_tool()
            .call(&ToolContext::default(), serde_json::json!({"a": "x"}))
            .await;
        assert!(matches!(bad, Err(ToolError::InvalidInput(_))));
    }

    #[tokio::test]
    async fn the_handler_can_see_the_context_and_fail() {
        let t: FnTool<NoArgs, String> =
            FnTool::with_context("whoami", "Who is calling", |ctx, _| async move {
                ctx.principal
                    .subject
                    .clone()
                    .ok_or_else(|| ToolError::failed("anonymous"))
            });
        assert_eq!(t.spec().input_schema["type"], "object");
        let ctx = ToolContext::new("c1")
            .with_principal(crate::spec::Principal::anonymous().subject("ann"));
        assert_eq!(
            t.call(&ctx, serde_json::json!({})).await.unwrap().value,
            "ann"
        );
        assert_eq!(
            t.call(
                &ToolContext::default().with_principal(Default::default()),
                serde_json::json!({})
            )
            .await
            .unwrap_err(),
            ToolError::failed("anonymous")
        );
        assert!(
            matches!(
                t.call(&ctx, serde_json::json!({"x": 1})).await,
                Err(ToolError::InvalidInput(_))
            ),
            "NoArgs rejects stray arguments"
        );
    }

    #[test]
    fn builder_methods_fill_the_spec() {
        let t = add_tool()
            .version("2.1.0")
            .tag("math")
            .permission("calc")
            .risk(Risk::Sensitive)
            .read_only()
            .idempotent()
            .timeout(Duration::from_millis(250))
            .retry(RetryPolicy::exponential(3, Duration::from_millis(10)))
            .rate_limit(5.0, 2)
            .max_concurrency(4)
            .cost(0.5)
            .max_output_bytes(10)
            .output_schema();
        let s = t.spec();
        assert_eq!(
            (
                s.version.as_str(),
                s.tags.as_slice(),
                s.permissions.as_slice()
            ),
            ("2.1.0", &["math".to_owned()][..], &["calc".to_owned()][..])
        );
        assert_eq!(
            (
                s.risk,
                s.read_only,
                s.idempotent,
                s.timeout_ms,
                s.max_concurrency,
                s.cost
            ),
            (Risk::Sensitive, true, true, Some(250), Some(4), 0.5)
        );
        assert_eq!(s.retry.max_attempts, 3);
        assert_eq!(s.rate_limit.unwrap().burst, 2);
        assert_eq!(s.max_output_bytes, 64, "output caps have a sane floor");
        assert!(s.output_schema.as_ref().unwrap()["properties"]["total"].is_object());
    }
}
