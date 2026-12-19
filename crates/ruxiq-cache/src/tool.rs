use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_tools::{Health, Tool, ToolContext, ToolError, ToolOutput, ToolSpec};
use serde_json::Value;

use crate::cache::{Cache, Flight};
use crate::key::{Scope, canonical, key};

/// Who may share a cached tool result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Share {
    /// Everyone (public data).
    Everyone,
    /// Callers in the same tenant.
    Tenant,
    /// Only the same user.
    User,
}

/// Remembers the results of a tool, so repeating a call costs nothing.
///
/// Only wrap tools whose result depends on their arguments alone: read-only lookups, searches,
/// idempotent fetches. Wrapping a tool that is not marked read-only or idempotent is refused unless
/// you say `force`. Failures are never cached, and the cache is scoped by who is asking (per user unless you widen it)
/// (see [`Share`]), so one user's results are not served to another by accident.
pub struct CachedTool {
    inner: Arc<dyn Tool>,
    cache: Arc<dyn Cache>,
    flight: Flight,
    ttl: Option<Duration>,
    share: Share,
    version: Option<String>,
}

impl CachedTool {
    /// Caches the results of `inner` for `ttl`. Refused for tools that are neither read-only nor idempotent.
    pub fn new(
        inner: Arc<dyn Tool>,
        cache: Arc<dyn Cache>,
        ttl: Duration,
    ) -> Result<Self, ToolError> {
        let spec = inner.spec();
        if !spec.read_only && !spec.idempotent {
            return Err(ToolError::InvalidDefinition(format!(
                "`{}` is neither read-only nor idempotent, so its results should not be cached; use `force` to cache it anyway",
                spec.name
            )));
        }
        Ok(Self::build(inner, cache, ttl))
    }

    /// Caches a tool even if it is not marked safe to cache. You are responsible for it being so.
    pub fn force(inner: Arc<dyn Tool>, cache: Arc<dyn Cache>, ttl: Duration) -> Self {
        Self::build(inner, cache, ttl)
    }

    fn build(inner: Arc<dyn Tool>, cache: Arc<dyn Cache>, ttl: Duration) -> Self {
        Self {
            inner,
            cache,
            flight: Flight::new(),
            ttl: Some(ttl),
            share: Share::User,
            version: None,
        }
    }

    /// Who results may be shared with (default: [`Share::User`]).
    pub fn share(mut self, share: Share) -> Self {
        self.share = share;
        self
    }

    /// Changing this retires all earlier entries (use when the data behind the tool changes).
    pub fn version(mut self, v: impl Into<String>) -> Self {
        self.version = Some(v.into());
        self
    }

    fn scope(&self, ctx: &ToolContext) -> Scope {
        let mut s = Scope::global();
        if self.share != Share::Everyone {
            // callers with no tenant share one anonymous scope
            s = s.tenant(
                ctx.principal
                    .tenant
                    .clone()
                    .unwrap_or_else(|| "none".into()),
            );
        }
        if self.share == Share::User {
            s = s.user(
                ctx.principal
                    .subject
                    .clone()
                    .unwrap_or_else(|| "anonymous".into()),
            );
        }
        if let Some(v) = &self.version {
            s = s.version(v.clone());
        }
        s
    }
}

#[async_trait]
impl Tool for CachedTool {
    fn spec(&self) -> &ToolSpec {
        self.inner.spec()
    }

    async fn call(&self, ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        let spec = self.inner.spec();
        let k = key(
            &format!("tool:{}", spec.name),
            &self.scope(ctx),
            &[&spec.version, &canonical(&input)],
        );
        let (value, _) = self
            .flight
            .get_or_compute(self.cache.as_ref(), &k, self.ttl, || async {
                self.inner.call(ctx, input).await.map(|o| o.value)
            })
            .await?;
        Ok(ToolOutput::json(value))
    }

    async fn health(&self) -> Health {
        self.inner.health().await
    }
}
