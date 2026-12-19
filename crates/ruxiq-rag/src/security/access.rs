use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::error::{RagError, Result};
use crate::filter::Filter;
use crate::model::{Hit, Metadata};
use crate::retrieve::{Query, Retriever};

/// Metadata key holding the owning tenant of a chunk.
pub const TENANT_KEY: &str = "tenant";
/// Metadata key holding the principals allowed to read a chunk.
pub const ACL_KEY: &str = "acl";
/// ACL entry meaning "everyone in the tenant".
pub const PUBLIC: &str = "*";

/// Who is asking: a tenant plus the identities (user id, groups, roles) they act as.
///
/// Chunks carry a `tenant` and an `acl` list; a chunk is visible when the
/// tenant matches and the ACL contains `*` or one of the principals.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AccessContext {
    /// The tenant.
    pub tenant: String,
    /// The user id, groups and roles the caller acts as.
    pub principals: Vec<String>,
}

impl AccessContext {
    /// A caller in `tenant` who can see only public chunks.
    pub fn new(tenant: impl Into<String>) -> Self {
        Self {
            tenant: tenant.into(),
            principals: vec![],
        }
    }

    /// Adds a user id, group or role. Blank values and `*` are ignored.
    pub fn principal(mut self, principal: impl Into<String>) -> Self {
        let p = principal.into();
        let p = p.trim();
        if !p.is_empty() && p != PUBLIC && !self.principals.iter().any(|x| x == p) {
            self.principals.push(p.to_owned());
        }
        self
    }

    /// The condition a chunk's metadata must satisfy, for pushing into a store.
    pub fn filter(&self) -> Filter {
        let mut allowed: Vec<Value> = self.principals.iter().map(|p| json!(p)).collect();
        allowed.push(json!(PUBLIC));
        Filter::eq(TENANT_KEY, self.tenant.as_str()).and(Filter::In(ACL_KEY.into(), allowed))
    }

    /// Whether `metadata` may be read by this context. Chunks without a tenant
    /// or with a malformed ACL are never readable (fail closed).
    pub fn permits(&self, metadata: &Metadata) -> bool {
        !self.tenant.is_empty()
            && metadata.get(TENANT_KEY).and_then(Value::as_str) == Some(self.tenant.as_str())
            && metadata
                .get(ACL_KEY)
                .and_then(Value::as_array)
                .is_some_and(|acl| {
                    acl.iter()
                        .filter_map(Value::as_str)
                        .any(|p| p == PUBLIC || self.principals.iter().any(|x| x == p))
                })
    }

    /// Stable text identifying this context, for keying caches by who is asking.
    pub fn cache_key(&self) -> String {
        let mut principals = self.principals.clone();
        principals.sort();
        format!("{}\u{1f}{}", self.tenant, principals.join("\u{1e}"))
    }
}

/// Enforces access control on any retriever.
///
/// Two layers: the tenant/ACL condition is pushed into the query so stores
/// never return other tenants' chunks, and every returned hit is re-checked
/// against it, so a stage that ignores filters (a graph, a SQL retriever, a
/// bug) cannot leak. Hits without tenant metadata are dropped, and a query
/// without an [`AccessContext`] is refused. Keep this as the outermost stage.
pub struct SecureRetriever {
    inner: Arc<dyn Retriever>,
    denied: AtomicU64,
}

impl SecureRetriever {
    /// Restricts the hits of `inner` to what the query's caller may see.
    pub fn new(inner: Arc<dyn Retriever>) -> Self {
        Self {
            inner,
            denied: AtomicU64::new(0),
        }
    }

    /// Hits dropped by the post-check since creation. Non-zero means some stage
    /// returned something the pushed-down filter should have excluded.
    pub fn denied(&self) -> u64 {
        self.denied.load(Ordering::Relaxed)
    }
}

#[async_trait]
impl Retriever for SecureRetriever {
    fn name(&self) -> &str {
        "secure"
    }

    async fn retrieve(&self, query: &Query) -> Result<Vec<Hit>> {
        let ctx = query
            .access
            .as_ref()
            .filter(|c| !c.tenant.trim().is_empty())
            .ok_or_else(|| {
                RagError::AccessDenied(
                    "this knowledge base requires an access context (tenant) on every query".into(),
                )
            })?;
        let mut guarded = query.clone();
        guarded.filter = Some(match &query.filter {
            Some(f) => ctx.filter().and(f.clone()),
            None => ctx.filter(),
        });

        let hits = self.inner.retrieve(&guarded).await?;
        let before = hits.len();
        let mut allowed: Vec<Hit> = hits
            .into_iter()
            .filter(|h| ctx.permits(&h.chunk.metadata))
            .collect();
        let dropped = (before - allowed.len()) as u64;
        if dropped > 0 {
            self.denied.fetch_add(dropped, Ordering::Relaxed);
            tracing::warn!(target: "ruxiq_rag::security", dropped, tenant = %ctx.tenant, "retriever returned chunks outside the caller's access; dropped");
        }
        allowed.truncate(query.top_k);
        for (i, hit) in allowed.iter_mut().enumerate() {
            hit.rank = i + 1;
        }
        Ok(allowed)
    }
}
