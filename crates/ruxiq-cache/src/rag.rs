use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_rag::model::Hit;
use ruxiq_rag::{Query, Result, Retriever};

use crate::cache::{Cache, Flight};
use crate::key::{Scope, key};

/// A retriever with a result cache in front. The key covers the query text, `top_k`, filter, minimum
/// score and — importantly — the caller's access context, so one user's results are never served to
/// another. Call [`invalidate`](Self::invalidate) after ingesting or deleting documents.
pub struct CachedRetriever {
    inner: Arc<dyn Retriever>,
    cache: Arc<dyn Cache>,
    flight: Flight,
    scope: Scope,
    ttl: Duration,
    name: String,
}

impl CachedRetriever {
    /// Caches `inner`'s results in `cache` for `ttl`, shared globally until `scope` says otherwise.
    pub fn new(inner: Arc<dyn Retriever>, cache: Arc<dyn Cache>, ttl: Duration) -> Self {
        let name = format!("cached({})", inner.name());
        Self {
            inner,
            cache,
            flight: Flight::new(),
            scope: Scope::global(),
            ttl,
            name,
        }
    }

    /// Who results may be shared with (default: everyone). Narrow it when documents are not visible to all callers.
    pub fn scope(mut self, scope: Scope) -> Self {
        self.scope = scope;
        self
    }

    /// Forgets every cached result of this retriever.
    pub async fn invalidate(&self) -> usize {
        self.cache
            .invalidate_prefix(&format!("rag:{}/{}/", self.inner.name(), self.scope.path()))
            .await
    }
}

#[async_trait]
impl Retriever for CachedRetriever {
    fn name(&self) -> &str {
        &self.name
    }

    async fn retrieve(&self, query: &Query) -> Result<Vec<Hit>> {
        let history: Vec<String> = query
            .history
            .iter()
            .map(|m| format!("{:?}:{}", m.role, m.content))
            .collect();
        let k = key(
            &format!("rag:{}", self.inner.name()),
            &self.scope,
            &[
                &query.text,
                &query.top_k.to_string(),
                &format!("{:?}", query.filter),
                &format!("{:?}", query.min_score),
                &format!("{:?}", query.access),
                &history.join("\u{1f}"),
            ],
        );
        let (value, _) = self
            .flight
            .get_or_compute(self.cache.as_ref(), &k, Some(self.ttl), || async {
                let hits = self.inner.retrieve(query).await?;
                Ok::<_, ruxiq_rag::RagError>(serde_json::to_value(hits).unwrap_or_default())
            })
            .await?;
        serde_json::from_value(value).map_err(|e| {
            ruxiq_rag::RagError::InvalidInput(format!("a cached result could not be read: {e}"))
        })
    }
}
