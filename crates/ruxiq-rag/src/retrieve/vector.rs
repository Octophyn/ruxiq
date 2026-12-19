use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use ruxiq_models::embedding::EmbeddingModel;

use super::{Query, Retriever};
use crate::error::{RagError, Result};
use crate::model::Hit;
use crate::store::VectorStore;

/// Embeds the query and runs nearest-neighbour search.
///
/// Before its first search it checks that the store was indexed with the same
/// embedding model: a model of the same vector size would otherwise return
/// confident nonsense, since its vectors mean something else. A mismatch is a
/// [`RagError::ModelMismatch`]; the check is repeated until the store records a
/// model, then not again.
pub struct VectorRetriever {
    embedder: Arc<dyn EmbeddingModel>,
    store: Arc<dyn VectorStore>,
    verified: AtomicBool,
}

impl VectorRetriever {
    /// Searches `store` with queries embedded by `embedder`.
    pub fn new(embedder: Arc<dyn EmbeddingModel>, store: Arc<dyn VectorStore>) -> Self {
        Self {
            embedder,
            store,
            verified: AtomicBool::new(false),
        }
    }

    async fn verify_model(&self) -> Result<()> {
        if self.verified.load(Ordering::Acquire) {
            return Ok(());
        }
        let info = self.store.info().await?;
        if let Some(stored) = info.embedding_model {
            if stored != self.embedder.model() {
                return Err(RagError::ModelMismatch {
                    expected: stored,
                    actual: self.embedder.model().to_owned(),
                });
            }
            self.verified.store(true, Ordering::Release);
        }
        Ok(())
    }
}

#[async_trait]
impl Retriever for VectorRetriever {
    fn name(&self) -> &str {
        "vector"
    }

    async fn retrieve(&self, query: &Query) -> Result<Vec<Hit>> {
        if query.text.trim().is_empty() {
            return Err(RagError::InvalidInput("query text is empty".into()));
        }
        self.verify_model().await?;
        let vector = self.embedder.embed_query(&query.text).await?;
        let scored = self
            .store
            .search(&vector, query.top_k, query.filter.as_ref())
            .await?;
        Ok(scored
            .into_iter()
            .filter(|s| query.min_score.is_none_or(|min| s.score >= min))
            .enumerate()
            .map(|(i, s)| Hit {
                chunk: s.chunk,
                score: s.score,
                retriever: self.name().to_owned(),
                rank: i + 1,
            })
            .collect())
    }
}
