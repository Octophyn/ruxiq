use std::sync::Arc;

use async_trait::async_trait;

use super::{Query, Retriever};
use crate::error::{RagError, Result};
use crate::keyword::KeywordIndex;
use crate::model::Hit;

/// Lexical retrieval (BM25) over a [`KeywordIndex`].
pub struct KeywordRetriever {
    index: Arc<dyn KeywordIndex>,
}

impl KeywordRetriever {
    /// Searches `index`.
    pub fn new(index: Arc<dyn KeywordIndex>) -> Self {
        Self { index }
    }
}

#[async_trait]
impl Retriever for KeywordRetriever {
    fn name(&self) -> &str {
        "keyword"
    }

    async fn retrieve(&self, query: &Query) -> Result<Vec<Hit>> {
        if query.text.trim().is_empty() {
            return Err(RagError::InvalidInput("query text is empty".into()));
        }
        let scored = self
            .index
            .search(&query.text, query.top_k, query.filter.as_ref())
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
