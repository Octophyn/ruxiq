use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::json;

use super::{Query, Retriever};
use crate::chunkstore::ChunkStore;
use crate::error::Result;
use crate::model::Hit;

/// Searches small chunks, then returns the larger parent each one belongs to.
///
/// Several matching children of one parent become a single hit scored by the
/// best child, so a section is not repeated. A child without a parent, or whose
/// parent is missing from the store, is returned as it is. The matched child's
/// text is kept in the returned chunk's `matched_text` metadata.
pub struct ParentRetriever {
    inner: Arc<dyn Retriever>,
    parents: Arc<dyn ChunkStore>,
    candidate_multiplier: usize,
}

impl ParentRetriever {
    /// Searches `inner` and returns the parents of its hits from `parents`.
    pub fn new(inner: Arc<dyn Retriever>, parents: Arc<dyn ChunkStore>) -> Self {
        Self {
            inner,
            parents,
            candidate_multiplier: 3,
        }
    }

    /// Children fetched per requested parent (default 3), since several children collapse into one parent.
    pub fn candidate_multiplier(mut self, n: usize) -> Self {
        self.candidate_multiplier = n.max(1);
        self
    }
}

#[async_trait]
impl Retriever for ParentRetriever {
    fn name(&self) -> &str {
        "parent"
    }

    async fn retrieve(&self, query: &Query) -> Result<Vec<Hit>> {
        let mut child_query = query.clone();
        child_query.top_k = query.top_k.saturating_mul(self.candidate_multiplier);
        let children = self.inner.retrieve(&child_query).await?;

        let ids: Vec<String> = children
            .iter()
            .filter_map(|h| h.chunk.parent_id.clone())
            .collect();
        let fetched = self.parents.get_many(&ids).await?;
        let by_id: HashMap<&String, _> = ids
            .iter()
            .zip(fetched)
            .filter_map(|(id, c)| Some((id, c?)))
            .collect();

        let mut out: Vec<Hit> = Vec::new();
        let mut index_of: HashMap<String, usize> = HashMap::new();
        for child in children {
            let resolved = child.chunk.parent_id.as_ref().and_then(|id| by_id.get(id));
            let (chunk, key) = match resolved {
                Some(parent) => {
                    let mut chunk = (*parent).clone();
                    chunk
                        .metadata
                        .insert("matched_text".into(), json!(child.chunk.text));
                    (chunk, parent.id.clone())
                }
                None => (child.chunk.clone(), child.chunk.id.clone()),
            };
            // children arrive best first, so the first sighting carries the best score
            if index_of.contains_key(&key) {
                continue;
            }
            index_of.insert(key, out.len());
            out.push(Hit {
                chunk,
                score: child.score,
                retriever: self.name().to_owned(),
                rank: 0,
            });
        }
        out.retain(|h| query.min_score.is_none_or(|min| h.score >= min));
        out.truncate(query.top_k);
        for (i, hit) in out.iter_mut().enumerate() {
            hit.rank = i + 1;
        }
        Ok(out)
    }
}
