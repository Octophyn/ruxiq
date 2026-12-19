mod hybrid;
mod keyword;
mod parent;
mod vector;

pub(crate) use hybrid::fuse;
pub use hybrid::{Fusion, HybridRetriever};
pub use keyword::KeywordRetriever;
pub use parent::ParentRetriever;
pub use vector::VectorRetriever;

use async_trait::async_trait;
use ruxiq_models::prompt::Message;

use crate::security::AccessContext;

use crate::error::Result;
use crate::filter::Filter;
use crate::model::Hit;

/// What to search for.
#[derive(Debug, Clone)]
pub struct Query {
    /// The question.
    pub text: String,
    /// Most hits returned (default 5).
    pub top_k: usize,
    /// Only chunks whose metadata passes.
    pub filter: Option<Filter>,
    /// Drop hits scoring below this.
    pub min_score: Option<f32>,
    /// Earlier turns of the conversation, oldest first. Plain retrievers ignore
    /// it; query rewriters use it to resolve references like "and its price?".
    pub history: Vec<Message>,
    /// Who is asking. Required by [`SecureRetriever`](crate::SecureRetriever), which
    /// restricts results to that tenant's chunks the caller may read.
    pub access: Option<AccessContext>,
}

impl Query {
    /// Up to 5 hits for `text`.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            top_k: 5,
            filter: None,
            min_score: None,
            history: vec![],
            access: None,
        }
    }

    /// Asks as this caller.
    pub fn access(mut self, access: AccessContext) -> Self {
        self.access = Some(access);
        self
    }

    /// Sets the conversation so far.
    pub fn history(mut self, history: Vec<Message>) -> Self {
        self.history = history;
        self
    }

    /// Most hits returned.
    pub fn top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    /// Only chunks whose metadata passes.
    pub fn filter(mut self, filter: Filter) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Drops hits scoring below this.
    pub fn min_score(mut self, min_score: f32) -> Self {
        self.min_score = Some(min_score);
        self
    }
}

/// Finds chunks relevant to a query. Hits come back best first, ranked from 1.
///
/// Implementors must guarantee that `retrieve` returns at most `query.top_k` hits, honours `query.filter` and
/// `query.min_score`, sets each hit's `rank` to its 1-based position and `retriever` to [`name`](Self::name).
/// Hybrid fusion relies on the order (and, for weighted fusion, the scores). No method has a default.
///
/// Check an implementation with `ruxiq_testkit::conformance::retriever`.
#[async_trait]
pub trait Retriever: Send + Sync {
    /// Names the retriever in hits.
    fn name(&self) -> &str;

    /// The best hits for `query`.
    async fn retrieve(&self, query: &Query) -> Result<Vec<Hit>>;
}
