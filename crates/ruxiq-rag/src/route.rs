//! Routing documents to separate collections, each with its own embedding
//! model and vector store, and searching across all of them.

use std::sync::Arc;

use futures_util::StreamExt;
use ruxiq_models::embedding::EmbeddingModel;

use crate::error::{RagError, Result};
use crate::ingest::{IngestFailure, IngestReport, Ingestor};
use crate::loader::Loader;
use crate::model::{Document, SourceKind};
use crate::retrieve::{HybridRetriever, Retriever, VectorRetriever};
use crate::store::VectorStore;

/// Decides whether a collection accepts a document.
#[derive(Clone)]
pub enum DocMatcher {
    /// Every document.
    Any,
    /// Mime type starts with this, e.g. `"text/"`.
    MimePrefix(String),
    /// File extension (from the `extension` metadata), lowercase without the dot.
    Extensions(Vec<String>),
    /// Documents of this source kind.
    Kind(SourceKind),
    /// Documents the function accepts.
    Custom(Arc<dyn Fn(&Document) -> bool + Send + Sync>),
}

impl DocMatcher {
    /// Documents with one of these extensions.
    pub fn extensions<I, S>(extensions: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        DocMatcher::Extensions(
            extensions
                .into_iter()
                .map(|e| e.into().to_lowercase())
                .collect(),
        )
    }

    /// Documents `f` accepts.
    pub fn custom(f: impl Fn(&Document) -> bool + Send + Sync + 'static) -> Self {
        DocMatcher::Custom(Arc::new(f))
    }

    /// Whether `doc` is accepted.
    pub fn matches(&self, doc: &Document) -> bool {
        match self {
            DocMatcher::Any => true,
            DocMatcher::MimePrefix(p) => doc.mime.starts_with(p.as_str()),
            DocMatcher::Extensions(list) => doc
                .metadata
                .get("extension")
                .and_then(|e| e.as_str())
                .is_some_and(|e| list.contains(&e.to_lowercase())),
            DocMatcher::Kind(kind) => doc.source.kind == *kind,
            DocMatcher::Custom(f) => f(doc),
        }
    }
}

/// One embedding space: an ingestion pipeline plus the matching retriever.
pub struct Collection {
    /// The collection's name.
    pub name: String,
    matcher: DocMatcher,
    ingestor: Ingestor,
    retriever: Arc<dyn Retriever>,
}

impl Collection {
    /// A collection taking the documents `matcher` accepts.
    pub fn new(
        name: impl Into<String>,
        matcher: DocMatcher,
        ingestor: Ingestor,
        retriever: Arc<dyn Retriever>,
    ) -> Self {
        Self {
            name: name.into(),
            matcher,
            ingestor,
            retriever,
        }
    }

    /// Default chunking and plain vector retrieval over `store` with `embedder`.
    pub fn vector(
        name: impl Into<String>,
        matcher: DocMatcher,
        embedder: Arc<dyn EmbeddingModel>,
        store: Arc<dyn VectorStore>,
    ) -> Result<Self> {
        Ok(Self::new(
            name,
            matcher,
            Ingestor::with_defaults(embedder.clone(), store.clone())?,
            Arc::new(VectorRetriever::new(embedder, store)),
        ))
    }
}

/// Sends each document to the first collection whose matcher accepts it.
///
/// Vectors from different embedding models live in different spaces and
/// dimensions, so each collection owns its store. Search queries every
/// collection with that collection's embedder and merges the ranked lists by
/// reciprocal rank fusion, which needs no score calibration across models.
pub struct CollectionRouter {
    collections: Vec<Collection>,
    concurrency: usize,
}

impl Default for CollectionRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl CollectionRouter {
    /// No collections yet; searches 4 collections at a time.
    pub fn new() -> Self {
        Self {
            collections: vec![],
            concurrency: 4,
        }
    }

    /// Collections are tried in the order added; end with `DocMatcher::Any` for a catch-all.
    pub fn collection(mut self, collection: Collection) -> Self {
        self.collections.push(collection);
        self
    }

    /// Collections searched at the same time.
    pub fn concurrency(mut self, n: usize) -> Self {
        self.concurrency = n.max(1);
        self
    }

    /// The collections' names.
    pub fn names(&self) -> Vec<&str> {
        self.collections.iter().map(|c| c.name.as_str()).collect()
    }

    /// The collection that takes `doc`.
    pub fn route_for(&self, doc: &Document) -> Option<&Collection> {
        self.collections.iter().find(|c| c.matcher.matches(doc))
    }

    /// Ingests `doc` into its collection; fails if none takes it.
    pub async fn ingest_document(&self, doc: &Document) -> Result<IngestReport> {
        let target = self.route_for(doc).ok_or_else(|| {
            RagError::InvalidInput(format!("no collection accepts `{}`", doc.source.uri))
        })?;
        // a document whose type changed may still be in its old collection
        for other in self.collections.iter().filter(|c| c.name != target.name) {
            other.ingestor.remove_document(&doc.id).await?;
        }
        target.ingestor.ingest_document(doc).await
    }

    /// Ingests everything `loader` yields, each document into its collection.
    pub async fn ingest(&self, loader: &dyn Loader) -> IngestReport {
        let mut report = IngestReport::default();
        let mut results = loader
            .load()
            .map(|loaded| async move {
                match loaded {
                    Ok(doc) => (doc.source.uri.clone(), self.ingest_document(&doc).await),
                    Err(e) => ("<load>".to_owned(), Err(e)),
                }
            })
            .buffer_unordered(self.concurrency);
        while let Some((target, result)) = results.next().await {
            match result {
                Ok(r) => {
                    report.documents += r.documents;
                    report.chunks_added += r.chunks_added;
                    report.chunks_unchanged += r.chunks_unchanged;
                    report.chunks_removed += r.chunks_removed;
                    report.chunks_enriched += r.chunks_enriched;
                    report.enrichment_cache_hits += r.enrichment_cache_hits;
                    report.enrichment_failures.extend(r.enrichment_failures);
                    report.duplicates.extend(r.duplicates);
                }
                Err(e) => report.failures.push(IngestFailure {
                    target,
                    error: e.to_string(),
                }),
            }
        }
        report
    }

    /// Removes a document from every collection; returns the chunks deleted.
    pub async fn remove_document(&self, doc_id: &str) -> Result<usize> {
        let mut removed = 0;
        for c in &self.collections {
            removed += c.ingestor.remove_document(doc_id).await?;
        }
        Ok(removed)
    }

    /// A retriever over all collections.
    pub fn retriever(&self) -> Arc<dyn Retriever> {
        match self.collections.as_slice() {
            [only] => only.retriever.clone(),
            many => Arc::new(HybridRetriever::rrf(
                many.iter().map(|c| c.retriever.clone()).collect(),
            )),
        }
    }
}
