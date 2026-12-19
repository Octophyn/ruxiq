use std::sync::Arc;

use ruxiq_models::embedding::EmbeddingModel;

use crate::context::{Context, ContextBuilder};
use crate::error::Result;
use crate::ingest::{IngestReport, Ingestor, SyncReport};
use crate::keyword::KeywordIndex;
use crate::loader::{FileSystemLoader, Loader};
use crate::model::{Document, Hit};
use crate::rank::{Reranker, RerankingRetriever};
use crate::retrieve::{HybridRetriever, KeywordRetriever, Query, Retriever, VectorRetriever};
use crate::security::{GuardAction, InjectionGuard, Redactor, SecureRetriever};
use crate::store::VectorStore;
use crate::tool::RetrieverTool;

/// Batteries-included entry point wiring an embedder and a store to a default
/// ingestion pipeline, retriever and context builder.
///
/// Starts with vector search. [`with_hybrid_search`](Self::with_hybrid_search)
/// adds BM25 fused by reciprocal rank, and [`with_reranker`](Self::with_reranker)
/// adds a second ranking stage. Reach for the individual components when you
/// need to customise further.
pub struct KnowledgeBase {
    ingestor: Ingestor,
    embedder: Arc<dyn EmbeddingModel>,
    store: Arc<dyn VectorStore>,
    keyword: Option<Arc<dyn KeywordIndex>>,
    reranker: Option<Arc<dyn Reranker>>,
    // ingestion settings made on the knowledge base, re-applied when the ingestor is replaced
    tenant: Option<String>,
    redactor: Option<Arc<dyn Redactor>>,
    dedup: Option<Arc<dyn crate::dedup::DedupIndex>>,
    enrichment: Option<crate::enrich::EnrichmentPipeline>,
    retriever: Arc<dyn Retriever>,
    wrappers: Vec<Wrapper>,
    secure: bool,
    context: ContextBuilder,
}

/// Turns a retriever into one that adds a stage on top of it.
type Wrapper = Arc<dyn Fn(Arc<dyn Retriever>) -> Arc<dyn Retriever> + Send + Sync>;

impl KnowledgeBase {
    /// A knowledge base over `store`, embedding with `embedder`, with the default pipeline.
    pub fn new(embedder: Arc<dyn EmbeddingModel>, store: Arc<dyn VectorStore>) -> Result<Self> {
        let mut kb = Self {
            ingestor: Ingestor::with_defaults(embedder.clone(), store.clone())?,
            retriever: Arc::new(VectorRetriever::new(embedder.clone(), store.clone())),
            embedder,
            store,
            keyword: None,
            reranker: None,
            tenant: None,
            redactor: None,
            dedup: None,
            enrichment: None,
            wrappers: vec![],
            secure: false,
            context: ContextBuilder::new(3000),
        };
        kb.rebuild_retriever();
        Ok(kb)
    }

    fn rebuild_retriever(&mut self) {
        let vector: Arc<dyn Retriever> = Arc::new(VectorRetriever::new(
            self.embedder.clone(),
            self.store.clone(),
        ));
        let base: Arc<dyn Retriever> = match &self.keyword {
            Some(index) => Arc::new(HybridRetriever::rrf(vec![
                vector,
                Arc::new(KeywordRetriever::new(index.clone())),
            ])),
            None => vector,
        };
        let ranked: Arc<dyn Retriever> = match &self.reranker {
            Some(reranker) => Arc::new(RerankingRetriever::new(base, reranker.clone())),
            None => base,
        };
        let staged = self.wrappers.iter().fold(ranked, |inner, wrap| wrap(inner));
        // access control stays outermost no matter what is stacked below it
        self.retriever = if self.secure {
            Arc::new(SecureRetriever::new(staged))
        } else {
            staged
        };
    }

    /// Indexes chunks lexically too and searches with vector + BM25 fused by RRF.
    ///
    /// The index is rebuilt by ingesting, which costs no embedding calls for
    /// unchanged content, so it can be repopulated after a restart.
    pub fn with_hybrid_search(mut self, index: Arc<dyn KeywordIndex>) -> Self {
        self.ingestor = self.ingestor.keyword_index(index.clone());
        self.keyword = Some(index);
        self.rebuild_retriever();
        self
    }

    /// Reranks first-stage candidates before returning results.
    pub fn with_reranker(mut self, reranker: Arc<dyn Reranker>) -> Self {
        self.reranker = Some(reranker);
        self.rebuild_retriever();
        self
    }

    /// Adds a retrieval stage on top of everything configured so far (and
    /// stays on top if hybrid search or a reranker is added later), for example
    /// query rewriting, link following or recency weighting:
    ///
    /// ```ignore
    /// let kb = kb
    ///     .wrap(|r| Arc::new(TransformingRetriever::new(r, rewriter.clone())))
    ///     .wrap(|r| Arc::new(LinkFollowingRetriever::new(r)));
    /// ```
    ///
    /// Stages apply in the order added, each wrapping the previous.
    pub fn wrap(
        mut self,
        stage: impl Fn(Arc<dyn Retriever>) -> Arc<dyn Retriever> + Send + Sync + 'static,
    ) -> Self {
        self.wrappers.push(Arc::new(stage));
        self.rebuild_retriever();
        self
    }

    /// Writes for one tenant of a shared store. See [`Ingestor::tenant`]. Kept if the ingestor is replaced later.
    pub fn with_tenant(mut self, tenant: impl Into<String>) -> Self {
        let tenant = tenant.into();
        self.ingestor = self.ingestor.tenant(tenant.clone());
        self.tenant = Some(tenant);
        self
    }

    /// Redacts sensitive data from documents before indexing. See [`Ingestor::redact`]. Kept if the ingestor is
    /// replaced later.
    pub fn with_redactor(mut self, redactor: Arc<dyn Redactor>) -> Self {
        self.ingestor = self.ingestor.redact(redactor.clone());
        self.redactor = Some(redactor);
        self
    }

    /// Requires an [`AccessContext`](crate::AccessContext) on every query and returns only
    /// chunks that context may read. Stays the outermost retrieval stage.
    pub fn with_access_control(mut self) -> Self {
        self.secure = true;
        self.rebuild_retriever();
        self
    }

    /// Screens retrieved passages for prompt injection when building context.
    pub fn with_injection_guard(
        mut self,
        guard: Arc<dyn InjectionGuard>,
        action: GuardAction,
    ) -> Self {
        self.context = self.context.guard(guard, action);
        self
    }

    /// Replaces the ingestion pipeline (custom chunkers, batch size, ...). What was configured on the knowledge
    /// base — keyword index, tenant, redactor, dedup and enrichment — is kept and applied to the new ingestor, in
    /// whichever order the calls come, so replacing the pipeline can never quietly switch off redaction or tenancy.
    pub fn with_ingestor(mut self, ingestor: Ingestor) -> Self {
        let mut ingestor = ingestor;
        if let Some(index) = &self.keyword {
            ingestor = ingestor.keyword_index(index.clone());
        }
        if let Some(tenant) = &self.tenant {
            ingestor = ingestor.tenant(tenant.clone());
        }
        if let Some(redactor) = &self.redactor {
            ingestor = ingestor.redact(redactor.clone());
        }
        if let Some(dedup) = &self.dedup {
            ingestor = ingestor.dedup(dedup.clone());
        }
        if let Some(pipeline) = &self.enrichment {
            ingestor = ingestor.enrich(pipeline.clone());
        }
        self.ingestor = ingestor;
        self
    }

    /// Enriches chunks during ingestion. See [`Ingestor::enrich`]. Kept if the ingestor is replaced later.
    pub fn with_enrichment(mut self, pipeline: crate::enrich::EnrichmentPipeline) -> Self {
        self.ingestor = self.ingestor.enrich(pipeline.clone());
        self.enrichment = Some(pipeline);
        self
    }

    /// Skips duplicate documents during ingestion. See [`Ingestor::dedup`]. Kept if the ingestor is replaced later.
    pub fn with_dedup(mut self, index: Arc<dyn crate::dedup::DedupIndex>) -> Self {
        self.ingestor = self.ingestor.dedup(index.clone());
        self.dedup = Some(index);
        self
    }

    /// Replaces how context is built.
    pub fn with_context_builder(mut self, context: ContextBuilder) -> Self {
        self.context = context;
        self
    }

    /// Synchronizes with `loader`: adds new and changed documents, removes vanished ones in its scope.
    pub async fn ingest(&self, loader: &dyn Loader) -> IngestReport {
        self.ingestor.ingest(loader).await
    }

    /// Ingests the loader and removes documents that vanished from its source.
    /// See [`Ingestor::sync`] for the safety rules.
    pub async fn sync(&self, loader: &dyn Loader) -> Result<SyncReport> {
        self.ingestor.sync(loader).await
    }

    /// Synchronizes with a directory.
    pub async fn ingest_dir(&self, path: impl Into<std::path::PathBuf>) -> IngestReport {
        self.ingest(&FileSystemLoader::new(path)).await
    }

    /// Ingests documents you already have.
    pub async fn ingest_documents(&self, documents: Vec<Document>) -> IngestReport {
        self.ingestor.ingest_documents(documents).await
    }

    /// Removes a document; returns how many chunks were deleted.
    pub async fn remove_document(&self, doc_id: &str) -> Result<usize> {
        self.ingestor.remove_document(doc_id).await
    }

    /// Searches.
    pub async fn search(&self, query: &Query) -> Result<Vec<Hit>> {
        self.retriever.retrieve(query).await
    }

    /// Searches and packs the result into prompt-ready, citable context.
    pub async fn context(&self, query: &Query) -> Result<Context> {
        Ok(self.context.build(self.search(query).await?))
    }

    /// The retriever currently in use, e.g. to feed [`eval::evaluate`](crate::eval::evaluate).
    pub fn retriever(&self) -> Arc<dyn Retriever> {
        self.retriever.clone()
    }

    /// The knowledge base as a tool an agent can call.
    pub fn tool(&self, name: impl Into<String>, description: impl Into<String>) -> RetrieverTool {
        RetrieverTool::new(
            self.retriever.clone(),
            self.context.clone(),
            name,
            description,
        )
    }
}
