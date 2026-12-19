use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use futures_util::StreamExt;
use ruxiq_models::embedding::EmbeddingModel;
use tracing::Instrument;

use crate::checkpoint::IngestCheckpoint;
use crate::chunk::{Chunker, MarkdownChunker, RecursiveChunker};
use crate::chunkstore::ChunkStore;
use crate::dedup::DedupIndex;
use crate::enrich::EnrichmentPipeline;
use crate::error::{RagError, Result};
use crate::graph::GraphIndex;
use crate::keyword::KeywordIndex;
use crate::loader::Loader;
use crate::model::{Chunk, Document, EmbeddedChunk, Source, sha256_hex};
use crate::ops::CancelToken;
use crate::security::{ACL_KEY, PUBLIC, Redactor, TENANT_KEY};
use crate::store::VectorStore;

/// A document or load that failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IngestFailure {
    /// Source uri when known, otherwise a description of what failed to load.
    pub target: String,
    /// What went wrong.
    pub error: String,
}

/// A document that was not indexed because it repeats one that already is.
#[derive(Debug, Clone, PartialEq)]
pub struct DuplicateSkip {
    /// The skipped document's source.
    pub uri: String,
    /// The source of the document it repeats.
    pub duplicate_of: String,
    /// 1.0 for identical content, otherwise the estimated similarity.
    pub similarity: f32,
}

/// What an ingestion run did. Failures are per document; one bad document
/// never aborts the run.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IngestReport {
    /// Documents indexed or updated (duplicates that were skipped are not counted).
    pub documents: usize,
    /// Chunks added or changed.
    pub chunks_added: usize,
    /// Chunks left as they were.
    pub chunks_unchanged: usize,
    /// Chunks removed.
    pub chunks_removed: usize,
    /// Chunks that received at least one enrichment.
    pub chunks_enriched: usize,
    /// Enrichments served from the cache.
    pub enrichment_cache_hits: usize,
    /// Enrichments that failed but were tolerated; the chunks were stored without them.
    pub enrichment_failures: Vec<String>,
    /// Documents skipped as duplicates.
    pub duplicates: Vec<DuplicateSkip>,
    /// Spans of sensitive data replaced by the redactor, across all documents.
    pub redactions: usize,
    /// Documents skipped because the checkpoint says they were already finished.
    pub documents_skipped_checkpoint: usize,
    /// The run was stopped by its cancel token before the loader was exhausted.
    pub cancelled: bool,
    /// What failed.
    pub failures: Vec<IngestFailure>,
}

impl IngestReport {
    fn absorb(&mut self, other: IngestReport) {
        self.documents += other.documents;
        self.chunks_added += other.chunks_added;
        self.chunks_unchanged += other.chunks_unchanged;
        self.chunks_removed += other.chunks_removed;
        self.chunks_enriched += other.chunks_enriched;
        self.enrichment_cache_hits += other.enrichment_cache_hits;
        self.enrichment_failures.extend(other.enrichment_failures);
        self.duplicates.extend(other.duplicates);
        self.redactions += other.redactions;
        self.documents_skipped_checkpoint += other.documents_skipped_checkpoint;
        self.cancelled |= other.cancelled;
        self.failures.extend(other.failures);
    }

    /// No document failed. Skipped duplicates and tolerated enrichment
    /// failures are reported separately and do not count as failures.
    pub fn is_success(&self) -> bool {
        self.failures.is_empty()
    }
}

/// Outcome of [`Ingestor::sync`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SyncReport {
    /// What was ingested.
    pub ingest: IngestReport,
    /// Source uris of documents removed because they vanished from the source.
    pub removed: Vec<String>,
    /// Set when removals were deliberately not performed, with the reason.
    pub removals_skipped: Option<String>,
}

/// Load → chunk → embed → upsert pipeline.
///
/// Ingestion is incremental: chunk ids are content derived, so re-ingesting an
/// edited document embeds only new chunks and removes the ones that vanished.
pub struct Ingestor {
    embedder: Arc<dyn EmbeddingModel>,
    store: Arc<dyn VectorStore>,
    keyword_index: Option<Arc<dyn KeywordIndex>>,
    enrichment: EnrichmentPipeline,
    dedup: Option<Arc<dyn DedupIndex>>,
    graph: Option<Arc<dyn GraphIndex>>,
    parent_store: Option<Arc<dyn ChunkStore>>,
    tenant: Option<String>,
    redactor: Option<Arc<dyn Redactor>>,
    checkpoint: Option<Arc<dyn IngestCheckpoint>>,
    cancel: Option<CancelToken>,
    default_chunker: Arc<dyn Chunker>,
    by_mime: HashMap<String, Arc<dyn Chunker>>,
    by_extension: HashMap<String, Arc<dyn Chunker>>,
    batch_size: usize,
    concurrency: usize,
    force: bool,
    allow_empty_sync: bool,
}

impl Ingestor {
    /// Ingests with `embedder` into `store`, splitting with `chunker`; 32 chunks per batch, 4 documents at a time.
    pub fn new(
        embedder: Arc<dyn EmbeddingModel>,
        store: Arc<dyn VectorStore>,
        chunker: Arc<dyn Chunker>,
    ) -> Self {
        Self {
            embedder,
            store,
            keyword_index: None,
            enrichment: EnrichmentPipeline::new(),
            dedup: None,
            graph: None,
            parent_store: None,
            tenant: None,
            redactor: None,
            checkpoint: None,
            cancel: None,
            default_chunker: chunker,
            by_mime: HashMap::new(),
            by_extension: HashMap::new(),
            batch_size: 32,
            concurrency: 4,
            force: false,
            allow_empty_sync: false,
        }
    }

    /// Recursive chunking (512 tokens, 64 overlap) with a markdown-aware
    /// chunker for `text/markdown`.
    pub fn with_defaults(
        embedder: Arc<dyn EmbeddingModel>,
        store: Arc<dyn VectorStore>,
    ) -> Result<Self> {
        let ingestor = Self::new(embedder, store, Arc::new(RecursiveChunker::new(512, 64)?))
            .chunker_for_mime("text/markdown", Arc::new(MarkdownChunker::new(512, 64)?));
        #[cfg(feature = "treesitter")]
        let ingestor = {
            let code: Arc<dyn Chunker> = Arc::new(crate::chunk::CodeChunker::new(512)?);
            ["rs", "py", "js", "mjs", "cjs", "jsx"]
                .into_iter()
                .fold(ingestor, |i, ext| {
                    i.chunker_for_extension(ext, code.clone())
                })
        };
        Ok(ingestor)
    }

    /// Chunker for files with this extension (from the document's `extension`
    /// metadata); takes precedence over the mime type.
    pub fn chunker_for_extension(
        mut self,
        extension: impl Into<String>,
        chunker: Arc<dyn Chunker>,
    ) -> Self {
        self.by_extension
            .insert(extension.into().to_lowercase(), chunker);
        self
    }

    /// Splits documents of this media type with `chunker`.
    pub fn chunker_for_mime(mut self, mime: impl Into<String>, chunker: Arc<dyn Chunker>) -> Self {
        self.by_mime.insert(mime.into(), chunker);
        self
    }

    /// Also index every chunk lexically (for BM25 / hybrid retrieval). Chunks are
    /// re-indexed on every ingest, which costs no embedding calls, so the index
    /// can be rebuilt after a restart by simply re-ingesting.
    pub fn keyword_index(mut self, index: Arc<dyn KeywordIndex>) -> Self {
        self.keyword_index = Some(index);
        self
    }

    /// Enriches every chunk before it is embedded and indexed (summaries,
    /// entities, context, ...). Enrichment results are cached by the pipeline,
    /// so unchanged chunks cost no model calls on later runs.
    ///
    /// Chunks that are already stored are not re-embedded, so adding or
    /// changing enrichment only affects them after [`force`](Self::force).
    /// The keyword index is rebuilt on every run and always sees current enrichment.
    pub fn enrich(mut self, pipeline: EnrichmentPipeline) -> Self {
        self.enrichment = pipeline;
        self
    }

    /// Skips documents that repeat one already indexed (exact or near duplicates).
    pub fn dedup(mut self, index: Arc<dyn DedupIndex>) -> Self {
        self.dedup = Some(index);
        self
    }

    /// Also record the entities and relations in each chunk's metadata
    /// (written by an [`LlmEnricher`](crate::enrich::LlmEnricher)) in a graph.
    /// Like the keyword index, it is rebuilt on every run.
    pub fn graph(mut self, graph: Arc<dyn GraphIndex>) -> Self {
        self.graph = Some(graph);
        self
    }

    /// Where parent chunks go when the chunker produces a hierarchy
    /// ([`ParentChildChunker`](crate::chunk::ParentChildChunker),
    /// [`SentenceWindowChunker`](crate::chunk::SentenceWindowChunker)). Pair it with a
    /// [`ParentRetriever`](crate::ParentRetriever) over the same store.
    pub fn parent_store(mut self, store: Arc<dyn ChunkStore>) -> Self {
        self.parent_store = Some(store);
        self
    }

    /// Makes this ingestor write for one tenant of a shared store.
    ///
    /// Every document gets a tenant-specific id (so two tenants indexing the same
    /// URL never touch each other's chunks), a `tenant` metadata value that
    /// cannot be overridden by the document, and an `acl` list: the document's
    /// own `acl` metadata if it has one, otherwise `["*"]` (the whole tenant).
    /// An `acl` that is present but not a list of strings is treated as `[]`,
    /// readable by no one. Pair it with a [`SecureRetriever`](crate::SecureRetriever).
    ///
    /// Use one ingestor per tenant. For the strongest isolation give each tenant
    /// its own vector store and indexes instead of sharing one.
    pub fn tenant(mut self, tenant: impl Into<String>) -> Self {
        self.tenant = Some(tenant.into());
        self
    }

    /// Removes sensitive data from document text before it is chunked and indexed.
    /// Stored text and spans then refer to the redacted document.
    pub fn redact(mut self, redactor: Arc<dyn Redactor>) -> Self {
        self.redactor = Some(redactor);
        self
    }

    /// The id a document from `source` gets in this ingestor: the plain source
    /// id, or a tenant-specific one when [`tenant`](Self::tenant) is set.
    pub fn document_id(&self, source: &Source) -> String {
        match &self.tenant {
            Some(t) => {
                sha256_hex(&[b"tenant", t.as_bytes(), source.id().as_bytes()])[..32].to_owned()
            }
            None => source.id(),
        }
    }

    /// Removes a document by where it came from rather than by id.
    pub async fn remove_source(&self, source: &Source) -> Result<usize> {
        self.remove_document(&self.document_id(source)).await
    }

    /// The document as this ingestor stores it (tenant, ACL and redaction applied),
    /// and how many spans were redacted. Idempotent.
    fn scoped<'a>(&self, doc: &'a Document) -> (Cow<'a, Document>, usize) {
        if self.tenant.is_none() && self.redactor.is_none() {
            return (Cow::Borrowed(doc), 0);
        }
        let mut doc = doc.clone();
        let mut redactions = 0;
        if let Some(redactor) = &self.redactor {
            let (text, counts) = redactor.redact(&doc.content);
            redactions = counts.values().sum();
            if redactions > 0 {
                doc.content = text.into_owned();
                doc.content_hash = sha256_hex(&[doc.content.as_bytes()]);
                doc.metadata.insert("redacted".into(), redactions.into());
            }
        }
        if let Some(tenant) = &self.tenant {
            doc.id = self.document_id(&doc.source);
            doc.metadata
                .insert(TENANT_KEY.into(), tenant.as_str().into());
            let acl = match doc.metadata.get(ACL_KEY) {
                None => vec![PUBLIC.to_owned()],
                Some(serde_json::Value::Array(items)) => items
                    .iter()
                    .filter_map(|v| v.as_str().map(|s| s.trim().to_owned()))
                    .filter(|s| !s.is_empty())
                    .collect(),
                Some(_) => vec![],
            };
            doc.metadata.insert(ACL_KEY.into(), acl.into());
        }
        (Cow::Owned(doc), redactions)
    }

    /// Records each finished document so a repeated run skips it without chunking,
    /// enriching or embedding again.
    ///
    /// A document is skipped only if its content is unchanged, the checkpoint
    /// says it finished, and the store still holds its chunks. Checkpointing is
    /// bypassed when `force` is set or when an in-memory index (keyword, graph,
    /// dedup) is attached, because those are rebuilt by processing the document.
    pub fn checkpoint(mut self, checkpoint: Arc<dyn IngestCheckpoint>) -> Self {
        self.checkpoint = Some(checkpoint);
        self
    }

    /// Lets another task stop a running ingestion: no new documents are started,
    /// documents already in flight finish, and the report says `cancelled`.
    pub fn cancel_token(mut self, token: CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }

    /// Chunks embedded per model request.
    pub fn batch_size(mut self, n: usize) -> Self {
        self.batch_size = n.max(1);
        self
    }

    /// Documents processed in parallel.
    pub fn concurrency(mut self, n: usize) -> Self {
        self.concurrency = n.max(1);
        self
    }

    /// Re-embed every chunk even if unchanged (needed after metadata-only edits).
    pub fn force(mut self, force: bool) -> Self {
        self.force = force;
        self
    }

    /// Let [`sync`](Self::sync) remove everything in scope when the loader
    /// yields no documents. Off by default: an empty result is more often a
    /// missing mount or a wrong path than a genuinely emptied source.
    pub fn allow_empty_sync(mut self, allow: bool) -> Self {
        self.allow_empty_sync = allow;
        self
    }

    /// Loads, chunks, embeds and stores everything `loader` yields; failures are in the report.
    pub async fn ingest(&self, loader: &dyn Loader) -> IngestReport {
        self.run(loader).await.0
    }

    /// Ingests everything the loader produces, then removes stored documents
    /// in the loader's [`scope`](Loader::scope) that it no longer produces.
    ///
    /// Removals are skipped (and the reason reported) when any document
    /// failed to load or ingest, or when the loader returned nothing at all,
    /// so a transient outage cannot wipe the knowledge base.
    pub async fn sync(&self, loader: &dyn Loader) -> Result<SyncReport> {
        let scope = loader.scope().ok_or_else(|| {
            RagError::Config("this loader has no scope, so deletions cannot be synced".into())
        })?;
        let (ingest, seen) = self.run(loader).await;
        let mut report = SyncReport {
            ingest,
            ..Default::default()
        };
        if report.ingest.cancelled {
            report.removals_skipped = Some(
                "the run was cancelled before the source was fully read; not removing anything"
                    .into(),
            );
            return Ok(report);
        }
        if !report.ingest.failures.is_empty() {
            report.removals_skipped = Some(format!(
                "{} document(s) failed to load or ingest; not removing anything",
                report.ingest.failures.len()
            ));
            return Ok(report);
        }

        let stale: Vec<_> = self
            .store
            .documents()
            .await?
            .into_iter()
            .filter(|d| {
                // only this ingestor's own documents: another tenant's copy of the same
                // source has a different id and must never be treated as stale here
                scope.contains(&d.source)
                    && d.doc_id == self.document_id(&d.source)
                    && !seen.contains(&d.doc_id)
            })
            .collect();
        if seen.is_empty() && !stale.is_empty() && !self.allow_empty_sync {
            report.removals_skipped = Some(format!(
                "the loader produced no documents; refusing to remove {} stored document(s)",
                stale.len()
            ));
            return Ok(report);
        }
        for doc in stale {
            self.remove_document(&doc.doc_id).await?;
            report.removed.push(doc.source.uri);
        }
        Ok(report)
    }

    async fn run(&self, loader: &dyn Loader) -> (IngestReport, HashSet<String>) {
        let mut seen = HashSet::new();
        let mut report = IngestReport::default();
        let cut = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (token, cut_flag) = (self.cancel.clone(), cut.clone());
        let mut results = loader
            .load()
            .take_while(move |_| {
                let stop = token.as_ref().is_some_and(CancelToken::is_cancelled);
                if stop {
                    cut_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                std::future::ready(!stop)
            })
            .map(|loaded| async move {
                match loaded {
                    Ok(doc) => {
                        let target = doc.source.uri.clone();
                        let span = tracing::info_span!("rag.ingest_document", uri = %target);
                        (
                            Some(self.document_id(&doc.source)),
                            target,
                            self.ingest_document(&doc).instrument(span).await,
                        )
                    }
                    Err(e) => (None, "<load>".to_owned(), Err(e)),
                }
            })
            .buffer_unordered(self.concurrency);

        while let Some((id, target, result)) = results.next().await {
            seen.extend(id);
            match result {
                Ok(r) => report.absorb(r),
                Err(e) => report.failures.push(IngestFailure {
                    target,
                    error: e.to_string(),
                }),
            }
        }
        report.cancelled = cut.load(std::sync::atomic::Ordering::SeqCst);
        (report, seen)
    }

    /// Ingests documents you already have.
    pub async fn ingest_documents(&self, documents: Vec<Document>) -> IngestReport {
        self.ingest(&crate::loader::MemoryLoader::new(documents))
            .await
    }

    /// Ingests one document; fails if it does.
    pub async fn ingest_document(&self, doc: &Document) -> Result<IngestReport> {
        let (scoped, redactions) = self.scoped(doc);
        let doc: &Document = &scoped;
        let mut report = IngestReport {
            redactions,
            ..IngestReport::default()
        };
        if let Some(cp) = &self.checkpoint
            && !self.force
            && self.keyword_index.is_none()
            && self.graph.is_none()
            && self.dedup.is_none()
            && cp.is_done(&doc.id, &doc.content_hash).await?
            && !self.store.chunk_ids(&doc.id).await?.is_empty()
        {
            report.documents_skipped_checkpoint = 1;
            return Ok(report);
        }
        // checked and recorded in one step, so two copies ingested at the same time cannot both pass
        if let Some(duplicate) = self.dedup.as_ref().and_then(|d| d.check_and_insert(doc)) {
            // an earlier version of this document may be indexed; it is redundant now
            self.remove_document(&doc.id).await?;
            tracing::info!(
                event = "rag_duplicate_skipped",
                duplicate_of = %duplicate.of_uri,
                similarity = duplicate.similarity
            );
            report.duplicates.push(DuplicateSkip {
                uri: doc.source.uri.clone(),
                duplicate_of: duplicate.of_uri,
                similarity: duplicate.similarity,
            });
            return Ok(report);
        }

        let result = self.index_unique(doc, report).await;
        if result.is_err()
            && let Some(dedup) = &self.dedup
        {
            // the document is not indexed after all, so it must not count as the original of later copies
            dedup.remove(&doc.id);
        }
        result
    }

    async fn index_unique(&self, doc: &Document, mut report: IngestReport) -> Result<IngestReport> {
        let chunker = doc
            .metadata
            .get("extension")
            .and_then(|e| e.as_str())
            .and_then(|e| self.by_extension.get(&e.to_lowercase()))
            .or_else(|| self.by_mime.get(&doc.mime))
            .unwrap_or(&self.default_chunker);
        let hierarchy = chunker.chunk_hierarchy(doc).await?;
        let mut chunks = hierarchy.children;
        match &self.parent_store {
            // written before the children so a child never points at a missing parent;
            // an empty set also clears parents left by an earlier chunker
            Some(store) => store.replace_document(&doc.id, &hierarchy.parents).await?,
            None if !hierarchy.parents.is_empty() => {
                return Err(RagError::Config(
                    "this chunker produces parent chunks; give the ingestor a parent_store".into(),
                ));
            }
            None => {}
        }
        let enriched = self.enrichment.apply(doc, &mut chunks).await?;

        let existing: HashSet<String> = self.store.chunk_ids(&doc.id).await?.into_iter().collect();
        let wanted: HashSet<&str> = chunks.iter().map(|c| c.id.as_str()).collect();
        let stale: Vec<String> = existing
            .iter()
            .filter(|id| !wanted.contains(id.as_str()))
            .cloned()
            .collect();
        let fresh: Vec<&Chunk> = chunks
            .iter()
            .filter(|c| self.force || !existing.contains(&c.id))
            .collect();

        for batch in fresh.chunks(self.batch_size) {
            let texts: Vec<String> = batch
                .iter()
                .map(|c| c.indexed_text().into_owned())
                .collect();
            let vectors = self.embedder.batch_embed(&texts).await?;
            if vectors.len() != batch.len() {
                return Err(RagError::Store(format!(
                    "embedder returned {} vectors for {} chunks",
                    vectors.len(),
                    batch.len()
                )));
            }
            let items = batch
                .iter()
                .zip(vectors)
                .map(|(chunk, vector)| EmbeddedChunk {
                    chunk: (*chunk).clone(),
                    vector,
                    embedding_model: self.embedder.model().to_owned(),
                })
                .collect();
            self.store.upsert(items).await?;
        }

        // remove stale chunks only after the new ones are safely stored
        if !stale.is_empty() {
            self.store.delete_chunks(&stale).await?;
        }

        if let Some(index) = &self.keyword_index {
            index.replace_document(&doc.id, &chunks).await?;
        }

        if let Some(graph) = &self.graph {
            graph.replace_document(&doc.id, &chunks).await?;
        }

        report.documents = 1;
        report.chunks_added = fresh.len();
        report.chunks_unchanged = chunks.len() - fresh.len();
        report.chunks_removed = stale.len();
        report.chunks_enriched = enriched.enriched;
        report.enrichment_cache_hits = enriched.cache_hits;
        // a document with tolerated enrichment failures is not "done": a later run should retry it
        if let Some(cp) = &self.checkpoint
            && enriched.failures.is_empty()
        {
            cp.mark_done(&doc.id, &doc.content_hash).await?;
        }
        report.enrichment_failures = enriched.failures;
        tracing::info!(
            event = "rag_ingested",
            chunks_added = report.chunks_added,
            chunks_unchanged = report.chunks_unchanged,
            chunks_removed = report.chunks_removed,
            chunks_enriched = report.chunks_enriched,
            redactions = report.redactions,
            enrichment_failures = report.enrichment_failures.len()
        );
        Ok(report)
    }

    /// Removes a document and all of its chunks from the store.
    pub async fn remove_document(&self, doc_id: &str) -> Result<usize> {
        let removed = self.store.delete_document(doc_id).await?;
        if let Some(index) = &self.keyword_index {
            index.delete_document(doc_id).await?;
        }
        if let Some(dedup) = &self.dedup {
            dedup.remove(doc_id);
        }
        if let Some(parents) = &self.parent_store {
            parents.delete_document(doc_id).await?;
        }
        if let Some(graph) = &self.graph {
            graph.delete_document(doc_id).await?;
        }
        if let Some(cp) = &self.checkpoint {
            cp.forget(doc_id).await?;
        }
        Ok(removed)
    }
}
