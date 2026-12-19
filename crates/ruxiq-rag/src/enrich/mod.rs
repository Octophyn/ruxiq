//! Adds derived metadata (summaries, entities, keywords, context) to chunks
//! before they are indexed.

mod llm;

pub use llm::{EnrichOptions, LlmEnricher};

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures_util::StreamExt;

use crate::error::{RagError, Result};
use crate::model::{Chunk, Document, Metadata, sha256_hex};

/// Metadata keys owned by the pipeline. Enrichers cannot set them, so
/// (possibly model-generated) output can never rewrite provenance.
pub const RESERVED_KEYS: [&str; 5] = [
    "doc_id",
    "source_uri",
    "source_kind",
    "page",
    "section_path",
];

/// Derives extra metadata for chunks of a document.
#[async_trait]
pub trait Enricher: Send + Sync {
    /// Names the enricher in reports.
    fn name(&self) -> &str;

    /// Identifies this enricher's configuration (model, prompt version,
    /// options). It is part of every cache key, so changing it invalidates
    /// cached results.
    fn fingerprint(&self) -> String;

    /// Whether a chunk's result depends on the rest of its document. If so,
    /// cached results are keyed by the document's content too.
    fn document_scoped(&self) -> bool {
        false
    }

    /// Metadata for one chunk.
    async fn enrich_chunk(&self, doc: &Document, chunk: &Chunk) -> Result<Metadata>;

    /// Metadata applied to every chunk of the document (e.g. a document summary).
    async fn enrich_document(&self, _doc: &Document) -> Result<Metadata> {
        Ok(Metadata::new())
    }
}

/// Remembers enrichment results so unchanged content is never enriched twice.
#[async_trait]
pub trait EnrichmentCache: Send + Sync {
    /// The cached result for `key`.
    async fn get(&self, key: &str) -> Result<Option<Metadata>>;

    /// Caches a result.
    async fn put(&self, key: &str, value: &Metadata) -> Result<()>;
}

/// Bounded in-memory cache (oldest entries are evicted first).
pub struct MemoryEnrichmentCache {
    capacity: usize,
    inner: Mutex<(HashMap<String, Metadata>, VecDeque<String>)>,
}

impl MemoryEnrichmentCache {
    /// A cache of at most `capacity` results.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            inner: Mutex::default(),
        }
    }

    /// Results cached.
    pub fn len(&self) -> usize {
        self.inner.lock().map(|i| i.0.len()).unwrap_or(0)
    }

    /// Whether nothing is cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[async_trait]
impl EnrichmentCache for MemoryEnrichmentCache {
    async fn get(&self, key: &str) -> Result<Option<Metadata>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| RagError::Store("cache lock poisoned".into()))?;
        Ok(inner.0.get(key).cloned())
    }

    async fn put(&self, key: &str, value: &Metadata) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| RagError::Store("cache lock poisoned".into()))?;
        if inner.0.insert(key.to_owned(), value.clone()).is_none() {
            inner.1.push_back(key.to_owned());
        }
        while inner.0.len() > self.capacity {
            if let Some(oldest) = inner.1.pop_front() {
                inner.0.remove(&oldest);
            }
        }
        Ok(())
    }
}

#[cfg(feature = "sqlite")]
pub use sqlite::SqliteEnrichmentCache;

#[cfg(feature = "sqlite")]
mod sqlite {
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use rusqlite::{Connection, OptionalExtension, params};

    use super::EnrichmentCache;
    use crate::error::{RagError, Result};
    use crate::model::Metadata;

    fn db_err(e: rusqlite::Error) -> RagError {
        RagError::Store(format!("sqlite: {e}"))
    }

    /// Persistent enrichment cache: LLM work survives restarts and rebuilds.
    pub struct SqliteEnrichmentCache {
        conn: Arc<Mutex<Connection>>,
    }

    impl SqliteEnrichmentCache {
        /// Opens or creates the cache database at `path`.
        pub fn open(path: impl AsRef<Path>) -> Result<Self> {
            Self::init(Connection::open(path).map_err(db_err)?)
        }

        /// A private in-memory database, for tests.
        pub fn in_memory() -> Result<Self> {
            Self::init(Connection::open_in_memory().map_err(db_err)?)
        }

        fn init(conn: Connection) -> Result<Self> {
            conn.execute_batch(
                "PRAGMA journal_mode = WAL;
                 CREATE TABLE IF NOT EXISTS enrichments (key TEXT PRIMARY KEY, value TEXT NOT NULL);",
            )
            .map_err(db_err)?;
            Ok(Self {
                conn: Arc::new(Mutex::new(conn)),
            })
        }

        async fn blocking<T: Send + 'static>(
            &self,
            f: impl FnOnce(&Connection) -> Result<T> + Send + 'static,
        ) -> Result<T> {
            let conn = self.conn.clone();
            tokio::task::spawn_blocking(move || {
                let conn = conn
                    .lock()
                    .map_err(|_| RagError::Store("cache lock poisoned".into()))?;
                f(&conn)
            })
            .await
            .map_err(|e| RagError::Store(format!("cache task failed: {e}")))?
        }
    }

    #[async_trait]
    impl EnrichmentCache for SqliteEnrichmentCache {
        async fn get(&self, key: &str) -> Result<Option<Metadata>> {
            let key = key.to_owned();
            self.blocking(move |conn| {
                let json: Option<String> = conn
                    .query_row("SELECT value FROM enrichments WHERE key = ?1", [key], |r| {
                        r.get(0)
                    })
                    .optional()
                    .map_err(db_err)?;
                // an unreadable entry is a miss, not an error
                Ok(json.and_then(|j| serde_json::from_str(&j).ok()))
            })
            .await
        }

        async fn put(&self, key: &str, value: &Metadata) -> Result<()> {
            let (key, json) = (
                key.to_owned(),
                serde_json::to_string(value).map_err(|e| RagError::Store(e.to_string()))?,
            );
            self.blocking(move |conn| {
                conn.execute(
                    "INSERT OR REPLACE INTO enrichments(key, value) VALUES (?1, ?2)",
                    params![key, json],
                )
                .map(|_| ())
                .map_err(db_err)
            })
            .await
        }
    }
}

/// What an enrichment pass did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EnrichStats {
    /// Chunks that received at least one enrichment.
    pub enriched: usize,
    /// Results served from the cache instead of being recomputed.
    pub cache_hits: usize,
    /// Tolerated failures (only populated with `tolerate_failures`).
    pub failures: Vec<String>,
}

/// Runs enrichers over a document's chunks, with caching and bounded concurrency.
///
/// By default any enrichment failure fails the document, so nothing is stored
/// half-enriched and the next run simply retries. With
/// [`tolerate_failures`](Self::tolerate_failures) the failure is recorded and
/// the chunk is stored without that enrichment.
#[derive(Clone, Default)]
pub struct EnrichmentPipeline {
    enrichers: Vec<Arc<dyn Enricher>>,
    cache: Option<Arc<dyn EnrichmentCache>>,
    concurrency: usize,
    tolerate_failures: bool,
}

impl EnrichmentPipeline {
    /// No enrichers yet; 4 calls at a time per document.
    pub fn new() -> Self {
        Self {
            concurrency: 4,
            ..Self::default()
        }
    }

    /// Adds an enricher.
    pub fn with(mut self, enricher: Arc<dyn Enricher>) -> Self {
        self.enrichers.push(enricher);
        self
    }

    /// Caches results in `cache`.
    pub fn cache(mut self, cache: Arc<dyn EnrichmentCache>) -> Self {
        self.cache = Some(cache);
        self
    }

    /// Concurrent enrichment calls per document.
    pub fn concurrency(mut self, n: usize) -> Self {
        self.concurrency = n.max(1);
        self
    }

    /// Stores chunks without a failed enrichment instead of failing the document.
    pub fn tolerate_failures(mut self, tolerate: bool) -> Self {
        self.tolerate_failures = tolerate;
        self
    }

    /// Whether there are no enrichers.
    pub fn is_empty(&self) -> bool {
        self.enrichers.is_empty()
    }

    async fn cached_or<F>(&self, key: String, compute: F) -> Result<(Metadata, bool)>
    where
        F: std::future::Future<Output = Result<Metadata>>,
    {
        if let Some(cache) = &self.cache
            && let Ok(Some(hit)) = cache.get(&key).await
        {
            return Ok((hit, true));
        }
        let value = compute.await?;
        if let Some(cache) = &self.cache
            && !value.is_empty()
        {
            let _ = cache.put(&key, &value).await; // a failed write only costs a future recompute
        }
        Ok((value, false))
    }

    fn merge(chunk: &mut Chunk, patch: Metadata) -> bool {
        let mut changed = false;
        for (key, value) in patch {
            if !RESERVED_KEYS.contains(&key.as_str()) {
                chunk.metadata.insert(key, value);
                changed = true;
            }
        }
        changed
    }

    /// Enriches `chunks` of `doc` in place.
    pub async fn apply(&self, doc: &Document, chunks: &mut [Chunk]) -> Result<EnrichStats> {
        let mut stats = EnrichStats::default();
        let mut touched = vec![false; chunks.len()];

        for enricher in &self.enrichers {
            let fingerprint = enricher.fingerprint();

            let doc_key =
                sha256_hex(&[fingerprint.as_bytes(), b"doc", doc.content_hash.as_bytes()]);
            match self.cached_or(doc_key, enricher.enrich_document(doc)).await {
                Ok((patch, from_cache)) => {
                    stats.cache_hits += usize::from(from_cache && !patch.is_empty());
                    for (i, chunk) in chunks.iter_mut().enumerate() {
                        touched[i] |= Self::merge(chunk, patch.clone());
                    }
                }
                Err(e) if self.tolerate_failures => {
                    stats
                        .failures
                        .push(format!("{}: document: {e}", enricher.name()));
                }
                Err(e) => return Err(e),
            }

            let scoped = enricher.document_scoped();
            let results: Vec<(usize, Result<(Metadata, bool)>)> =
                futures_util::stream::iter(chunks.iter().enumerate())
                    .map(|(i, chunk)| {
                        let scope: &[u8] = if scoped {
                            doc.content_hash.as_bytes()
                        } else {
                            b""
                        };
                        let key = sha256_hex(&[
                            fingerprint.as_bytes(),
                            b"chunk",
                            chunk.id.as_bytes(),
                            scope,
                        ]);
                        let enricher = enricher.clone();
                        async move {
                            (
                                i,
                                self.cached_or(key, enricher.enrich_chunk(doc, chunk)).await,
                            )
                        }
                    })
                    .buffer_unordered(self.concurrency)
                    .collect()
                    .await;

            for (i, result) in results {
                match result {
                    Ok((patch, from_cache)) => {
                        stats.cache_hits += usize::from(from_cache);
                        touched[i] |= Self::merge(&mut chunks[i], patch);
                    }
                    Err(e) if self.tolerate_failures => {
                        stats.failures.push(format!(
                            "{}: chunk {}: {e}",
                            enricher.name(),
                            chunks[i].ordinal
                        ));
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        stats.enriched = touched.iter().filter(|t| **t).count();
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::{Chunker, RecursiveChunker};
    use crate::model::{Source, SourceKind};
    use crate::tokenizer::WhitespaceTokenizer;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Tagger {
        calls: AtomicUsize,
        doc_calls: AtomicUsize,
        fail_on: Option<usize>,
        scoped: bool,
        version: &'static str,
    }

    impl Tagger {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                calls: AtomicUsize::new(0),
                doc_calls: AtomicUsize::new(0),
                fail_on: None,
                scoped: false,
                version: "v1",
            })
        }
    }

    #[async_trait]
    impl Enricher for Tagger {
        fn name(&self) -> &str {
            "tagger"
        }
        fn fingerprint(&self) -> String {
            format!("tagger:{}", self.version)
        }
        fn document_scoped(&self) -> bool {
            self.scoped
        }
        async fn enrich_chunk(&self, _: &Document, chunk: &Chunk) -> Result<Metadata> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail_on == Some(chunk.ordinal) {
                return Err(RagError::Enrich("boom".into()));
            }
            let mut m = Metadata::new();
            m.insert("tag".into(), json!(format!("t{}", chunk.ordinal)));
            // an enricher trying to forge provenance must be ignored
            m.insert("source_uri".into(), json!("https://evil.example"));
            m.insert("doc_id".into(), json!("forged"));
            Ok(m)
        }
        async fn enrich_document(&self, doc: &Document) -> Result<Metadata> {
            self.doc_calls.fetch_add(1, Ordering::SeqCst);
            let mut m = Metadata::new();
            m.insert(
                "doc_note".into(),
                json!(format!("{} bytes", doc.content.len())),
            );
            Ok(m)
        }
    }

    async fn chunks_of(text: &str) -> (Document, Vec<Chunk>) {
        let doc = Document::new(Source::new(SourceKind::Memory, "d"), text);
        let chunker = RecursiveChunker::new(3, 0)
            .unwrap()
            .with_tokenizer(Arc::new(WhitespaceTokenizer));
        let chunks = chunker.chunk(&doc).await.unwrap();
        (doc, chunks)
    }

    #[tokio::test]
    async fn patches_are_merged_and_provenance_is_protected() {
        let (doc, mut chunks) = chunks_of("one two three four five six").await;
        assert_eq!(chunks.len(), 2);
        let stats = EnrichmentPipeline::new()
            .with(Tagger::new())
            .apply(&doc, &mut chunks)
            .await
            .unwrap();

        assert_eq!(stats.enriched, 2);
        assert_eq!(chunks[1].metadata["tag"], "t1");
        assert_eq!(chunks[0].metadata["doc_note"], "27 bytes");
        assert_eq!(
            chunks[0].metadata["doc_id"],
            doc.id.as_str(),
            "forged doc_id is ignored"
        );
        assert_eq!(chunks[0].metadata["source_uri"], "d");
    }

    #[tokio::test]
    async fn cached_results_skip_the_enricher_and_fingerprints_invalidate() {
        let cache: Arc<dyn EnrichmentCache> = Arc::new(MemoryEnrichmentCache::new(100));
        let tagger = Tagger::new();
        let pipeline = EnrichmentPipeline::new()
            .with(tagger.clone())
            .cache(cache.clone());

        let (doc, mut a) = chunks_of("one two three four five six").await;
        pipeline.apply(&doc, &mut a).await.unwrap();
        assert_eq!(
            (
                tagger.calls.load(Ordering::SeqCst),
                tagger.doc_calls.load(Ordering::SeqCst)
            ),
            (2, 1)
        );

        let (doc, mut b) = chunks_of("one two three four five six").await;
        let stats = pipeline.apply(&doc, &mut b).await.unwrap();
        assert_eq!(
            tagger.calls.load(Ordering::SeqCst),
            2,
            "second run is fully cached"
        );
        assert_eq!(
            stats.cache_hits, 3,
            "two chunk results and the document result"
        );
        assert_eq!(a[0].metadata["tag"], b[0].metadata["tag"]);

        let newer = Arc::new(Tagger {
            calls: AtomicUsize::new(0),
            doc_calls: AtomicUsize::new(0),
            fail_on: None,
            scoped: false,
            version: "v2",
        });
        EnrichmentPipeline::new()
            .with(newer.clone())
            .cache(cache)
            .apply(&doc, &mut b)
            .await
            .unwrap();
        assert_eq!(
            newer.calls.load(Ordering::SeqCst),
            2,
            "a new fingerprint recomputes"
        );
    }

    #[tokio::test]
    async fn document_scoped_results_are_invalidated_by_document_edits() {
        let cache: Arc<dyn EnrichmentCache> = Arc::new(MemoryEnrichmentCache::new(100));
        let scoped = Arc::new(Tagger {
            calls: AtomicUsize::new(0),
            doc_calls: AtomicUsize::new(0),
            fail_on: None,
            scoped: true,
            version: "v1",
        });
        let pipeline = EnrichmentPipeline::new().with(scoped.clone()).cache(cache);

        let (d1, mut c1) = chunks_of("one two three four five six").await;
        pipeline.apply(&d1, &mut c1).await.unwrap();
        // the first chunk is textually identical in the edited document, but its context may differ
        let (d2, mut c2) = chunks_of("one two three four five six seven").await;
        assert_eq!(c1[0].id, c2[0].id);
        pipeline.apply(&d2, &mut c2).await.unwrap();
        assert_eq!(scoped.calls.load(Ordering::SeqCst), 2 + 3);
    }

    #[tokio::test]
    async fn failures_abort_by_default_and_are_recorded_when_tolerated() {
        let failing = Arc::new(Tagger {
            calls: AtomicUsize::new(0),
            doc_calls: AtomicUsize::new(0),
            fail_on: Some(1),
            scoped: false,
            version: "v1",
        });
        let (doc, mut chunks) = chunks_of("one two three four five six").await;

        let strict = EnrichmentPipeline::new()
            .with(failing.clone())
            .apply(&doc, &mut chunks.clone())
            .await;
        assert!(matches!(strict, Err(RagError::Enrich(_))));

        let stats = EnrichmentPipeline::new()
            .with(failing)
            .tolerate_failures(true)
            .apply(&doc, &mut chunks)
            .await
            .unwrap();
        assert_eq!(stats.failures.len(), 1);
        assert!(stats.failures[0].contains("chunk 1"));
        assert_eq!(chunks[0].metadata["tag"], "t0");
        assert!(chunks[1].metadata.get("tag").is_none());
        assert_eq!(
            stats.enriched, 2,
            "the doc-level note still reached both chunks"
        );
    }

    #[tokio::test]
    async fn memory_cache_evicts_oldest_entries() {
        let cache = MemoryEnrichmentCache::new(2);
        for k in ["a", "b", "c"] {
            let mut m = Metadata::new();
            m.insert("k".into(), json!(k));
            cache.put(k, &m).await.unwrap();
        }
        assert!(cache.get("a").await.unwrap().is_none());
        assert!(cache.get("c").await.unwrap().is_some());
        assert_eq!(cache.len(), 2);
    }

    #[cfg(feature = "sqlite")]
    #[tokio::test]
    async fn sqlite_cache_round_trips_and_survives_reopening() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("enrich.db");
        let mut value = Metadata::new();
        value.insert("entities".into(), json!(["Rust", "Tokio"]));
        SqliteEnrichmentCache::open(&path)
            .unwrap()
            .put("k", &value)
            .await
            .unwrap();
        let again = SqliteEnrichmentCache::open(&path).unwrap();
        assert_eq!(again.get("k").await.unwrap(), Some(value));
        assert!(again.get("missing").await.unwrap().is_none());
    }
}
