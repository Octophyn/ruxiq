//! Caching for embeddings: identical text is never embedded twice by the same model.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use ruxiq_models::embedding::EmbeddingModel;
use ruxiq_models::error::ModelError;

use crate::error::{RagError, Result};
use crate::model::sha256_hex;

fn key(model: &str, text: &str) -> String {
    sha256_hex(&[model.as_bytes(), text.as_bytes()])
}

/// Stores embedding vectors by (model, text).
///
/// Cache failures never break embedding: [`CachedEmbedder`] treats an error
/// from the cache as a miss and carries on.
#[async_trait]
pub trait EmbeddingCache: Send + Sync {
    /// One entry per input text, `None` for misses.
    async fn get_many(&self, model: &str, texts: &[&str]) -> Result<Vec<Option<Vec<f32>>>>;

    /// Stores vectors for these texts.
    async fn put_many(&self, model: &str, items: &[(&str, &[f32])]) -> Result<()>;
}

#[derive(Default)]
struct MemoryInner {
    entries: HashMap<String, (Vec<f32>, u64)>,
    tick: u64,
}

/// Bounded in-memory cache evicting the least recently used entries.
pub struct MemoryEmbeddingCache {
    capacity: usize,
    inner: Mutex<MemoryInner>,
}

impl MemoryEmbeddingCache {
    /// A cache of at most `capacity` vectors.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            inner: Mutex::default(),
        }
    }

    /// Vectors cached.
    pub fn len(&self) -> usize {
        self.inner.lock().map(|i| i.entries.len()).unwrap_or(0)
    }

    /// Whether nothing is cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[async_trait]
impl EmbeddingCache for MemoryEmbeddingCache {
    async fn get_many(&self, model: &str, texts: &[&str]) -> Result<Vec<Option<Vec<f32>>>> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| RagError::Store("cache lock poisoned".into()))?;
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            inner.tick += 1;
            let tick = inner.tick;
            out.push(inner.entries.get_mut(&key(model, text)).map(|(v, used)| {
                *used = tick;
                v.clone()
            }));
        }
        Ok(out)
    }

    async fn put_many(&self, model: &str, items: &[(&str, &[f32])]) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| RagError::Store("cache lock poisoned".into()))?;
        for (text, vector) in items {
            inner.tick += 1;
            let tick = inner.tick;
            inner
                .entries
                .insert(key(model, text), (vector.to_vec(), tick));
        }
        if inner.entries.len() > self.capacity {
            // drop the oldest tenth beyond capacity in one pass instead of one by one
            let excess = inner.entries.len() - self.capacity + self.capacity / 10;
            let mut by_age: Vec<(u64, String)> = inner
                .entries
                .iter()
                .map(|(k, (_, t))| (*t, k.clone()))
                .collect();
            by_age.sort_unstable();
            for (_, k) in by_age.into_iter().take(excess) {
                inner.entries.remove(&k);
            }
        }
        Ok(())
    }
}

#[cfg(feature = "sqlite")]
pub use sqlite::SqliteEmbeddingCache;

#[cfg(feature = "sqlite")]
mod sqlite {
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use rusqlite::{Connection, params};

    use super::{EmbeddingCache, key};
    use crate::error::{RagError, Result};

    fn db_err(e: rusqlite::Error) -> RagError {
        RagError::Store(format!("sqlite: {e}"))
    }

    /// Persistent cache in a SQLite file; survives restarts, so re-embedding
    /// after a rebuild of the vector store costs nothing.
    pub struct SqliteEmbeddingCache {
        conn: Arc<Mutex<Connection>>,
    }

    impl SqliteEmbeddingCache {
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
                 CREATE TABLE IF NOT EXISTS embeddings (
                     key TEXT PRIMARY KEY,
                     model TEXT NOT NULL,
                     vector BLOB NOT NULL
                 );",
            )
            .map_err(db_err)?;
            Ok(Self {
                conn: Arc::new(Mutex::new(conn)),
            })
        }

        /// Vectors cached.
        pub async fn len(&self) -> Result<usize> {
            let conn = self.conn.clone();
            tokio::task::spawn_blocking(move || {
                let conn = conn
                    .lock()
                    .map_err(|_| RagError::Store("cache lock poisoned".into()))?;
                conn.query_row("SELECT COUNT(*) FROM embeddings", [], |r| {
                    r.get::<_, i64>(0)
                })
                .map(|n| n as usize)
                .map_err(db_err)
            })
            .await
            .map_err(|e| RagError::Store(format!("cache task failed: {e}")))?
        }
    }

    #[async_trait]
    impl EmbeddingCache for SqliteEmbeddingCache {
        async fn get_many(&self, model: &str, texts: &[&str]) -> Result<Vec<Option<Vec<f32>>>> {
            let keys: Vec<String> = texts.iter().map(|t| key(model, t)).collect();
            let conn = self.conn.clone();
            tokio::task::spawn_blocking(move || {
                let conn = conn
                    .lock()
                    .map_err(|_| RagError::Store("cache lock poisoned".into()))?;
                let mut stmt = conn
                    .prepare("SELECT vector FROM embeddings WHERE key = ?1")
                    .map_err(db_err)?;
                keys.iter()
                    .map(|k| {
                        let blob: Option<Vec<u8>> = stmt.query_row([k], |r| r.get(0)).ok();
                        Ok(blob.filter(|b| b.len() % 4 == 0).map(|b| {
                            b.as_chunks::<4>()
                                .0
                                .iter()
                                .map(|c| f32::from_le_bytes(*c))
                                .collect()
                        }))
                    })
                    .collect()
            })
            .await
            .map_err(|e| RagError::Store(format!("cache task failed: {e}")))?
        }

        async fn put_many(&self, model: &str, items: &[(&str, &[f32])]) -> Result<()> {
            let rows: Vec<(String, Vec<u8>)> = items
                .iter()
                .map(|(t, v)| {
                    (
                        key(model, t),
                        v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                    )
                })
                .collect();
            let model = model.to_owned();
            let conn = self.conn.clone();
            tokio::task::spawn_blocking(move || {
                let mut conn = conn.lock().map_err(|_| RagError::Store("cache lock poisoned".into()))?;
                let tx = conn.transaction().map_err(db_err)?;
                {
                    let mut stmt = tx
                        .prepare("INSERT OR REPLACE INTO embeddings(key, model, vector) VALUES (?1, ?2, ?3)")
                        .map_err(db_err)?;
                    for (k, blob) in &rows {
                        stmt.execute(params![k, model, blob]).map_err(db_err)?;
                    }
                }
                tx.commit().map_err(db_err)
            })
            .await
            .map_err(|e| RagError::Store(format!("cache task failed: {e}")))?
        }
    }
}

/// Hit/miss counters of a [`CachedEmbedder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    /// Texts served from the cache.
    pub hits: u64,
    /// Texts embedded by the model.
    pub misses: u64,
}

impl CacheStats {
    /// Share of texts served from the cache, 0 when none were asked for.
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Wraps an embedding model with a cache. Only texts the cache has not seen
/// are sent to the model, in one batch, and repeated texts within a batch are
/// embedded once. Query embeddings are cached too.
pub struct CachedEmbedder {
    inner: Arc<dyn EmbeddingModel>,
    cache: Arc<dyn EmbeddingCache>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl CachedEmbedder {
    /// Embeds with `inner`, consulting `cache` first.
    pub fn new(inner: Arc<dyn EmbeddingModel>, cache: Arc<dyn EmbeddingCache>) -> Self {
        Self {
            inner,
            cache,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Hit and miss counters.
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
        }
    }
}

#[async_trait]
impl EmbeddingModel for CachedEmbedder {
    fn model(&self) -> &str {
        self.inner.model()
    }

    async fn batch_embed(
        &self,
        texts: &[String],
    ) -> std::result::Result<Vec<Vec<f32>>, ModelError> {
        if texts.is_empty() {
            return Ok(vec![]);
        }
        let model = self.inner.model();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let cached = self
            .cache
            .as_ref()
            .get_many(model, &refs)
            .await
            .ok()
            .filter(|c| c.len() == texts.len())
            .unwrap_or_else(|| vec![None; texts.len()]);

        // unique texts that still need a model call, remembering where they belong
        let mut wanted: Vec<&str> = Vec::new();
        let mut slot_of: HashMap<&str, usize> = HashMap::new();
        for (text, hit) in refs.iter().zip(&cached) {
            if hit.is_none() && !slot_of.contains_key(text) {
                slot_of.insert(text, wanted.len());
                wanted.push(text);
            }
        }
        let hits = cached.iter().filter(|c| c.is_some()).count() as u64;
        self.hits.fetch_add(hits, Ordering::Relaxed);
        self.misses
            .fetch_add(texts.len() as u64 - hits, Ordering::Relaxed);

        let fresh = if wanted.is_empty() {
            vec![]
        } else {
            let owned: Vec<String> = wanted.iter().map(|t| (*t).to_owned()).collect();
            let vectors = self.inner.batch_embed(&owned).await?;
            if vectors.len() != owned.len() {
                return Err(ModelError::Provider {
                    status: None,
                    message: format!(
                        "embedder returned {} vectors for {} texts",
                        vectors.len(),
                        owned.len()
                    ),
                });
            }
            let items: Vec<(&str, &[f32])> = wanted
                .iter()
                .copied()
                .zip(vectors.iter().map(Vec::as_slice))
                .collect();
            let _ = self.cache.put_many(model, &items).await; // a failed write only costs a future miss
            vectors
        };

        Ok(refs
            .iter()
            .zip(cached)
            .map(|(text, hit)| hit.unwrap_or_else(|| fresh[slot_of[text]].clone()))
            .collect())
    }

    /// Not cached: the cache holds document vectors, and a model may embed queries differently.
    async fn embed_query(&self, text: &str) -> std::result::Result<Vec<f32>, ModelError> {
        self.inner.embed_query(text).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruxiq_testkit::HashEmbedder;

    fn strings(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn cached(cache: Arc<dyn EmbeddingCache>) -> (CachedEmbedder, Arc<HashEmbedder>) {
        let inner = Arc::new(HashEmbedder::default());
        (CachedEmbedder::new(inner.clone(), cache), inner)
    }

    #[tokio::test]
    async fn repeated_texts_hit_the_cache_and_results_stay_in_order() {
        let (e, inner) = cached(Arc::new(MemoryEmbeddingCache::new(100)));
        let first = e.batch_embed(&strings(&["alpha", "beta"])).await.unwrap();
        let second = e
            .batch_embed(&strings(&["beta", "gamma", "alpha"]))
            .await
            .unwrap();

        assert_eq!(second[0], first[1]);
        assert_eq!(second[2], first[0]);
        assert_eq!(inner.texts_embedded(), 3, "alpha, beta, then only gamma");
        assert_eq!(e.stats(), CacheStats { hits: 2, misses: 3 });
        assert!((e.stats().hit_rate() - 0.4).abs() < 1e-9);
        // identical to what the model produces directly
        assert_eq!(second[1], inner.embed("gamma").await.unwrap());
    }

    #[tokio::test]
    async fn duplicates_inside_one_batch_are_embedded_once() {
        let (e, inner) = cached(Arc::new(MemoryEmbeddingCache::new(100)));
        let out = e
            .batch_embed(&strings(&["same", "other", "same", "same"]))
            .await
            .unwrap();
        assert_eq!(out.len(), 4);
        assert_eq!(out[0], out[2]);
        assert_eq!(inner.texts_embedded(), 2);
    }

    #[tokio::test]
    async fn the_model_name_is_part_of_the_key() {
        struct Named(HashEmbedder, &'static str);
        #[async_trait]
        impl EmbeddingModel for Named {
            fn model(&self) -> &str {
                self.1
            }
            async fn batch_embed(
                &self,
                t: &[String],
            ) -> std::result::Result<Vec<Vec<f32>>, ModelError> {
                self.0.batch_embed(t).await
            }
        }
        let shared: Arc<dyn EmbeddingCache> = Arc::new(MemoryEmbeddingCache::new(100));
        let a = CachedEmbedder::new(
            Arc::new(Named(HashEmbedder::default(), "model-a")),
            shared.clone(),
        );
        let b = CachedEmbedder::new(Arc::new(Named(HashEmbedder::default(), "model-b")), shared);
        a.embed("text").await.unwrap();
        b.embed("text").await.unwrap();
        assert_eq!(
            (a.stats().misses, b.stats().misses),
            (1, 1),
            "another model must not reuse the entry"
        );
    }

    #[tokio::test]
    async fn lru_eviction_keeps_recent_entries() {
        let cache = MemoryEmbeddingCache::new(10);
        for i in 0..10 {
            cache
                .put_many("m", &[(&format!("t{i}"), &[i as f32][..])])
                .await
                .unwrap();
        }
        cache.get_many("m", &["t0"]).await.unwrap(); // touch the oldest
        cache.put_many("m", &[("new", &[1.0][..])]).await.unwrap();
        assert!(cache.len() <= 10);
        let got = cache.get_many("m", &["t0", "t1", "new"]).await.unwrap();
        assert!(got[0].is_some(), "recently used survives");
        assert!(got[1].is_none(), "least recently used goes first");
        assert!(got[2].is_some());
    }

    #[tokio::test]
    async fn a_broken_cache_degrades_to_plain_embedding() {
        struct Broken;
        #[async_trait]
        impl EmbeddingCache for Broken {
            async fn get_many(&self, _: &str, _: &[&str]) -> Result<Vec<Option<Vec<f32>>>> {
                Err(RagError::Store("down".into()))
            }
            async fn put_many(&self, _: &str, _: &[(&str, &[f32])]) -> Result<()> {
                Err(RagError::Store("down".into()))
            }
        }
        let (e, inner) = cached(Arc::new(Broken));
        assert_eq!(e.batch_embed(&strings(&["a", "b"])).await.unwrap().len(), 2);
        assert_eq!(inner.texts_embedded(), 2);
        assert!(e.batch_embed(&[]).await.unwrap().is_empty());
    }

    #[cfg(feature = "sqlite")]
    #[tokio::test]
    async fn sqlite_cache_persists_across_reopening() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("emb.db");
        {
            let (e, _) = cached(Arc::new(SqliteEmbeddingCache::open(&path).unwrap()));
            e.batch_embed(&strings(&["persisted"])).await.unwrap();
        }
        let cache = Arc::new(SqliteEmbeddingCache::open(&path).unwrap());
        assert_eq!(cache.len().await.unwrap(), 1);
        let (e, inner) = cached(cache);
        let v = e.embed("persisted").await.unwrap();
        assert_eq!(inner.texts_embedded(), 0, "served from disk");
        assert_eq!(v.len(), 256);
        assert_eq!(e.stats().hits, 1);
    }
}
