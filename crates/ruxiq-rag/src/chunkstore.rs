//! A plain id-to-chunk store for chunks that are returned but never searched
//! (parent chunks, sentence windows).

use std::collections::HashMap;
use std::sync::RwLock;

use async_trait::async_trait;

use crate::error::{RagError, Result};
use crate::model::Chunk;

/// Keeps chunks by id for retrieval without search: parents of small chunks, sentence windows.
///
/// Implementors must guarantee that `replace_document` leaves exactly `chunks` stored for the document (it is
/// written before the children that point to it), `get_many` returns one entry per requested id in the same order,
/// and `delete_document` of an unknown document returns 0. No method has a default.
///
/// Check an implementation with `ruxiq_testkit::conformance::chunk_store`.
#[async_trait]
pub trait ChunkStore: Send + Sync {
    /// Replaces everything stored for `doc_id` with `chunks` (possibly none).
    async fn replace_document(&self, doc_id: &str, chunks: &[Chunk]) -> Result<()>;

    /// One entry per id, `None` where nothing is stored.
    async fn get_many(&self, ids: &[String]) -> Result<Vec<Option<Chunk>>>;

    /// Removes a document's chunks; returns how many.
    async fn delete_document(&self, doc_id: &str) -> Result<usize>;

    /// Chunks stored.
    async fn count(&self) -> Result<usize>;
}

#[derive(Default)]
struct Inner {
    chunks: HashMap<String, Chunk>,
    by_doc: HashMap<String, Vec<String>>,
}

/// Keeps chunks in memory.
#[derive(Default)]
pub struct MemoryChunkStore {
    inner: RwLock<Inner>,
}

impl MemoryChunkStore {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }

    fn poisoned<T>(_: T) -> RagError {
        RagError::Store("chunk store lock poisoned".into())
    }
}

#[async_trait]
impl ChunkStore for MemoryChunkStore {
    async fn replace_document(&self, doc_id: &str, chunks: &[Chunk]) -> Result<()> {
        let mut inner = self.inner.write().map_err(Self::poisoned)?;
        for id in inner.by_doc.remove(doc_id).unwrap_or_default() {
            inner.chunks.remove(&id);
        }
        if !chunks.is_empty() {
            inner.by_doc.insert(
                doc_id.to_owned(),
                chunks.iter().map(|c| c.id.clone()).collect(),
            );
        }
        for chunk in chunks {
            inner.chunks.insert(chunk.id.clone(), chunk.clone());
        }
        Ok(())
    }

    async fn get_many(&self, ids: &[String]) -> Result<Vec<Option<Chunk>>> {
        let inner = self.inner.read().map_err(Self::poisoned)?;
        Ok(ids.iter().map(|id| inner.chunks.get(id).cloned()).collect())
    }

    async fn delete_document(&self, doc_id: &str) -> Result<usize> {
        let mut inner = self.inner.write().map_err(Self::poisoned)?;
        let ids = inner.by_doc.remove(doc_id).unwrap_or_default();
        for id in &ids {
            inner.chunks.remove(id);
        }
        Ok(ids.len())
    }

    async fn count(&self) -> Result<usize> {
        Ok(self.inner.read().map_err(Self::poisoned)?.chunks.len())
    }
}

#[cfg(feature = "sqlite")]
pub use sqlite::SqliteChunkStore;

#[cfg(feature = "sqlite")]
mod sqlite {
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use rusqlite::{Connection, OptionalExtension, params};

    use super::ChunkStore;
    use crate::error::{RagError, Result};
    use crate::model::Chunk;

    fn db_err(e: rusqlite::Error) -> RagError {
        RagError::Store(format!("sqlite: {e}"))
    }

    /// Persistent chunk store in a SQLite file (can share a file with the vector store).
    pub struct SqliteChunkStore {
        conn: Arc<Mutex<Connection>>,
    }

    impl SqliteChunkStore {
        /// Opens or creates the database at `path`.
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
                 CREATE TABLE IF NOT EXISTS parent_chunks (
                     id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, chunk TEXT NOT NULL);
                 CREATE INDEX IF NOT EXISTS parent_chunks_doc ON parent_chunks(doc_id);",
            )
            .map_err(db_err)?;
            Ok(Self {
                conn: Arc::new(Mutex::new(conn)),
            })
        }

        async fn blocking<T: Send + 'static>(
            &self,
            f: impl FnOnce(&mut Connection) -> Result<T> + Send + 'static,
        ) -> Result<T> {
            let conn = self.conn.clone();
            tokio::task::spawn_blocking(move || {
                let mut conn = conn
                    .lock()
                    .map_err(|_| RagError::Store("chunk store lock poisoned".into()))?;
                f(&mut conn)
            })
            .await
            .map_err(|e| RagError::Store(format!("chunk store task failed: {e}")))?
        }
    }

    #[async_trait]
    impl ChunkStore for SqliteChunkStore {
        async fn replace_document(&self, doc_id: &str, chunks: &[Chunk]) -> Result<()> {
            let doc_id = doc_id.to_owned();
            let rows: Vec<(String, String)> = chunks
                .iter()
                .map(|c| {
                    Ok((
                        c.id.clone(),
                        serde_json::to_string(c).map_err(|e| RagError::Store(e.to_string()))?,
                    ))
                })
                .collect::<Result<_>>()?;
            self.blocking(move |conn| {
                let tx = conn.transaction().map_err(db_err)?;
                tx.execute("DELETE FROM parent_chunks WHERE doc_id = ?1", [&doc_id]).map_err(db_err)?;
                {
                    let mut stmt = tx
                        .prepare("INSERT OR REPLACE INTO parent_chunks(id, doc_id, chunk) VALUES (?1, ?2, ?3)")
                        .map_err(db_err)?;
                    for (id, json) in &rows {
                        stmt.execute(params![id, doc_id, json]).map_err(db_err)?;
                    }
                }
                tx.commit().map_err(db_err)
            })
            .await
        }

        async fn get_many(&self, ids: &[String]) -> Result<Vec<Option<Chunk>>> {
            let ids = ids.to_vec();
            self.blocking(move |conn| {
                let mut stmt = conn
                    .prepare("SELECT chunk FROM parent_chunks WHERE id = ?1")
                    .map_err(db_err)?;
                ids.iter()
                    .map(|id| {
                        let json: Option<String> = stmt
                            .query_row([id], |r| r.get(0))
                            .optional()
                            .map_err(db_err)?;
                        json.map(|j| {
                            serde_json::from_str(&j)
                                .map_err(|e| RagError::Store(format!("corrupt chunk {id}: {e}")))
                        })
                        .transpose()
                    })
                    .collect()
            })
            .await
        }

        async fn delete_document(&self, doc_id: &str) -> Result<usize> {
            let doc_id = doc_id.to_owned();
            self.blocking(move |conn| {
                conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?1", [doc_id])
                    .map_err(db_err)
            })
            .await
        }

        async fn count(&self) -> Result<usize> {
            self.blocking(|conn| {
                conn.query_row("SELECT COUNT(*) FROM parent_chunks", [], |r| {
                    r.get::<_, i64>(0)
                })
                .map(|n| n as usize)
                .map_err(db_err)
            })
            .await
        }
    }
}
