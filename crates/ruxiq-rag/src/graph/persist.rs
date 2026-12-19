//! Keeping the entity graph across restarts: the chunks it is built from are saved in a [`GraphStore`], and
//! [`PersistentGraph`] rebuilds the in-memory graph from them when it opens.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;

use super::{GraphIndex, InMemoryGraph};
use crate::error::Result;
use crate::model::Chunk;

/// Where the chunks behind an entity graph are kept.
///
/// Implementors must guarantee that `save_document` leaves exactly `chunks` stored for the document (an empty slice
/// removes it), `delete_document` of an unknown document returns 0, and `load` returns every stored chunk exactly as
/// it was saved. Check an implementation with `ruxiq_testkit::conformance::graph_store`.
#[async_trait]
pub trait GraphStore: Send + Sync {
    /// Replaces the chunks stored for `doc_id`.
    async fn save_document(&self, doc_id: &str, chunks: &[Chunk]) -> Result<()>;

    /// Removes a document's chunks; returns how many there were.
    async fn delete_document(&self, doc_id: &str) -> Result<usize>;

    /// Every stored chunk.
    async fn load(&self) -> Result<Vec<Chunk>>;
}

/// Whether a chunk says anything the graph uses: entities or relations in its metadata.
pub fn has_graph_facts(chunk: &Chunk) -> bool {
    ["entities", "relations"].iter().any(|k| {
        chunk
            .metadata
            .get(*k)
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty())
    })
}

/// An [`InMemoryGraph`] that writes through to a [`GraphStore`] and is rebuilt from it on [`open`](Self::open).
///
/// Only chunks with entities or relations in their metadata are kept (the others add nothing to the graph), so
/// `delete_document` counts those. Several processes can share one store: each sees the others' changes after
/// [`reload`](Self::reload).
pub struct PersistentGraph {
    graph: Arc<InMemoryGraph>,
    store: Arc<dyn GraphStore>,
}

impl PersistentGraph {
    /// Loads what the store holds into a new graph.
    pub async fn open(store: Arc<dyn GraphStore>) -> Result<Self> {
        let me = Self {
            graph: Arc::new(InMemoryGraph::new()),
            store,
        };
        me.fill(&me.graph).await?;
        Ok(me)
    }

    /// The graph, for a [`GraphRetriever`](super::GraphRetriever) or community summaries.
    pub fn graph(&self) -> Arc<InMemoryGraph> {
        self.graph.clone()
    }

    /// Re-reads the store (to see changes other processes made) and swaps the result in.
    pub async fn reload(&self) -> Result<()> {
        let fresh = InMemoryGraph::new();
        self.fill(&fresh).await?;
        let fresh_inner = fresh
            .inner
            .into_inner()
            .map_err(|_| crate::error::RagError::Store("graph lock poisoned".into()))?;
        *self
            .graph
            .inner
            .write()
            .map_err(|_| crate::error::RagError::Store("graph lock poisoned".into()))? =
            fresh_inner;
        Ok(())
    }

    async fn fill(&self, graph: &InMemoryGraph) -> Result<()> {
        let mut by_doc: BTreeMap<String, Vec<Chunk>> = BTreeMap::new();
        for c in self.store.load().await? {
            by_doc.entry(c.doc_id.clone()).or_default().push(c);
        }
        for (doc, mut chunks) in by_doc {
            chunks.sort_by_key(|c| c.ordinal);
            graph.replace_document(&doc, &chunks).await?;
        }
        Ok(())
    }
}

#[async_trait]
impl GraphIndex for PersistentGraph {
    async fn replace_document(&self, doc_id: &str, chunks: &[Chunk]) -> Result<()> {
        let kept: Vec<Chunk> = chunks
            .iter()
            .filter(|c| has_graph_facts(c))
            .cloned()
            .collect();
        self.store.save_document(doc_id, &kept).await?;
        self.graph.replace_document(doc_id, &kept).await
    }

    async fn delete_document(&self, doc_id: &str) -> Result<usize> {
        let n = self.store.delete_document(doc_id).await?;
        self.graph.delete_document(doc_id).await?;
        Ok(n)
    }
}

/// Graph chunks in process memory: for tests.
#[derive(Default)]
pub struct InMemoryGraphStore {
    docs: std::sync::Mutex<BTreeMap<String, Vec<Chunk>>>,
}

impl InMemoryGraphStore {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl GraphStore for InMemoryGraphStore {
    async fn save_document(&self, doc_id: &str, chunks: &[Chunk]) -> Result<()> {
        let mut docs = self.docs.lock().unwrap_or_else(|e| e.into_inner());
        if chunks.is_empty() {
            docs.remove(doc_id);
        } else {
            docs.insert(doc_id.to_owned(), chunks.to_vec());
        }
        Ok(())
    }

    async fn delete_document(&self, doc_id: &str) -> Result<usize> {
        let mut docs = self.docs.lock().unwrap_or_else(|e| e.into_inner());
        Ok(docs.remove(doc_id).map_or(0, |c| c.len()))
    }

    async fn load(&self) -> Result<Vec<Chunk>> {
        let docs = self.docs.lock().unwrap_or_else(|e| e.into_inner());
        Ok(docs.values().flatten().cloned().collect())
    }
}

#[cfg(feature = "sqlite")]
pub use sqlite::SqliteGraphStore;

#[cfg(feature = "sqlite")]
mod sqlite {
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use rusqlite::{Connection, params};

    use super::GraphStore;
    use crate::error::{RagError, Result};
    use crate::model::Chunk;

    fn db_err(e: rusqlite::Error) -> RagError {
        RagError::Store(format!("sqlite: {e}"))
    }

    /// Graph chunks in a SQLite file.
    pub struct SqliteGraphStore {
        conn: Arc<Mutex<Connection>>,
    }

    impl SqliteGraphStore {
        /// Opens or creates the database at `path`.
        pub fn open(path: impl AsRef<Path>) -> Result<Self> {
            Self::init(Connection::open(path).map_err(db_err)?)
        }

        /// A private in-memory database, for tests.
        pub fn in_memory() -> Result<Self> {
            Self::init(Connection::open_in_memory().map_err(db_err)?)
        }

        fn init(conn: Connection) -> Result<Self> {
            // another connection to the same file (a vector store and a keyword index sharing it) waits, not fails
            conn.busy_timeout(std::time::Duration::from_secs(10))
                .map_err(db_err)?;
            conn.execute_batch(
                "PRAGMA journal_mode = WAL;
                 CREATE TABLE IF NOT EXISTS graph_chunks (
                     doc_id TEXT NOT NULL,
                     id TEXT NOT NULL,
                     chunk TEXT NOT NULL,
                     PRIMARY KEY (doc_id, id)
                 );",
            )
            .map_err(db_err)?;
            Ok(Self {
                conn: Arc::new(Mutex::new(conn)),
            })
        }

        async fn blocking<T, F>(&self, f: F) -> Result<T>
        where
            T: Send + 'static,
            F: FnOnce(&mut Connection) -> Result<T> + Send + 'static,
        {
            let conn = self.conn.clone();
            tokio::task::spawn_blocking(move || {
                let mut guard = conn
                    .lock()
                    .map_err(|_| RagError::Store("sqlite connection lock poisoned".into()))?;
                f(&mut guard)
            })
            .await
            .map_err(|e| RagError::Store(format!("sqlite task failed: {e}")))?
        }
    }

    #[async_trait]
    impl GraphStore for SqliteGraphStore {
        async fn save_document(&self, doc_id: &str, chunks: &[Chunk]) -> Result<()> {
            let doc_id = doc_id.to_owned();
            let rows: Vec<(String, String)> = chunks
                .iter()
                .map(|c| {
                    serde_json::to_string(c)
                        .map(|j| (c.id.clone(), j))
                        .map_err(|e| RagError::Store(format!("serialising chunk: {e}")))
                })
                .collect::<Result<_>>()?;
            self.blocking(move |conn| {
                let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate).map_err(db_err)?;
                tx.execute("DELETE FROM graph_chunks WHERE doc_id = ?1", [&doc_id])
                    .map_err(db_err)?;
                for (id, json) in &rows {
                    tx.execute(
                        "INSERT OR REPLACE INTO graph_chunks(doc_id, id, chunk) VALUES (?1, ?2, ?3)",
                        params![doc_id, id, json],
                    )
                    .map_err(db_err)?;
                }
                tx.commit().map_err(db_err)
            })
            .await
        }

        async fn delete_document(&self, doc_id: &str) -> Result<usize> {
            let doc_id = doc_id.to_owned();
            self.blocking(move |conn| {
                conn.execute("DELETE FROM graph_chunks WHERE doc_id = ?1", [doc_id])
                    .map_err(db_err)
            })
            .await
        }

        async fn load(&self) -> Result<Vec<Chunk>> {
            self.blocking(|conn| {
                let mut stmt = conn
                    .prepare("SELECT id, chunk FROM graph_chunks ORDER BY doc_id, id")
                    .map_err(db_err)?;
                let rows: Vec<(String, String)> = stmt
                    .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
                    .map_err(db_err)?
                    .collect::<std::result::Result<_, _>>()
                    .map_err(db_err)?;
                rows.into_iter()
                    .map(|(id, json)| {
                        serde_json::from_str(&json)
                            .map_err(|e| RagError::Store(format!("corrupt chunk {id}: {e}")))
                    })
                    .collect()
            })
            .await
        }
    }
}
