use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use rusqlite::{Connection, OptionalExtension, params};

use super::{ScanPage, ScoredChunk, StoreInfo, StoredDocument, VectorStore};
use crate::error::{RagError, Result};
use crate::filter::Filter;
use crate::model::{Chunk, EmbeddedChunk};

fn db_err(e: rusqlite::Error) -> RagError {
    RagError::Store(format!("sqlite: {e}"))
}

fn to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn dot_and_norm(blob: &[u8], query: &[f32]) -> (f32, f32) {
    let (mut dot, mut sq) = (0.0f32, 0.0f32);
    for (bytes, q) in blob.as_chunks::<4>().0.iter().zip(query) {
        let x = f32::from_le_bytes(*bytes);
        dot += x * q;
        sq += x * x;
    }
    (dot, sq.sqrt())
}

/// Totally ordered f32 so scores can live in a heap.
#[derive(PartialEq)]
struct Score(f32);
impl Eq for Score {}
impl PartialOrd for Score {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Score {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Persistent single-file vector store on SQLite.
///
/// Search is an exact scan over all stored vectors, so it suits corpora up to
/// roughly a few hundred thousand chunks; use a dedicated vector database
/// beyond that. Blocking database work runs on the blocking thread pool.
pub struct SqliteVectorStore {
    conn: Arc<Mutex<Connection>>,
}

impl SqliteVectorStore {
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
             CREATE TABLE IF NOT EXISTS chunks (
                 id TEXT PRIMARY KEY,
                 doc_id TEXT NOT NULL,
                 chunk TEXT NOT NULL,
                 vector BLOB NOT NULL
             );
             CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
             CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);",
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

fn meta_get(conn: &Connection, key: &str) -> Result<Option<String>> {
    conn.query_row("SELECT value FROM meta WHERE key = ?1", [key], |r| r.get(0))
        .optional()
        .map_err(db_err)
}

#[async_trait]
impl VectorStore for SqliteVectorStore {
    async fn upsert(&self, items: Vec<EmbeddedChunk>) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        self.blocking(move |conn| {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate).map_err(db_err)?;
            let mut dims = meta_get(&tx, "dims")?.and_then(|d| d.parse::<usize>().ok());
            let mut model = meta_get(&tx, "model")?;

            for item in &items {
                let d = *dims.get_or_insert(item.vector.len());
                if d == 0 {
                    return Err(RagError::InvalidInput("empty embedding vector".into()));
                }
                if item.vector.len() != d {
                    return Err(RagError::DimensionMismatch {
                        expected: d,
                        actual: item.vector.len(),
                    });
                }
                let m = model.get_or_insert_with(|| item.embedding_model.clone());
                if *m != item.embedding_model {
                    return Err(RagError::ModelMismatch {
                        expected: m.clone(),
                        actual: item.embedding_model.clone(),
                    });
                }
            }
            for (key, value) in [("dims", dims.map(|d| d.to_string())), ("model", model)] {
                if let Some(value) = value {
                    tx.execute(
                        "INSERT INTO meta(key, value) VALUES (?1, ?2)
                         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        params![key, value],
                    )
                    .map_err(db_err)?;
                }
            }
            {
                let mut stmt = tx
                    .prepare(
                        "INSERT INTO chunks(id, doc_id, chunk, vector) VALUES (?1, ?2, ?3, ?4)
                         ON CONFLICT(id) DO UPDATE SET
                             doc_id = excluded.doc_id, chunk = excluded.chunk, vector = excluded.vector",
                    )
                    .map_err(db_err)?;
                for item in &items {
                    let json = serde_json::to_string(&item.chunk)
                        .map_err(|e| RagError::Store(format!("serialising chunk: {e}")))?;
                    stmt.execute(params![item.chunk.id, item.chunk.doc_id, json, to_blob(&item.vector)])
                        .map_err(db_err)?;
                }
            }
            tx.commit().map_err(db_err)
        })
        .await
    }

    async fn search(
        &self,
        query: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredChunk>> {
        let query = query.to_vec();
        let filter = filter.cloned();
        self.blocking(move |conn| {
            if top_k == 0 {
                return Ok(vec![]);
            }
            if let Some(dims) = meta_get(conn, "dims")?.and_then(|d| d.parse::<usize>().ok())
                && query.len() != dims
            {
                return Err(RagError::DimensionMismatch {
                    expected: dims,
                    actual: query.len(),
                });
            }
            let query_norm = query.iter().map(|x| x * x).sum::<f32>().sqrt();
            if query_norm == 0.0 {
                return Err(RagError::InvalidInput(
                    "query vector has zero length".into(),
                ));
            }

            // keep the k best (score, id) in a min-heap while streaming the table
            let mut best: BinaryHeap<Reverse<(Score, Reverse<String>)>> = BinaryHeap::new();
            let mut stmt = conn
                .prepare("SELECT id, vector, chunk FROM chunks")
                .map_err(db_err)?;
            let mut rows = stmt.query([]).map_err(db_err)?;
            while let Some(row) = rows.next().map_err(db_err)? {
                let id: String = row.get(0).map_err(db_err)?;
                let blob: Vec<u8> = row.get(1).map_err(db_err)?;
                let (dot, norm) = dot_and_norm(&blob, &query);
                let score = if norm == 0.0 {
                    0.0
                } else {
                    dot / (norm * query_norm)
                };

                if let Some(filter) = &filter {
                    // only pay for JSON parsing when a filter needs the metadata
                    let json: String = row.get(2).map_err(db_err)?;
                    let chunk: Chunk = serde_json::from_str(&json)
                        .map_err(|e| RagError::Store(format!("corrupt chunk {id}: {e}")))?;
                    if !filter.matches(&chunk.metadata) {
                        continue;
                    }
                }
                best.push(Reverse((Score(score), Reverse(id))));
                if best.len() > top_k {
                    best.pop();
                }
            }

            let mut ranked: Vec<(f32, String)> = best
                .into_iter()
                .map(|Reverse((Score(s), Reverse(id)))| (s, id))
                .collect();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            let mut out = Vec::with_capacity(ranked.len());
            for (score, id) in ranked {
                let json: String = conn
                    .query_row("SELECT chunk FROM chunks WHERE id = ?1", [&id], |r| {
                        r.get(0)
                    })
                    .map_err(db_err)?;
                let chunk = serde_json::from_str(&json)
                    .map_err(|e| RagError::Store(format!("corrupt chunk {id}: {e}")))?;
                out.push(ScoredChunk { chunk, score });
            }
            Ok(out)
        })
        .await
    }

    async fn chunk_ids(&self, doc_id: &str) -> Result<Vec<String>> {
        let doc_id = doc_id.to_owned();
        self.blocking(move |conn| {
            let mut stmt = conn
                .prepare("SELECT id FROM chunks WHERE doc_id = ?1")
                .map_err(db_err)?;
            stmt.query_map([doc_id], |r| r.get(0))
                .map_err(db_err)?
                .collect::<std::result::Result<Vec<String>, _>>()
                .map_err(db_err)
        })
        .await
    }

    async fn delete_chunks(&self, ids: &[String]) -> Result<()> {
        let ids = ids.to_vec();
        self.blocking(move |conn| {
            let tx = conn
                .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
                .map_err(db_err)?;
            {
                let mut stmt = tx
                    .prepare("DELETE FROM chunks WHERE id = ?1")
                    .map_err(db_err)?;
                for id in &ids {
                    stmt.execute([id]).map_err(db_err)?;
                }
            }
            tx.commit().map_err(db_err)
        })
        .await
    }

    async fn delete_document(&self, doc_id: &str) -> Result<usize> {
        let doc_id = doc_id.to_owned();
        self.blocking(move |conn| {
            conn.execute("DELETE FROM chunks WHERE doc_id = ?1", [doc_id])
                .map_err(db_err)
        })
        .await
    }

    async fn documents(&self) -> Result<Vec<StoredDocument>> {
        self.blocking(|conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT doc_id, chunk, COUNT(*) FROM chunks GROUP BY doc_id ORDER BY doc_id",
                )
                .map_err(db_err)?;
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?,
                    ))
                })
                .map_err(db_err)?;
            let mut out = Vec::new();
            for row in rows {
                let (doc_id, json, chunks) = row.map_err(db_err)?;
                let chunk: Chunk = serde_json::from_str(&json)
                    .map_err(|e| RagError::Store(format!("corrupt chunk in {doc_id}: {e}")))?;
                out.push(StoredDocument {
                    doc_id,
                    source: chunk.source,
                    chunks: chunks as usize,
                });
            }
            Ok(out)
        })
        .await
    }

    async fn count(&self) -> Result<usize> {
        self.blocking(|conn| {
            conn.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get::<_, i64>(0))
                .map(|n| n as usize)
                .map_err(db_err)
        })
        .await
    }

    async fn info(&self) -> Result<StoreInfo> {
        self.blocking(|conn| {
            Ok(StoreInfo {
                embedding_model: meta_get(conn, "model")?,
                dimensions: meta_get(conn, "dims")?.and_then(|d| d.parse().ok()),
                chunks: conn
                    .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get::<_, i64>(0))
                    .map_err(db_err)? as usize,
            })
        })
        .await
    }

    async fn scan(&self, cursor: Option<&str>, limit: usize) -> Result<ScanPage> {
        let after = cursor.unwrap_or_default().to_owned();
        self.blocking(move |conn| {
            let mut stmt = conn
                .prepare("SELECT id, chunk FROM chunks WHERE id > ?1 ORDER BY id LIMIT ?2")
                .map_err(db_err)?;
            // one extra row tells whether another page follows
            let rows = stmt
                .query_map(params![after, limit as i64 + 1], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })
                .map_err(db_err)?
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(db_err)?;
            let more = rows.len() > limit;
            let mut chunks = Vec::new();
            for (id, json) in rows.into_iter().take(limit) {
                chunks.push(
                    serde_json::from_str::<Chunk>(&json)
                        .map_err(|e| RagError::Store(format!("corrupt chunk {id}: {e}")))?,
                );
            }
            let next = (more && !chunks.is_empty()).then(|| chunks[chunks.len() - 1].id.clone());
            Ok(ScanPage { chunks, next })
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Metadata, Source, SourceKind, Span};
    use serde_json::json;

    fn item(id: &str, doc: &str, v: Vec<f32>, model: &str, lang: &str) -> EmbeddedChunk {
        let mut metadata = Metadata::new();
        metadata.insert("lang".into(), json!(lang));
        EmbeddedChunk {
            chunk: Chunk {
                id: id.into(),
                doc_id: doc.into(),
                source: Source::new(SourceKind::Memory, doc),
                text: id.into(),
                ordinal: 0,
                span: Span { start: 0, end: 0 },
                parent_id: None,
                metadata,
                content_hash: id.into(),
            },
            vector: v,
            embedding_model: model.into(),
        }
    }

    #[tokio::test]
    async fn ranks_filters_and_replaces() {
        let s = SqliteVectorStore::in_memory().unwrap();
        s.upsert(vec![
            item("x", "d", vec![1.0, 0.0], "m", "en"),
            item("y", "d", vec![0.7, 0.7], "m", "fr"),
            item("z", "d", vec![0.0, 1.0], "m", "en"),
        ])
        .await
        .unwrap();

        let hits = s.search(&[1.0, 0.1], 2, None).await.unwrap();
        assert_eq!(
            hits.iter().map(|h| h.chunk.id.as_str()).collect::<Vec<_>>(),
            ["x", "y"]
        );
        assert!(hits[0].score > hits[1].score);

        let fr = s
            .search(&[1.0, 0.0], 5, Some(&Filter::eq("lang", "fr")))
            .await
            .unwrap();
        assert_eq!(fr.len(), 1);
        assert_eq!(fr[0].chunk.id, "y");

        s.upsert(vec![item("x", "d", vec![0.0, 1.0], "m", "en")])
            .await
            .unwrap();
        assert_eq!(s.count().await.unwrap(), 3);
        assert!(s.search(&[0.0, 1.0], 1, None).await.unwrap()[0].score > 0.99);
    }

    #[tokio::test]
    async fn validates_model_and_dimensions_atomically() {
        let s = SqliteVectorStore::in_memory().unwrap();
        s.upsert(vec![item("a", "d", vec![1.0, 0.0], "m", "en")])
            .await
            .unwrap();
        let bad = s
            .upsert(vec![
                item("b", "d", vec![1.0, 0.0], "m", "en"),
                item("c", "d", vec![1.0], "m", "en"),
            ])
            .await;
        assert!(matches!(
            bad,
            Err(RagError::DimensionMismatch {
                expected: 2,
                actual: 1
            })
        ));
        assert_eq!(s.count().await.unwrap(), 1);
        assert!(matches!(
            s.upsert(vec![item("d", "d", vec![1.0, 0.0], "other", "en")])
                .await,
            Err(RagError::ModelMismatch { .. })
        ));
        assert!(matches!(
            s.search(&[1.0], 1, None).await,
            Err(RagError::DimensionMismatch { .. })
        ));
    }

    #[tokio::test]
    async fn deletes_by_chunk_and_document() {
        let s = SqliteVectorStore::in_memory().unwrap();
        s.upsert(vec![
            item("a", "d1", vec![1.0, 0.0], "m", "en"),
            item("b", "d1", vec![1.0, 0.1], "m", "en"),
            item("c", "d2", vec![1.0, 0.2], "m", "en"),
        ])
        .await
        .unwrap();
        s.delete_chunks(&["a".into(), "nope".into()]).await.unwrap();
        assert_eq!(s.chunk_ids("d1").await.unwrap(), vec!["b".to_string()]);
        assert_eq!(s.delete_document("d1").await.unwrap(), 1);
        assert_eq!(s.count().await.unwrap(), 1);
    }

    #[tokio::test]
    async fn data_and_embedding_contract_survive_reopening() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vectors.db");
        {
            let s = SqliteVectorStore::open(&path).unwrap();
            s.upsert(vec![item("a", "d", vec![1.0, 0.0], "m", "en")])
                .await
                .unwrap();
        }
        let s = SqliteVectorStore::open(&path).unwrap();
        assert_eq!(s.count().await.unwrap(), 1);
        assert_eq!(
            s.search(&[1.0, 0.0], 1, None).await.unwrap()[0].chunk.id,
            "a"
        );
        assert!(
            s.upsert(vec![item("b", "d", vec![1.0, 0.0, 0.0], "m", "en")])
                .await
                .is_err()
        );
        assert!(
            s.upsert(vec![item("b", "d", vec![1.0, 0.0], "other", "en")])
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn edge_cases() {
        let s = SqliteVectorStore::in_memory().unwrap();
        assert!(s.search(&[1.0], 3, None).await.unwrap().is_empty());
        s.upsert(vec![]).await.unwrap();
        s.upsert(vec![item("a", "d", vec![1.0], "m", "en")])
            .await
            .unwrap();
        assert!(s.search(&[1.0], 0, None).await.unwrap().is_empty());
        assert!(s.search(&[0.0], 1, None).await.is_err());
        assert!(s.chunk_ids("missing").await.unwrap().is_empty());
    }
}
