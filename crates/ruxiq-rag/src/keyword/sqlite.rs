use std::path::Path;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use rusqlite::{Connection, params};

use super::KeywordIndex;
use crate::error::{RagError, Result};
use crate::filter::Filter;
use crate::model::Chunk;
use crate::store::ScoredChunk;

fn db_err(e: rusqlite::Error) -> RagError {
    RagError::Store(format!("sqlite: {e}"))
}

/// How many matches are read at a time while a filter is skipping some of them.
const PAGE: i64 = 256;

/// The words of a query as an FTS5 expression that matches any of them: each word is quoted, so nothing a user
/// types is read as query syntax.
pub(crate) fn fts_query(text: &str) -> Option<String> {
    let words: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| format!("\"{w}\""))
        .collect();
    (!words.is_empty()).then(|| words.join(" OR "))
}

/// A persistent keyword index on SQLite's FTS5 full-text search, ranked with BM25.
///
/// Matching is case- and accent-insensitive over Unicode words; [`stemming`](Self::stemming) adds the Porter
/// stemmer (English). Languages written without spaces are not segmented. Blocking database work runs on the
/// blocking thread pool.
pub struct SqliteKeywordIndex {
    conn: Arc<Mutex<Connection>>,
}

impl SqliteKeywordIndex {
    /// Opens or creates the database at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::init(Connection::open(path).map_err(db_err)?, false)
    }

    /// A private in-memory database, for tests.
    pub fn in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory().map_err(db_err)?, false)
    }

    /// Opens an index whose words are reduced to their English stems ("running" finds "runs"). Decided when the
    /// file is created; a file made without stemming keeps working without it.
    pub fn stemming(path: impl AsRef<Path>) -> Result<Self> {
        Self::init(Connection::open(path).map_err(db_err)?, true)
    }

    fn init(conn: Connection, stem: bool) -> Result<Self> {
        // another connection to the same file (a vector store and a keyword index sharing it) waits, not fails
        conn.busy_timeout(std::time::Duration::from_secs(10))
            .map_err(db_err)?;
        let tokenizer = if stem {
            "porter unicode61 remove_diacritics 2"
        } else {
            "unicode61 remove_diacritics 2"
        };
        conn.execute_batch(&format!(
            "PRAGMA journal_mode = WAL;
             CREATE TABLE IF NOT EXISTS keyword_chunks (
                 rowid INTEGER PRIMARY KEY,
                 id TEXT NOT NULL UNIQUE,
                 doc_id TEXT NOT NULL,
                 chunk TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS keyword_chunks_doc ON keyword_chunks(doc_id);
             CREATE VIRTUAL TABLE IF NOT EXISTS keyword_fts USING fts5(
                 text, content='', contentless_delete=1, tokenize='{tokenizer}'
             );"
        ))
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

fn remove_doc(tx: &rusqlite::Transaction<'_>, doc_id: &str) -> Result<usize> {
    let rowids: Vec<i64> = {
        let mut stmt = tx
            .prepare("SELECT rowid FROM keyword_chunks WHERE doc_id = ?1")
            .map_err(db_err)?;
        stmt.query_map([doc_id], |r| r.get(0))
            .map_err(db_err)?
            .collect::<std::result::Result<_, _>>()
            .map_err(db_err)?
    };
    for rowid in &rowids {
        tx.execute("DELETE FROM keyword_fts WHERE rowid = ?1", [rowid])
            .map_err(db_err)?;
    }
    tx.execute("DELETE FROM keyword_chunks WHERE doc_id = ?1", [doc_id])
        .map_err(db_err)?;
    Ok(rowids.len())
}

#[async_trait]
impl KeywordIndex for SqliteKeywordIndex {
    async fn replace_document(&self, doc_id: &str, chunks: &[Chunk]) -> Result<()> {
        let doc_id = doc_id.to_owned();
        let rows: Vec<(String, String, String)> = chunks
            .iter()
            .map(|c| {
                serde_json::to_string(c)
                    .map(|json| (c.id.clone(), c.indexed_text().into_owned(), json))
                    .map_err(|e| RagError::Store(format!("serialising chunk: {e}")))
            })
            .collect::<Result<_>>()?;
        self.blocking(move |conn| {
            let tx = conn
                .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
                .map_err(db_err)?;
            remove_doc(&tx, &doc_id)?;
            for (id, text, json) in &rows {
                // a chunk id moving to another document leaves the old one
                let old: Option<i64> = tx
                    .query_row(
                        "SELECT rowid FROM keyword_chunks WHERE id = ?1",
                        [id],
                        |r| r.get(0),
                    )
                    .ok();
                if let Some(rowid) = old {
                    tx.execute("DELETE FROM keyword_fts WHERE rowid = ?1", [rowid])
                        .map_err(db_err)?;
                    tx.execute("DELETE FROM keyword_chunks WHERE rowid = ?1", [rowid])
                        .map_err(db_err)?;
                }
                tx.execute(
                    "INSERT INTO keyword_chunks(id, doc_id, chunk) VALUES (?1, ?2, ?3)",
                    params![id, doc_id, json],
                )
                .map_err(db_err)?;
                let rowid = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO keyword_fts(rowid, text) VALUES (?1, ?2)",
                    params![rowid, text],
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
            let tx = conn
                .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
                .map_err(db_err)?;
            let n = remove_doc(&tx, &doc_id)?;
            tx.commit().map_err(db_err)?;
            Ok(n)
        })
        .await
    }

    async fn search(
        &self,
        query: &str,
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredChunk>> {
        let Some(expr) = fts_query(query) else {
            return Ok(vec![]);
        };
        if top_k == 0 {
            return Ok(vec![]);
        }
        let filter = filter.cloned();
        self.blocking(move |conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT c.id, c.chunk, bm25(keyword_fts) AS rank
                     FROM keyword_fts JOIN keyword_chunks c ON c.rowid = keyword_fts.rowid
                     WHERE keyword_fts MATCH ?1
                     ORDER BY rank, c.id
                     LIMIT ?2 OFFSET ?3",
                )
                .map_err(db_err)?;
            let mut out = Vec::new();
            let mut offset = 0i64;
            loop {
                let rows: Vec<(String, String, f64)> = stmt
                    .query_map(params![expr, PAGE, offset], |r| {
                        Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                    })
                    .map_err(db_err)?
                    .collect::<std::result::Result<_, _>>()
                    .map_err(db_err)?;
                let n = rows.len() as i64;
                for (id, json, rank) in rows {
                    let chunk: Chunk = serde_json::from_str(&json)
                        .map_err(|e| RagError::Store(format!("corrupt chunk {id}: {e}")))?;
                    if filter.as_ref().is_some_and(|f| !f.matches(&chunk.metadata)) {
                        continue;
                    }
                    // FTS5's bm25 is lower-is-better
                    out.push(ScoredChunk {
                        chunk,
                        score: -rank as f32,
                    });
                    if out.len() == top_k {
                        return Ok(out);
                    }
                }
                if n < PAGE {
                    return Ok(out);
                }
                offset += PAGE;
            }
        })
        .await
    }

    async fn count(&self) -> Result<usize> {
        self.blocking(|conn| {
            conn.query_row("SELECT COUNT(*) FROM keyword_chunks", [], |r| {
                r.get::<_, i64>(0)
            })
            .map(|n| n as usize)
            .map_err(db_err)
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queries_are_quoted_words() {
        assert_eq!(
            fts_query("borrow-checker \"NEAR\" (x)").as_deref(),
            Some("\"borrow\" OR \"checker\" OR \"NEAR\" OR \"x\"")
        );
        assert_eq!(fts_query("  ?! "), None);
    }

    #[tokio::test]
    async fn survives_reopening() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kw.db");
        let c = Chunk {
            id: "a".into(),
            doc_id: "d".into(),
            source: crate::model::Source::new(crate::model::SourceKind::Memory, "d"),
            text: "The borrow checker".into(),
            ordinal: 0,
            span: crate::model::Span { start: 0, end: 0 },
            parent_id: None,
            metadata: Default::default(),
            content_hash: "h".into(),
        };
        SqliteKeywordIndex::open(&path)
            .unwrap()
            .replace_document("d", &[c])
            .await
            .unwrap();
        let ix = SqliteKeywordIndex::open(&path).unwrap();
        assert_eq!(
            ix.search("checkers borrow", 3, None).await.unwrap().len(),
            1
        );
    }
}
