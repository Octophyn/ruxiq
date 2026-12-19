use std::path::Path;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use rusqlite::{Connection, OptionalExtension, params};

use crate::checkpoint::{Checkpoint, CheckpointStore, ThreadKey};
use crate::error::{GraphError, Result};

/// Checkpoints in a SQLite file, so threads survive restarts. Processes on one machine may share the file.
#[derive(Clone)]
pub struct SqliteCheckpoints {
    conn: Arc<Mutex<Connection>>,
}

fn db(e: impl std::fmt::Display) -> GraphError {
    GraphError::Store(e.to_string())
}

fn parse(json: String) -> Result<Checkpoint> {
    serde_json::from_str(&json).map_err(|e| GraphError::Store(format!("corrupt checkpoint: {e}")))
}

impl SqliteCheckpoints {
    /// Opens or creates the database at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::init(Connection::open(path).map_err(db)?)
    }

    /// A private in-memory database, for tests.
    pub fn in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory().map_err(db)?)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.busy_timeout(std::time::Duration::from_secs(10))
            .map_err(db)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             CREATE TABLE IF NOT EXISTS graph_checkpoints (
                 scope TEXT NOT NULL,
                 thread TEXT NOT NULL,
                 seq INTEGER NOT NULL,
                 id TEXT NOT NULL,
                 data TEXT NOT NULL,
                 PRIMARY KEY (scope, thread, seq)
             );
             CREATE UNIQUE INDEX IF NOT EXISTS graph_checkpoints_id ON graph_checkpoints (scope, thread, id);",
        )
        .map_err(db)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    async fn blocking<T, F>(&self, f: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&Connection) -> Result<T> + Send + 'static,
    {
        let conn = self.conn.clone();
        tokio::task::spawn_blocking(move || f(&conn.lock().unwrap_or_else(|e| e.into_inner())))
            .await
            .map_err(|e| GraphError::Store(format!("database task failed: {e}")))?
    }
}

#[async_trait]
impl CheckpointStore for SqliteCheckpoints {
    async fn put(&self, key: &ThreadKey, cp: &Checkpoint) -> Result<()> {
        let data = serde_json::to_string(cp).map_err(db)?;
        let (scope, thread, seq, id) = (
            key.scope(),
            key.thread.clone(),
            cp.seq as i64,
            cp.id.clone(),
        );
        self.blocking(move |c| {
            // one statement, so atomic: a row with this seq is only replaced if it is the same checkpoint
            let n = c
                .execute(
                    "INSERT INTO graph_checkpoints (scope, thread, seq, id, data) VALUES (?1, ?2, ?3, ?4, ?5)
                     ON CONFLICT (scope, thread, seq) DO UPDATE SET data = excluded.data WHERE id = excluded.id",
                    params![scope, thread, seq, id, data],
                )
                .map_err(db)?;
            if n == 0 {
                return Err(GraphError::Concurrent);
            }
            Ok(())
        })
        .await
    }

    async fn get(&self, key: &ThreadKey, id: Option<&str>) -> Result<Option<Checkpoint>> {
        let (scope, thread, id) = (key.scope(), key.thread.clone(), id.map(String::from));
        self.blocking(move |c| {
            c.query_row(
                "SELECT data FROM graph_checkpoints WHERE scope = ?1 AND thread = ?2 AND (?3 IS NULL OR id = ?3)
                 ORDER BY seq DESC LIMIT 1",
                params![scope, thread, id],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .map_err(db)?
            .map(parse)
            .transpose()
        })
        .await
    }

    async fn list(
        &self,
        key: &ThreadKey,
        before: Option<u64>,
        limit: usize,
    ) -> Result<Vec<Checkpoint>> {
        let (scope, thread) = (key.scope(), key.thread.clone());
        let before = before.map_or(i64::MAX, |b| b.min(i64::MAX as u64) as i64);
        let limit = limit.min(i64::MAX as usize) as i64;
        self.blocking(move |c| {
            let mut s = c
                .prepare(
                    "SELECT data FROM graph_checkpoints WHERE scope = ?1 AND thread = ?2 AND seq < ?3
                     ORDER BY seq DESC LIMIT ?4",
                )
                .map_err(db)?;
            let rows = s
                .query_map(params![scope, thread, before, limit], |r| {
                    r.get::<_, String>(0)
                })
                .map_err(db)?;
            rows.map(|r| parse(r.map_err(db)?)).collect()
        })
        .await
    }

    async fn delete_after(&self, key: &ThreadKey, seq: u64) -> Result<u64> {
        let (scope, thread) = (key.scope(), key.thread.clone());
        let seq = seq.min(i64::MAX as u64) as i64;
        self.blocking(move |c| {
            c.execute(
                "DELETE FROM graph_checkpoints WHERE scope = ?1 AND thread = ?2 AND seq > ?3",
                params![scope, thread, seq],
            )
            .map(|n| n as u64)
            .map_err(db)
        })
        .await
    }

    async fn delete_thread(&self, key: &ThreadKey) -> Result<bool> {
        let (scope, thread) = (key.scope(), key.thread.clone());
        self.blocking(move |c| {
            c.execute(
                "DELETE FROM graph_checkpoints WHERE scope = ?1 AND thread = ?2",
                params![scope, thread],
            )
            .map(|n| n > 0)
            .map_err(db)
        })
        .await
    }

    async fn threads(
        &self,
        scope: &ThreadKey,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<String>> {
        let (scope, after) = (scope.scope(), after.map(String::from));
        let limit = limit.min(i64::MAX as usize) as i64;
        self.blocking(move |c| {
            let mut s = c
                .prepare(
                    "SELECT DISTINCT thread FROM graph_checkpoints
                     WHERE scope = ?1 AND (?2 IS NULL OR thread > ?2) ORDER BY thread LIMIT ?3",
                )
                .map_err(db)?;
            let rows = s
                .query_map(params![scope, after, limit], |r| r.get(0))
                .map_err(db)?;
            rows.map(|r| r.map_err(db)).collect()
        })
        .await
    }
}
