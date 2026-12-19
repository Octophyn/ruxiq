use std::path::Path;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use rusqlite::{Connection, OptionalExtension, params};

use crate::error::{MemoryError, Result};
use crate::model::{Memory, Scope};
use crate::store::MemoryStore;

/// Memories in a SQLite file, so they survive restarts. Safe to share between tasks.
///
/// Each memory is a JSON document with a few indexed columns beside it. Database
/// work runs on blocking threads, never on the async runtime.
#[derive(Clone)]
pub struct SqliteStore {
    conn: Arc<Mutex<Connection>>,
}

fn db<E: std::fmt::Display>(e: E) -> MemoryError {
    MemoryError::Store(e.to_string())
}

impl SqliteStore {
    /// Opens or creates the database at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::init(Connection::open(path).map_err(db)?)
    }

    /// A private in-memory database, for tests.
    pub fn in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory().map_err(db)?)
    }

    fn init(conn: Connection) -> Result<Self> {
        // another connection to the same file (a vector store and a keyword index sharing it) waits, not fails
        conn.busy_timeout(std::time::Duration::from_secs(10))
            .map_err(db)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             -- forgotten and erased memories are overwritten on disk, not just unlinked
             PRAGMA secure_delete = ON;
             CREATE TABLE IF NOT EXISTS memories (
                 tenant TEXT NOT NULL,
                 id TEXT NOT NULL,
                 expires_at INTEGER,
                 data TEXT NOT NULL,
                 PRIMARY KEY (tenant, id)
             );
             CREATE INDEX IF NOT EXISTS memories_expiry ON memories (tenant, expires_at);",
        )
        .map_err(db)?;
        // the scope as `type:id`, computed from the stored JSON (so existing rows need no rewrite) and indexed,
        // so `remember` and `recall` read the scopes involved instead of the whole tenant
        let has_scope_key: bool = conn
            .query_row(
                "SELECT count(*) FROM pragma_table_xinfo('memories') WHERE name = 'scope_key'",
                [],
                |r| r.get::<_, i64>(0),
            )
            .map_err(db)?
            > 0;
        if !has_scope_key {
            conn.execute_batch(
                "ALTER TABLE memories ADD COLUMN scope_key TEXT GENERATED ALWAYS AS
                     (json_extract(data, '$.scope.type') || ':' || coalesce(json_extract(data, '$.scope.id'), '')) VIRTUAL;",
            )
            .map_err(db)?;
        }
        conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS memories_scope ON memories (tenant, scope_key);",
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
        tokio::task::spawn_blocking(move || {
            let guard = conn
                .lock()
                .map_err(|_| MemoryError::Store("lock poisoned".into()))?;
            f(&guard)
        })
        .await
        .map_err(|e| MemoryError::Store(format!("database task failed: {e}")))?
    }
}

fn parse(json: String) -> Result<Memory> {
    serde_json::from_str(&json)
        .map_err(|e| MemoryError::Store(format!("corrupt memory record: {e}")))
}

#[async_trait]
impl MemoryStore for SqliteStore {
    async fn put(&self, memory: Memory) -> Result<()> {
        let data = serde_json::to_string(&memory).map_err(db)?;
        self.blocking(move |c| {
            c.execute(
                "INSERT INTO memories (tenant, id, expires_at, data) VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT (tenant, id) DO UPDATE SET expires_at = excluded.expires_at, data = excluded.data",
                params![memory.tenant, memory.id, memory.expires_at.map(|e| e as i64), data],
            )
            .map_err(db)?;
            Ok(())
        })
        .await
    }

    async fn get(&self, tenant: &str, id: &str) -> Result<Option<Memory>> {
        let (tenant, id) = (tenant.to_string(), id.to_string());
        self.blocking(move |c| {
            c.query_row(
                "SELECT data FROM memories WHERE tenant = ?1 AND id = ?2",
                params![tenant, id],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .map_err(db)?
            .map(parse)
            .transpose()
        })
        .await
    }

    async fn remove(&self, tenant: &str, id: &str) -> Result<bool> {
        let (tenant, id) = (tenant.to_string(), id.to_string());
        self.blocking(move |c| {
            let removed = c
                .execute(
                    "DELETE FROM memories WHERE tenant = ?1 AND id = ?2",
                    params![tenant, id],
                )
                .map_err(db)?
                > 0;
            if removed {
                // the write-ahead log still holds the old page; fold it into the (zeroed) database file and empty it.
                // Best effort: a reader holding the log open makes this a no-op until the next removal.
                let _ = c.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()));
            }
            Ok(removed)
        })
        .await
    }

    async fn list_scopes(&self, tenant: &str, scopes: &[Scope]) -> Result<Vec<Memory>> {
        let tenant = tenant.to_string();
        let keys: Vec<String> = scopes.iter().map(Scope::storage_key).collect();
        self.blocking(move |c| {
            let mut stmt = c
                .prepare("SELECT data FROM memories WHERE tenant = ?1 AND scope_key IN (SELECT value FROM json_each(?2))")
                .map_err(db)?;
            let keys = serde_json::to_string(&keys).map_err(db)?;
            let rows = stmt
                .query_map(params![tenant, keys], |r| r.get::<_, String>(0))
                .map_err(db)?;
            rows.map(|r| parse(r.map_err(db)?)).collect()
        })
        .await
    }

    async fn list(&self, tenant: &str) -> Result<Vec<Memory>> {
        let tenant = tenant.to_string();
        self.blocking(move |c| {
            let mut stmt = c
                .prepare("SELECT data FROM memories WHERE tenant = ?1")
                .map_err(db)?;
            let rows = stmt
                .query_map(params![tenant], |r| r.get::<_, String>(0))
                .map_err(db)?;
            rows.map(|r| parse(r.map_err(db)?)).collect()
        })
        .await
    }
}
