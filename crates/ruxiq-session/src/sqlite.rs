use std::path::Path;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use serde_json::{Map, Value};

use crate::error::{Result, SessionError, store};
use crate::session::{
    Commit, ScopedDelta, Session, SessionEvent, SessionInfo, SessionKey, SessionOwner, apply_delta,
    merged_state, now_ms,
};
use crate::store::SessionStore;

/// Sessions in a SQLite file, so they survive restarts. Processes on one machine may share the file.
#[derive(Clone)]
pub struct SqliteSessions {
    conn: Arc<Mutex<Connection>>,
}

fn parse<T: serde::de::DeserializeOwned>(json: &str) -> Result<T> {
    serde_json::from_str(json)
        .map_err(|e| SessionError::Store(format!("corrupt session data: {e}")))
}

fn int(n: u64) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

impl SqliteSessions {
    /// Opens or creates the database at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::init(Connection::open(path).map_err(store)?)
    }

    /// A private in-memory database, for tests.
    pub fn in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory().map_err(store)?)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.busy_timeout(std::time::Duration::from_secs(10))
            .map_err(store)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             CREATE TABLE IF NOT EXISTS ruxiq_sessions (
                 tenant TEXT NOT NULL, app TEXT NOT NULL, user_id TEXT NOT NULL, id TEXT NOT NULL,
                 version INTEGER NOT NULL, state TEXT NOT NULL, run TEXT,
                 created_ms INTEGER NOT NULL, updated_ms INTEGER NOT NULL,
                 PRIMARY KEY (tenant, app, user_id, id)
             );
             CREATE TABLE IF NOT EXISTS ruxiq_session_events (
                 seq INTEGER PRIMARY KEY AUTOINCREMENT,
                 tenant TEXT NOT NULL, app TEXT NOT NULL, user_id TEXT NOT NULL, session TEXT NOT NULL,
                 data TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS ruxiq_session_events_by_session
                 ON ruxiq_session_events (tenant, app, user_id, session, seq);
             -- shared state: user_id '' is the app's, anything else that user's
             CREATE TABLE IF NOT EXISTS ruxiq_session_scopes (
                 tenant TEXT NOT NULL, app TEXT NOT NULL, user_id TEXT NOT NULL, data TEXT NOT NULL,
                 PRIMARY KEY (tenant, app, user_id)
             );",
        )
        .map_err(store)?;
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
        tokio::task::spawn_blocking(move || f(&mut conn.lock().unwrap_or_else(|e| e.into_inner())))
            .await
            .map_err(|e| SessionError::Store(format!("database task failed: {e}")))?
    }
}

fn scope_state(c: &Connection, k: &SessionKey, user: &str) -> Result<Map<String, Value>> {
    c.query_row(
        "SELECT data FROM ruxiq_session_scopes WHERE tenant = ?1 AND app = ?2 AND user_id = ?3",
        params![k.tenant, k.app, user],
        |r| r.get::<_, String>(0),
    )
    .optional()
    .map_err(store)?
    .map_or_else(|| Ok(Map::new()), |s| parse(&s))
}

fn update_scope(
    tx: &Transaction<'_>,
    k: &SessionKey,
    user: &str,
    delta: &Map<String, Value>,
) -> Result<()> {
    if delta.is_empty() {
        return Ok(());
    }
    let mut data = scope_state(tx, k, user)?;
    apply_delta(&mut data, delta);
    tx.execute(
        "INSERT INTO ruxiq_session_scopes (tenant, app, user_id, data) VALUES (?1, ?2, ?3, ?4)
         ON CONFLICT (tenant, app, user_id) DO UPDATE SET data = excluded.data",
        params![k.tenant, k.app, user, Value::Object(data).to_string()],
    )
    .map_err(store)?;
    Ok(())
}

fn read(c: &Connection, k: &SessionKey, recent: Option<usize>) -> Result<Option<Session>> {
    let row = c
        .query_row(
            "SELECT version, state, run, created_ms, updated_ms FROM ruxiq_sessions
             WHERE tenant = ?1 AND app = ?2 AND user_id = ?3 AND id = ?4",
            params![k.tenant, k.app, k.user, k.id],
            |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, i64>(3)?,
                    r.get::<_, i64>(4)?,
                ))
            },
        )
        .optional()
        .map_err(store)?;
    let Some((version, state, run, created, updated)) = row else {
        return Ok(None);
    };
    let limit = recent.map_or(i64::MAX, |n| int(n as u64));
    let mut s = c
        .prepare(
            "SELECT data FROM (SELECT seq, data FROM ruxiq_session_events
                 WHERE tenant = ?1 AND app = ?2 AND user_id = ?3 AND session = ?4 ORDER BY seq DESC LIMIT ?5)
             ORDER BY seq",
        )
        .map_err(store)?;
    let events = s
        .query_map(params![k.tenant, k.app, k.user, k.id, limit], |r| {
            r.get::<_, String>(0)
        })
        .map_err(store)?
        .map(|r| parse::<SessionEvent>(&r.map_err(store)?))
        .collect::<Result<Vec<_>>>()?;
    let own: Map<String, Value> = parse(&state)?;
    let app = scope_state(c, k, "")?;
    let user = scope_state(c, k, &k.user)?;
    Ok(Some(Session {
        key: k.clone(),
        version: version as u64,
        state: merged_state(&own, &app, &user),
        events,
        run: run.as_deref().map(parse).transpose()?,
        created_ms: created as u64,
        updated_ms: updated as u64,
    }))
}

#[async_trait]
impl SessionStore for SqliteSessions {
    async fn create(&self, key: &SessionKey, state: Map<String, Value>) -> Result<Session> {
        key.validate()?;
        let k = key.clone();
        self.blocking(move |c| {
            let tx = c.transaction_with_behavior(TransactionBehavior::Immediate).map_err(store)?;
            let d = ScopedDelta::split(&state);
            let mut own = Map::new();
            apply_delta(&mut own, &d.session);
            let now = int(now_ms());
            let n = tx
                .execute(
                    "INSERT INTO ruxiq_sessions (tenant, app, user_id, id, version, state, run, created_ms, updated_ms)
                     VALUES (?1, ?2, ?3, ?4, 1, ?5, NULL, ?6, ?6) ON CONFLICT DO NOTHING",
                    params![k.tenant, k.app, k.user, k.id, Value::Object(own).to_string(), now],
                )
                .map_err(store)?;
            if n == 0 {
                return Err(SessionError::Exists(k.id.clone()));
            }
            update_scope(&tx, &k, "", &d.app)?;
            update_scope(&tx, &k, &k.user, &d.user)?;
            let s = read(&tx, &k, Some(0))?.ok_or_else(|| store("session vanished"))?;
            tx.commit().map_err(store)?;
            Ok(s)
        })
        .await
    }

    async fn get(&self, key: &SessionKey, recent_events: Option<usize>) -> Result<Option<Session>> {
        let k = key.clone();
        self.blocking(move |c| read(c, &k, recent_events)).await
    }

    async fn list(&self, owner: &SessionOwner) -> Result<Vec<SessionInfo>> {
        let o = owner.clone();
        self.blocking(move |c| {
            let mut s = c
                .prepare(
                    "SELECT id, version, created_ms, updated_ms FROM ruxiq_sessions
                     WHERE tenant = ?1 AND app = ?2 AND user_id = ?3 ORDER BY updated_ms DESC, id",
                )
                .map_err(store)?;
            let rows = s
                .query_map(params![o.tenant, o.app, o.user], |r| {
                    Ok(SessionInfo::new(
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)? as u64,
                        r.get::<_, i64>(2)? as u64,
                        r.get::<_, i64>(3)? as u64,
                    ))
                })
                .map_err(store)?;
            rows.map(|r| r.map_err(store)).collect()
        })
        .await
    }

    async fn delete(&self, key: &SessionKey) -> Result<bool> {
        let k = key.clone();
        self.blocking(move |c| {
            let tx = c.transaction_with_behavior(TransactionBehavior::Immediate).map_err(store)?;
            tx.execute(
                "DELETE FROM ruxiq_session_events WHERE tenant = ?1 AND app = ?2 AND user_id = ?3 AND session = ?4",
                params![k.tenant, k.app, k.user, k.id],
            )
            .map_err(store)?;
            let n = tx
                .execute(
                    "DELETE FROM ruxiq_sessions WHERE tenant = ?1 AND app = ?2 AND user_id = ?3 AND id = ?4",
                    params![k.tenant, k.app, k.user, k.id],
                )
                .map_err(store)?;
            tx.commit().map_err(store)?;
            Ok(n > 0)
        })
        .await
    }

    async fn commit(&self, key: &SessionKey, commit: Commit) -> Result<u64> {
        let k = key.clone();
        self.blocking(move |c| {
            let tx = c.transaction_with_behavior(TransactionBehavior::Immediate).map_err(store)?;
            let row = tx
                .query_row(
                    "SELECT version, state FROM ruxiq_sessions WHERE tenant = ?1 AND app = ?2 AND user_id = ?3 AND id = ?4",
                    params![k.tenant, k.app, k.user, k.id],
                    |r| Ok((r.get::<_, i64>(0)? as u64, r.get::<_, String>(1)?)),
                )
                .optional()
                .map_err(store)?;
            let Some((version, state)) = row else {
                return Err(SessionError::NotFound(k.id.clone()));
            };
            if version != commit.expected_version {
                return Err(SessionError::Conflict {
                    id: k.id.clone(),
                    expected: commit.expected_version,
                    actual: version,
                });
            }
            let d = ScopedDelta::split(&commit.state_delta);
            let mut own: Map<String, Value> = parse(&state)?;
            apply_delta(&mut own, &d.session);
            update_scope(&tx, &k, "", &d.app)?;
            update_scope(&tx, &k, &k.user, &d.user)?;
            for e in &commit.events {
                tx.execute(
                    "INSERT INTO ruxiq_session_events (tenant, app, user_id, session, data) VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![k.tenant, k.app, k.user, k.id, serde_json::to_string(e).map_err(store)?],
                )
                .map_err(store)?;
            }
            let run = commit.run.as_ref().map(serde_json::to_string).transpose().map_err(store)?;
            tx.execute(
                "UPDATE ruxiq_sessions SET version = version + 1, state = ?5, run = COALESCE(?6, run),
                     updated_ms = MAX(updated_ms, ?7)
                 WHERE tenant = ?1 AND app = ?2 AND user_id = ?3 AND id = ?4",
                params![k.tenant, k.app, k.user, k.id, Value::Object(own).to_string(), run, int(now_ms())],
            )
            .map_err(store)?;
            tx.commit().map_err(store)?;
            Ok(version + 1)
        })
        .await
    }
}
