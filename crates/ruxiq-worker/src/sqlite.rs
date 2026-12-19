use std::path::Path;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};

use crate::error::{QueueError, Result};
use crate::job::*;
use crate::store::{Eligible, JobStore, new_job, ops};

fn db<E: std::fmt::Display>(e: E) -> QueueError {
    QueueError::Store(e.to_string())
}

/// Jobs in a SQLite file: they survive restarts, and several processes can share one file (each claim is a
/// transaction, so a job still goes to one worker at a time). Indexed columns serve scheduling; the job itself is
/// kept as JSON.
#[derive(Clone)]
pub struct SqliteJobStore {
    conn: Arc<Mutex<Connection>>,
}

impl SqliteJobStore {
    /// Opens or creates the database at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::init(Connection::open(path).map_err(db)?)
    }

    /// A private in-memory database, for tests.
    pub fn in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory().map_err(db)?)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.busy_timeout(std::time::Duration::from_secs(5))
            .map_err(db)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             CREATE TABLE IF NOT EXISTS jobs (
                 id TEXT PRIMARY KEY,
                 status TEXT NOT NULL,
                 priority INTEGER NOT NULL,
                 due_ms INTEGER NOT NULL,
                 created_ms INTEGER NOT NULL,
                 finished_ms INTEGER,
                 idem TEXT UNIQUE,
                 data TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS jobs_due ON jobs (status, due_ms);",
        )
        .map_err(db)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Runs `f` inside a write transaction on a blocking thread.
    async fn tx<T, F>(&self, f: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&rusqlite::Transaction<'_>) -> Result<T> + Send + 'static,
    {
        let conn = self.conn.clone();
        tokio::task::spawn_blocking(move || {
            let mut guard = conn
                .lock()
                .map_err(|_| QueueError::Store("lock poisoned".into()))?;
            let tx = guard
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(db)?;
            let out = f(&tx)?;
            tx.commit().map_err(db)?;
            Ok(out)
        })
        .await
        .map_err(|e| QueueError::Store(format!("database task failed: {e}")))?
    }
}

fn status_str(s: JobStatus) -> &'static str {
    s.as_str()
}

/// The time the job next needs attention: when it may start, or when its lease ends.
fn due(j: &Job) -> u64 {
    match j.status {
        JobStatus::Running => j.lease_until_ms.unwrap_or(0),
        _ => j.run_at_ms,
    }
}

fn load(tx: &rusqlite::Transaction<'_>, id: &str) -> Result<Option<Job>> {
    tx.query_row("SELECT data FROM jobs WHERE id = ?1", params![id], |r| {
        r.get::<_, String>(0)
    })
    .optional()
    .map_err(db)?
    .map(|s| serde_json::from_str(&s).map_err(db))
    .transpose()
}

fn save(tx: &rusqlite::Transaction<'_>, j: &Job) -> Result<()> {
    tx.execute(
        "INSERT INTO jobs (id, status, priority, due_ms, created_ms, finished_ms, idem, data) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
         ON CONFLICT (id) DO UPDATE SET status = excluded.status, priority = excluded.priority, due_ms = excluded.due_ms, finished_ms = excluded.finished_ms, data = excluded.data",
        params![j.id, status_str(j.status), j.priority, due(j) as i64, j.created_ms as i64, j.finished_ms.map(|t| t as i64), j.idempotency_key, serde_json::to_string(j).map_err(db)?],
    )
    .map_err(db)?;
    Ok(())
}

/// Applies `f` to one job and saves it if `f` says it changed something.
fn modify<T>(
    tx: &rusqlite::Transaction<'_>,
    id: &str,
    f: impl FnOnce(&mut Job) -> (bool, T),
    missing: T,
) -> Result<T> {
    let Some(mut j) = load(tx, id)? else {
        return Ok(missing);
    };
    let (changed, out) = f(&mut j);
    if changed {
        save(tx, &j)?;
    }
    Ok(out)
}

#[async_trait]
impl JobStore for SqliteJobStore {
    async fn enqueue(&self, new: NewJob, now_ms: u64) -> Result<Job> {
        self.tx(move |tx| {
            if let Some(key) = &new.idempotency_key
                && let Some(s) = tx
                    .query_row("SELECT data FROM jobs WHERE idem = ?1", params![key], |r| {
                        r.get::<_, String>(0)
                    })
                    .optional()
                    .map_err(db)?
            {
                return serde_json::from_str(&s).map_err(db);
            }
            let job = new_job(new, now_ms);
            save(tx, &job)?;
            Ok(job)
        })
        .await
    }

    async fn claim(
        &self,
        worker: &str,
        now_ms: u64,
        lease_ms: u64,
        eligible: Eligible,
    ) -> Result<Option<Job>> {
        let worker = worker.to_string();
        self.tx(move |tx| {
            // walk every due job in claim order, a page at a time: refused jobs at the front (a
            // tenant at its limit, an agent this pool lacks) must not hide claimable ones behind them
            let mut after: Option<(i64, i64, i64, i64)> = None;
            loop {
                let rows: Vec<(i64, i64, i64, i64, String)> = {
                    let mut stmt = tx
                        .prepare_cached(
                            "SELECT priority, due_ms, created_ms, rowid, data FROM jobs
                             WHERE status IN ('queued', 'running') AND due_ms <= ?1
                               AND (?2 IS NULL OR priority < ?2
                                    OR (priority = ?2 AND (due_ms, created_ms, rowid) > (?3, ?4, ?5)))
                             ORDER BY priority DESC, due_ms ASC, created_ms ASC, rowid ASC LIMIT 200",
                        )
                        .map_err(db)?;
                    let (p, d, c, r) = match after {
                        Some((p, d, c, r)) => (Some(p), d, c, r),
                        None => (None, 0, 0, 0),
                    };
                    stmt.query_map(params![now_ms as i64, p, d, c, r], |r| {
                        Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
                    })
                    .map_err(db)?
                    .collect::<std::result::Result<_, _>>()
                    .map_err(db)?
                };
                let Some(last) = rows.last() else {
                    return Ok(None);
                };
                after = Some((last.0, last.1, last.2, last.3));
                for (.., data) in rows {
                    let mut j: Job = serde_json::from_str(&data).map_err(db)?;
                    if !ops::is_due(&j, now_ms) {
                        continue;
                    }
                    match ops::try_claim(&mut j, &worker, now_ms, lease_ms, eligible.as_ref()) {
                        Some(true) => {
                            save(tx, &j)?;
                            return Ok(Some(j));
                        }
                        Some(false) => save(tx, &j)?,
                        None => {}
                    }
                }
            }
        })
        .await
    }

    async fn heartbeat(&self, id: &str, worker: &str, now_ms: u64, lease_ms: u64) -> Result<Lease> {
        let (id, worker) = (id.to_string(), worker.to_string());
        self.tx(move |tx| {
            modify(
                tx,
                &id,
                |j| {
                    let l = ops::heartbeat(j, &worker, now_ms, lease_ms);
                    (l != Lease::Lost, l)
                },
                Lease::Lost,
            )
        })
        .await
    }

    async fn complete(
        &self,
        id: &str,
        worker: &str,
        result: JobResult,
        now_ms: u64,
    ) -> Result<bool> {
        let (id, worker) = (id.to_string(), worker.to_string());
        self.tx(move |tx| {
            modify(
                tx,
                &id,
                |j| {
                    let ok = ops::complete(j, &worker, result, now_ms);
                    (ok, ok)
                },
                false,
            )
        })
        .await
    }

    async fn fail(
        &self,
        id: &str,
        worker: &str,
        error: &str,
        retry_at_ms: Option<u64>,
        now_ms: u64,
    ) -> Result<bool> {
        let (id, worker, error) = (id.to_string(), worker.to_string(), error.to_string());
        self.tx(move |tx| {
            modify(
                tx,
                &id,
                |j| {
                    let ok = ops::fail(j, &worker, &error, retry_at_ms, now_ms);
                    (ok, ok)
                },
                false,
            )
        })
        .await
    }

    async fn release(&self, id: &str, worker: &str) -> Result<bool> {
        let (id, worker) = (id.to_string(), worker.to_string());
        self.tx(move |tx| {
            modify(
                tx,
                &id,
                |j| {
                    let ok = ops::release(j, &worker);
                    (ok, ok)
                },
                false,
            )
        })
        .await
    }

    async fn finish_cancelled(&self, id: &str, worker: &str, now_ms: u64) -> Result<bool> {
        let (id, worker) = (id.to_string(), worker.to_string());
        self.tx(move |tx| {
            modify(
                tx,
                &id,
                |j| {
                    let ok = ops::finish_cancelled(j, &worker, now_ms);
                    (ok, ok)
                },
                false,
            )
        })
        .await
    }

    async fn cancel(&self, id: &str, now_ms: u64) -> Result<bool> {
        let id = id.to_string();
        self.tx(move |tx| {
            modify(
                tx,
                &id,
                |j| {
                    let ok = ops::cancel(j, now_ms);
                    (ok, ok)
                },
                false,
            )
        })
        .await
    }

    async fn get(&self, id: &str) -> Result<Option<Job>> {
        let id = id.to_string();
        self.tx(move |tx| load(tx, &id)).await
    }

    async fn list(&self, status: Option<JobStatus>, limit: usize) -> Result<Vec<Job>> {
        self.tx(move |tx| {
            let mut stmt = tx.prepare("SELECT data FROM jobs WHERE (?1 IS NULL OR status = ?1) ORDER BY created_ms ASC, rowid ASC LIMIT ?2").map_err(db)?;
            let rows = stmt.query_map(params![status.map(status_str), limit as i64], |r| r.get::<_, String>(0)).map_err(db)?;
            rows.map(|r| serde_json::from_str(&r.map_err(db)?).map_err(db)).collect()
        })
        .await
    }

    async fn counts(&self) -> Result<Counts> {
        self.tx(|tx| {
            let mut c = Counts::default();
            let mut stmt = tx
                .prepare("SELECT status, count(*) FROM jobs GROUP BY status")
                .map_err(db)?;
            for r in stmt
                .query_map([], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize))
                })
                .map_err(db)?
            {
                let (s, n) = r.map_err(db)?;
                match s.as_str() {
                    "queued" => c.queued = n,
                    "running" => c.running = n,
                    "completed" => c.completed = n,
                    "dead" => c.dead = n,
                    "cancelled" => c.cancelled = n,
                    _ => {}
                }
            }
            Ok(c)
        })
        .await
    }

    async fn purge(&self, finished_before_ms: u64) -> Result<usize> {
        self.tx(move |tx| {
            tx.execute(
                "DELETE FROM jobs WHERE finished_ms IS NOT NULL AND finished_ms < ?1",
                params![finished_before_ms as i64],
            )
            .map_err(db)
        })
        .await
    }
}
