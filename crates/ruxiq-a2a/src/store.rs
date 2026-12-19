//! Where an [`A2aServer`](crate::A2aServer) keeps tasks and conversations.

use std::collections::{HashMap, VecDeque};

use async_trait::async_trait;
use ruxiq_agent::{RunOwner, RunState};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use crate::error::A2aError;
use crate::types::Task;

type Result<T> = std::result::Result<T, A2aError>;

/// A task and who may see it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TaskRecord {
    /// The task.
    pub task: Task,
    /// Who started the task; `None` for anonymous callers.
    pub owner: Option<RunOwner>,
}

impl TaskRecord {
    /// A record of `task` owned by `owner`.
    pub fn new(task: Task, owner: Option<RunOwner>) -> Self {
        Self { task, owner }
    }
}

/// Keeps tasks (with their history and owner) and the conversation of each context, so a server can restart, or
/// several can share one store, without losing them. `ruxiq_testkit::conformance::task_store` checks the behaviour.
///
/// What stays in the server process: the controls of running tasks. A task can be cancelled only by the instance
/// running it.
#[async_trait]
pub trait TaskStore: Send + Sync {
    /// Saves a task, replacing the one with its id. A new id counts as the newest task.
    async fn put_task(&self, record: &TaskRecord) -> Result<()>;

    /// Loads the task `id`.
    async fn get_task(&self, id: &str) -> Result<Option<TaskRecord>>;

    /// Stores a context's conversation, replacing what was there.
    async fn put_context(&self, context_id: &str, state: &RunState) -> Result<()>;

    /// Removes and returns a context's conversation, atomically: of callers racing for one context, one gets it.
    async fn take_context(&self, context_id: &str) -> Result<Option<RunState>>;

    /// Keeps at most `keep` tasks, dropping finished ones (completed, canceled, failed, rejected) first, oldest first,
    /// and unfinished ones only if there are still too many; then drops the conversations of contexts no kept task
    /// belongs to. Returns how many tasks were dropped.
    async fn prune(&self, keep: usize) -> Result<usize>;
}

#[derive(Default)]
struct Inner {
    tasks: HashMap<String, TaskRecord>,
    order: VecDeque<String>,
    contexts: HashMap<String, RunState>,
}

/// Tasks in process memory: the default. Lost on restart.
#[derive(Default)]
pub struct InMemoryTasks {
    inner: Mutex<Inner>,
}

impl InMemoryTasks {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl TaskStore for InMemoryTasks {
    async fn put_task(&self, record: &TaskRecord) -> Result<()> {
        let mut g = self.inner.lock().await;
        if g.tasks
            .insert(record.task.id.clone(), record.clone())
            .is_none()
        {
            g.order.push_back(record.task.id.clone());
        }
        Ok(())
    }

    async fn get_task(&self, id: &str) -> Result<Option<TaskRecord>> {
        Ok(self.inner.lock().await.tasks.get(id).cloned())
    }

    async fn put_context(&self, context_id: &str, state: &RunState) -> Result<()> {
        self.inner
            .lock()
            .await
            .contexts
            .insert(context_id.to_string(), state.clone());
        Ok(())
    }

    async fn take_context(&self, context_id: &str) -> Result<Option<RunState>> {
        Ok(self.inner.lock().await.contexts.remove(context_id))
    }

    async fn prune(&self, keep: usize) -> Result<usize> {
        let mut g = self.inner.lock().await;
        let excess = g.tasks.len().saturating_sub(keep);
        if excess == 0 {
            return Ok(0);
        }
        // finished tasks go first, oldest first; unfinished ones only if that is not enough
        let finished = |g: &Inner, id: &String| {
            g.tasks
                .get(id)
                .is_some_and(|r| r.task.status.state.is_terminal())
        };
        let mut victims: Vec<String> = g
            .order
            .iter()
            .filter(|id| finished(&g, id))
            .cloned()
            .collect();
        victims.extend(g.order.iter().filter(|id| !finished(&g, id)).cloned());
        victims.truncate(excess);
        let mut dropped = 0;
        for old in victims {
            g.order.retain(|id| *id != old);
            if let Some(r) = g.tasks.remove(&old) {
                dropped += 1;
                let ctx = r.task.context_id;
                if !g.tasks.values().any(|t| t.task.context_id == ctx) {
                    g.contexts.remove(&ctx);
                }
            }
        }
        Ok(dropped)
    }
}

#[cfg(feature = "sqlite")]
pub use sqlite::SqliteTasks;

#[cfg(feature = "sqlite")]
mod sqlite {
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use rusqlite::{Connection, OptionalExtension, params};
    use ruxiq_agent::RunState;

    use super::{Result, TaskRecord, TaskStore};
    use crate::error::A2aError;

    fn err(e: impl std::fmt::Display) -> A2aError {
        A2aError::Store(e.to_string())
    }

    /// Tasks in a SQLite file, so they survive restarts. Processes on one machine may share the file.
    #[derive(Clone)]
    pub struct SqliteTasks {
        conn: Arc<Mutex<Connection>>,
    }

    impl SqliteTasks {
        /// Opens or creates the database at `path`.
        pub fn open(path: impl AsRef<Path>) -> Result<Self> {
            Self::init(Connection::open(path).map_err(err)?)
        }

        /// A private in-memory database, for tests.
        pub fn in_memory() -> Result<Self> {
            Self::init(Connection::open_in_memory().map_err(err)?)
        }

        fn init(conn: Connection) -> Result<Self> {
            conn.busy_timeout(std::time::Duration::from_secs(10))
                .map_err(err)?;
            conn.execute_batch(
                "PRAGMA journal_mode = WAL;
                 PRAGMA synchronous = NORMAL;
                 CREATE TABLE IF NOT EXISTS ruxiq_a2a_tasks (
                     seq INTEGER PRIMARY KEY AUTOINCREMENT,
                     id TEXT NOT NULL UNIQUE,
                     context_id TEXT NOT NULL,
                     data TEXT NOT NULL
                 );
                 CREATE INDEX IF NOT EXISTS ruxiq_a2a_tasks_context ON ruxiq_a2a_tasks (context_id);
                 CREATE TABLE IF NOT EXISTS ruxiq_a2a_contexts (id TEXT PRIMARY KEY, data TEXT NOT NULL);",
            )
            .map_err(err)?;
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
                f(&mut conn.lock().unwrap_or_else(|e| e.into_inner()))
            })
            .await
            .map_err(|e| A2aError::Store(format!("database task failed: {e}")))?
        }
    }

    #[async_trait]
    impl TaskStore for SqliteTasks {
        async fn put_task(&self, record: &TaskRecord) -> Result<()> {
            let data = serde_json::to_string(record).map_err(err)?;
            let (id, ctx) = (record.task.id.clone(), record.task.context_id.clone());
            self.blocking(move |c| {
                c.execute(
                    "INSERT INTO ruxiq_a2a_tasks (id, context_id, data) VALUES (?1, ?2, ?3)
                     ON CONFLICT (id) DO UPDATE SET context_id = excluded.context_id, data = excluded.data",
                    params![id, ctx, data],
                )
                .map_err(err)?;
                Ok(())
            })
            .await
        }

        async fn get_task(&self, id: &str) -> Result<Option<TaskRecord>> {
            let id = id.to_string();
            self.blocking(move |c| {
                c.query_row(
                    "SELECT data FROM ruxiq_a2a_tasks WHERE id = ?1",
                    params![id],
                    |r| r.get::<_, String>(0),
                )
                .optional()
                .map_err(err)?
                .map(|d| serde_json::from_str(&d).map_err(err))
                .transpose()
            })
            .await
        }

        async fn put_context(&self, context_id: &str, state: &RunState) -> Result<()> {
            let (id, data) = (
                context_id.to_string(),
                serde_json::to_string(state).map_err(err)?,
            );
            self.blocking(move |c| {
                c.execute(
                    "INSERT INTO ruxiq_a2a_contexts (id, data) VALUES (?1, ?2)
                     ON CONFLICT (id) DO UPDATE SET data = excluded.data",
                    params![id, data],
                )
                .map_err(err)?;
                Ok(())
            })
            .await
        }

        async fn take_context(&self, context_id: &str) -> Result<Option<RunState>> {
            let id = context_id.to_string();
            self.blocking(move |c| {
                c.query_row(
                    "DELETE FROM ruxiq_a2a_contexts WHERE id = ?1 RETURNING data",
                    params![id],
                    |r| r.get::<_, String>(0),
                )
                .optional()
                .map_err(err)?
                .map(|d| serde_json::from_str(&d).map_err(err))
                .transpose()
            })
            .await
        }

        async fn prune(&self, keep: usize) -> Result<usize> {
            let keep = i64::try_from(keep).unwrap_or(i64::MAX);
            self.blocking(move |c| {
                let tx = c
                    .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
                    .map_err(err)?;
                let n = tx
                    .execute(
                        "DELETE FROM ruxiq_a2a_tasks WHERE seq IN
                             (SELECT seq FROM ruxiq_a2a_tasks
                              ORDER BY json_extract(data, '$.task.status.state')
                                         IN ('completed', 'canceled', 'failed', 'rejected') DESC,
                                       seq ASC
                              LIMIT max((SELECT COUNT(*) FROM ruxiq_a2a_tasks) - ?1, 0))",
                        params![keep],
                    )
                    .map_err(err)?;
                if n > 0 {
                    tx.execute(
                        "DELETE FROM ruxiq_a2a_contexts WHERE id NOT IN (SELECT context_id FROM ruxiq_a2a_tasks)",
                        [],
                    )
                    .map_err(err)?;
                }
                tx.commit().map_err(err)?;
                Ok(n)
            })
            .await
        }
    }
}
