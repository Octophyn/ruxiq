use async_trait::async_trait;
use ruxiq_a2a::{A2aError, TaskRecord, TaskStore};
use ruxiq_agent::RunState;
use tokio_postgres::types::Json;

use crate::PostgresStore;

type Result<T> = std::result::Result<T, A2aError>;

fn err(e: impl crate::Describe) -> A2aError {
    A2aError::Store(e.describe())
}

/// A2A tasks and conversations in PostgreSQL (tables `ruxiq_a2a_tasks`, `ruxiq_a2a_contexts`), so several server
/// instances share them and they survive restarts.
#[async_trait]
impl TaskStore for PostgresStore {
    async fn put_task(&self, record: &TaskRecord) -> Result<()> {
        let c = self.client().await.map_err(err)?;
        c.execute(
            "INSERT INTO ruxiq_a2a_tasks (id, context_id, data) VALUES ($1, $2, $3)
             ON CONFLICT (id) DO UPDATE SET context_id = EXCLUDED.context_id, data = EXCLUDED.data",
            &[&record.task.id, &record.task.context_id, &Json(record)],
        )
        .await
        .map_err(err)?;
        Ok(())
    }

    async fn get_task(&self, id: &str) -> Result<Option<TaskRecord>> {
        let c = self.client().await.map_err(err)?;
        c.query_opt("SELECT data FROM ruxiq_a2a_tasks WHERE id = $1", &[&id])
            .await
            .map_err(err)?
            .map(|r| {
                r.try_get::<_, Json<TaskRecord>>(0)
                    .map(|j| j.0)
                    .map_err(err)
            })
            .transpose()
    }

    async fn put_context(&self, context_id: &str, state: &RunState) -> Result<()> {
        let c = self.client().await.map_err(err)?;
        c.execute(
            "INSERT INTO ruxiq_a2a_contexts (id, data) VALUES ($1, $2)
             ON CONFLICT (id) DO UPDATE SET data = EXCLUDED.data",
            &[&context_id, &Json(state)],
        )
        .await
        .map_err(err)?;
        Ok(())
    }

    async fn take_context(&self, context_id: &str) -> Result<Option<RunState>> {
        let c = self.client().await.map_err(err)?;
        c.query_opt(
            "DELETE FROM ruxiq_a2a_contexts WHERE id = $1 RETURNING data",
            &[&context_id],
        )
        .await
        .map_err(err)?
        .map(|r| r.try_get::<_, Json<RunState>>(0).map(|j| j.0).map_err(err))
        .transpose()
    }

    async fn prune(&self, keep: usize) -> Result<usize> {
        let keep = i64::try_from(keep).unwrap_or(i64::MAX);
        let mut c = self.client().await.map_err(err)?;
        let tx = c.transaction().await.map_err(err)?;
        let n = tx
            .execute(
                "DELETE FROM ruxiq_a2a_tasks WHERE seq IN (
                     SELECT seq FROM ruxiq_a2a_tasks
                     ORDER BY (data->'task'->'status'->>'state')
                                IN ('completed', 'canceled', 'failed', 'rejected') DESC,
                              seq ASC
                     LIMIT GREATEST((SELECT COUNT(*) FROM ruxiq_a2a_tasks) - $1, 0))",
                &[&keep],
            )
            .await
            .map_err(err)?;
        if n > 0 {
            tx.execute(
                "DELETE FROM ruxiq_a2a_contexts c WHERE NOT EXISTS (SELECT 1 FROM ruxiq_a2a_tasks t WHERE t.context_id = c.id)",
                &[],
            )
            .await
            .map_err(err)?;
        }
        tx.commit().await.map_err(err)?;
        Ok(n as usize)
    }
}
