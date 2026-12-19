use async_trait::async_trait;
use ruxiq_agent::{AgentError, RunState, RunStore};
use tokio_postgres::types::Json;

use crate::PostgresStore;

type Result<T> = std::result::Result<T, AgentError>;

fn err(e: impl crate::Describe) -> AgentError {
    AgentError::Store(e.describe())
}

#[async_trait]
impl RunStore for PostgresStore {
    async fn save(&self, state: &RunState) -> Result<()> {
        let c = self.client().await.map_err(err)?;
        c.execute(
            "INSERT INTO ruxiq_runs (id, data, updated_at) VALUES ($1, $2, now()) ON CONFLICT (id) DO UPDATE SET data = EXCLUDED.data, updated_at = now()",
            &[&state.run_id, &Json(state)],
        )
        .await
        .map_err(err)?;
        Ok(())
    }

    async fn load(&self, run_id: &str) -> Result<Option<RunState>> {
        let c = self.client().await.map_err(err)?;
        let row = c
            .query_opt("SELECT data FROM ruxiq_runs WHERE id = $1", &[&run_id])
            .await
            .map_err(err)?;
        row.map(|r| r.get::<_, Json<RunState>>(0).0)
            .map(Ok)
            .transpose()
    }

    async fn delete(&self, run_id: &str) -> Result<bool> {
        let c = self.client().await.map_err(err)?;
        c.execute(
            "DELETE FROM ruxiq_run_cancels WHERE run_id = $1",
            &[&run_id],
        )
        .await
        .map_err(err)?;
        Ok(
            c.execute("DELETE FROM ruxiq_runs WHERE id = $1", &[&run_id])
                .await
                .map_err(err)?
                > 0,
        )
    }

    async fn list(&self) -> Result<Vec<String>> {
        let c = self.client().await.map_err(err)?;
        let rows = c
            .query("SELECT id FROM ruxiq_runs ORDER BY id", &[])
            .await
            .map_err(err)?;
        Ok(rows.into_iter().map(|r| r.get(0)).collect())
    }

    async fn request_cancel(&self, run_id: &str) -> Result<bool> {
        let c = self.client().await.map_err(err)?;
        c.execute(
            "INSERT INTO ruxiq_run_cancels (run_id) VALUES ($1) ON CONFLICT (run_id) DO NOTHING",
            &[&run_id],
        )
        .await
        .map_err(err)?;
        Ok(true)
    }

    async fn take_cancel_request(&self, run_id: &str) -> Result<bool> {
        let c = self.client().await.map_err(err)?;
        Ok(c.execute(
            "DELETE FROM ruxiq_run_cancels WHERE run_id = $1",
            &[&run_id],
        )
        .await
        .map_err(err)?
            > 0)
    }
}
