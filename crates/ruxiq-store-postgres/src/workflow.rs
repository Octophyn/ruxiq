use async_trait::async_trait;
use ruxiq_workflow::{StateStore, WorkflowError, WorkflowState};
use tokio_postgres::types::Json;

use crate::PostgresStore;

type Result<T> = std::result::Result<T, WorkflowError>;

fn err(e: impl crate::Describe) -> WorkflowError {
    WorkflowError::Store(e.describe())
}

#[async_trait]
impl StateStore for PostgresStore {
    async fn save(&self, state: &WorkflowState) -> Result<()> {
        let c = self.client().await.map_err(err)?;
        c.execute(
            "INSERT INTO ruxiq_workflow_states (id, data) VALUES ($1, $2) ON CONFLICT (id) DO UPDATE SET data = EXCLUDED.data",
            &[&state.run_id, &Json(state)],
        )
        .await
        .map_err(err)?;
        Ok(())
    }

    async fn load(&self, run_id: &str) -> Result<Option<WorkflowState>> {
        let c = self.client().await.map_err(err)?;
        let row = c
            .query_opt(
                "SELECT data FROM ruxiq_workflow_states WHERE id = $1",
                &[&run_id],
            )
            .await
            .map_err(err)?;
        Ok(row.map(|r| r.get::<_, Json<WorkflowState>>(0).0))
    }

    async fn list(&self) -> Result<Vec<String>> {
        let c = self.client().await.map_err(err)?;
        let rows = c
            .query("SELECT id FROM ruxiq_workflow_states ORDER BY id", &[])
            .await
            .map_err(err)?;
        Ok(rows.into_iter().map(|r| r.get(0)).collect())
    }
}
