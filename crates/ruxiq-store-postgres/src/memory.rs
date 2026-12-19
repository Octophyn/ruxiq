use async_trait::async_trait;
use ruxiq_memory::{Memory, MemoryError, MemoryStore, Scope};
use tokio_postgres::types::Json;

use crate::PostgresStore;

type Result<T> = std::result::Result<T, MemoryError>;

fn err(e: impl crate::Describe) -> MemoryError {
    MemoryError::Store(e.describe())
}

#[async_trait]
impl MemoryStore for PostgresStore {
    async fn put(&self, memory: Memory) -> Result<()> {
        let c = self.client().await.map_err(err)?;
        c.execute(
            "INSERT INTO ruxiq_memories (tenant, id, data) VALUES ($1, $2, $3) ON CONFLICT (tenant, id) DO UPDATE SET data = EXCLUDED.data",
            &[&memory.tenant, &memory.id, &Json(&memory)],
        )
        .await
        .map_err(err)?;
        Ok(())
    }

    async fn get(&self, tenant: &str, id: &str) -> Result<Option<Memory>> {
        let c = self.client().await.map_err(err)?;
        let row = c
            .query_opt(
                "SELECT data FROM ruxiq_memories WHERE tenant = $1 AND id = $2",
                &[&tenant, &id],
            )
            .await
            .map_err(err)?;
        Ok(row.map(|r| r.get::<_, Json<Memory>>(0).0))
    }

    async fn remove(&self, tenant: &str, id: &str) -> Result<bool> {
        let c = self.client().await.map_err(err)?;
        Ok(c.execute(
            "DELETE FROM ruxiq_memories WHERE tenant = $1 AND id = $2",
            &[&tenant, &id],
        )
        .await
        .map_err(err)?
            > 0)
    }

    async fn list_scopes(&self, tenant: &str, scopes: &[Scope]) -> Result<Vec<Memory>> {
        let c = self.client().await.map_err(err)?;
        let keys: Vec<String> = scopes.iter().map(Scope::storage_key).collect();
        let rows = c
            .query(
                "SELECT data FROM ruxiq_memories WHERE tenant = $1 AND scope_key = ANY($2)",
                &[&tenant, &keys],
            )
            .await
            .map_err(err)?;
        Ok(rows
            .into_iter()
            .map(|r| r.get::<_, Json<Memory>>(0).0)
            .collect())
    }

    async fn list(&self, tenant: &str) -> Result<Vec<Memory>> {
        let c = self.client().await.map_err(err)?;
        let rows = c
            .query(
                "SELECT data FROM ruxiq_memories WHERE tenant = $1",
                &[&tenant],
            )
            .await
            .map_err(err)?;
        Ok(rows
            .into_iter()
            .map(|r| r.get::<_, Json<Memory>>(0).0)
            .collect())
    }
}
