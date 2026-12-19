use async_trait::async_trait;
use ruxiq_graph::{Checkpoint, CheckpointStore, GraphError, ThreadKey};
use tokio_postgres::types::Json;

use crate::PostgresStore;

type Result<T> = std::result::Result<T, GraphError>;

fn err(e: impl crate::Describe) -> GraphError {
    GraphError::Store(e.describe())
}

/// A `seq` or a limit as PostgreSQL's signed 64-bit integer.
fn int(n: u64) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

fn checkpoint(row: tokio_postgres::Row) -> Result<Checkpoint> {
    row.try_get::<_, Json<Checkpoint>>(0)
        .map(|j| j.0)
        .map_err(err)
}

#[async_trait]
impl CheckpointStore for PostgresStore {
    async fn put(&self, key: &ThreadKey, cp: &Checkpoint) -> Result<()> {
        let c = self.client().await.map_err(err)?;
        // one statement, so atomic: a row with this seq is only replaced if it is the same checkpoint
        let n = c
            .execute(
                "INSERT INTO ruxiq_graph_checkpoints AS t (scope, thread, seq, id, data) VALUES ($1, $2, $3, $4, $5)
                 ON CONFLICT (scope, thread, seq) DO UPDATE SET data = EXCLUDED.data WHERE t.id = EXCLUDED.id",
                &[&key.scope(), &key.thread, &int(cp.seq), &cp.id, &Json(cp)],
            )
            .await
            .map_err(err)?;
        if n == 0 {
            return Err(GraphError::Concurrent);
        }
        Ok(())
    }

    async fn get(&self, key: &ThreadKey, id: Option<&str>) -> Result<Option<Checkpoint>> {
        let c = self.client().await.map_err(err)?;
        c.query_opt(
            "SELECT data FROM ruxiq_graph_checkpoints
             WHERE scope = $1 AND thread = $2 AND ($3::text IS NULL OR id = $3) ORDER BY seq DESC LIMIT 1",
            &[&key.scope(), &key.thread, &id],
        )
        .await
        .map_err(err)?
        .map(checkpoint)
        .transpose()
    }

    async fn list(
        &self,
        key: &ThreadKey,
        before: Option<u64>,
        limit: usize,
    ) -> Result<Vec<Checkpoint>> {
        let c = self.client().await.map_err(err)?;
        let before = before.map_or(i64::MAX, int);
        c.query(
            "SELECT data FROM ruxiq_graph_checkpoints WHERE scope = $1 AND thread = $2 AND seq < $3
             ORDER BY seq DESC LIMIT $4",
            &[&key.scope(), &key.thread, &before, &int(limit as u64)],
        )
        .await
        .map_err(err)?
        .into_iter()
        .map(checkpoint)
        .collect()
    }

    async fn delete_after(&self, key: &ThreadKey, seq: u64) -> Result<u64> {
        let c = self.client().await.map_err(err)?;
        c.execute(
            "DELETE FROM ruxiq_graph_checkpoints WHERE scope = $1 AND thread = $2 AND seq > $3",
            &[&key.scope(), &key.thread, &int(seq)],
        )
        .await
        .map_err(err)
    }

    async fn delete_thread(&self, key: &ThreadKey) -> Result<bool> {
        let c = self.client().await.map_err(err)?;
        let n = c
            .execute(
                "DELETE FROM ruxiq_graph_checkpoints WHERE scope = $1 AND thread = $2",
                &[&key.scope(), &key.thread],
            )
            .await
            .map_err(err)?;
        Ok(n > 0)
    }

    async fn threads(
        &self,
        scope: &ThreadKey,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<String>> {
        let c = self.client().await.map_err(err)?;
        let rows = c
            .query(
                "SELECT DISTINCT thread FROM ruxiq_graph_checkpoints
                 WHERE scope = $1 AND ($2::text IS NULL OR thread > $2) ORDER BY thread LIMIT $3",
                &[&scope.scope(), &after, &int(limit as u64)],
            )
            .await
            .map_err(err)?;
        Ok(rows.into_iter().map(|r| r.get(0)).collect())
    }
}
