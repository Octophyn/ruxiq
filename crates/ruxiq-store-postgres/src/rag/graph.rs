use async_trait::async_trait;
use ruxiq_rag::model::Chunk;
use ruxiq_rag::{GraphStore, Result};
use tokio_postgres::types::Json;

use super::{chunk_from, pg_err, store_err};
use crate::{PgError, PostgresStore};

/// The chunks behind an entity graph ([`GraphStore`]), scoped to a collection and a tenant. Made with
/// [`PostgresStore::graph_chunks`]; open a [`PersistentGraph`](ruxiq_rag::PersistentGraph) over it.
#[derive(Clone)]
pub struct PgGraphStore {
    db: PostgresStore,
    collection: String,
    tenant: String,
}

impl PostgresStore {
    /// The graph chunks of `collection` (lowercase letters, digits and underscores).
    pub fn graph_chunks(&self, collection: &str) -> std::result::Result<PgGraphStore, PgError> {
        super::check_collection(collection)?;
        Ok(PgGraphStore {
            db: self.clone(),
            collection: collection.to_owned(),
            tenant: String::new(),
        })
    }
}

impl PgGraphStore {
    /// Keeps this store to one tenant's chunks (default: the empty tenant).
    pub fn tenant(mut self, tenant: impl Into<String>) -> Self {
        self.tenant = tenant.into();
        self
    }
}

#[async_trait]
impl GraphStore for PgGraphStore {
    async fn save_document(&self, doc_id: &str, chunks: &[Chunk]) -> Result<()> {
        let mut c = self.db.client().await.map_err(store_err)?;
        let tx = c.transaction().await.map_err(pg_err)?;
        tx.execute(
            "DELETE FROM ruxiq_graph_chunks WHERE collection = $1 AND tenant = $2 AND doc_id = $3",
            &[&self.collection, &self.tenant, &doc_id],
        )
        .await
        .map_err(pg_err)?;
        for chunk in chunks {
            tx.execute(
                "INSERT INTO ruxiq_graph_chunks (collection, tenant, doc_id, id, chunk) VALUES ($1, $2, $3, $4, $5)
                 ON CONFLICT (collection, tenant, doc_id, id) DO UPDATE SET chunk = EXCLUDED.chunk",
                &[&self.collection, &self.tenant, &doc_id, &chunk.id, &Json(chunk)],
            )
            .await
            .map_err(pg_err)?;
        }
        tx.commit().await.map_err(pg_err)
    }

    async fn delete_document(&self, doc_id: &str) -> Result<usize> {
        let c = self.db.client().await.map_err(store_err)?;
        let n = c
            .execute(
                "DELETE FROM ruxiq_graph_chunks WHERE collection = $1 AND tenant = $2 AND doc_id = $3",
                &[&self.collection, &self.tenant, &doc_id],
            )
            .await
            .map_err(pg_err)?;
        Ok(n as usize)
    }

    async fn load(&self) -> Result<Vec<Chunk>> {
        let c = self.db.client().await.map_err(store_err)?;
        let rows = c
            .query(
                "SELECT chunk::text FROM ruxiq_graph_chunks WHERE collection = $1 AND tenant = $2 ORDER BY doc_id, id",
                &[&self.collection, &self.tenant],
            )
            .await
            .map_err(pg_err)?;
        rows.iter()
            .map(|r| chunk_from(&r.get::<_, String>(0)))
            .collect()
    }
}
