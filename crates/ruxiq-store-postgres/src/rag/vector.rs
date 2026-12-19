use async_trait::async_trait;
use ruxiq_rag::model::{Chunk, EmbeddedChunk};
use ruxiq_rag::store::{ScanPage, ScoredChunk, StoreInfo, StoredDocument};
use ruxiq_rag::{Filter, RagError, Result, VectorStore};
use tokio_postgres::types::Json;

use super::{Param, chunk_from, filter_sql, is_missing_table, jsonb_safe, pg_err, refs, store_err};
use crate::{PgError, PostgresStore};

/// The widest vector an HNSW index takes as `vector`; up to [`MAX_HALFVEC`] dimensions the index is built over a
/// half-precision copy, beyond that searches are exact scans.
const MAX_VECTOR_INDEX: usize = 2000;
const MAX_HALFVEC: usize = 4000;

/// A [`VectorStore`] on PostgreSQL with the pgvector extension: cosine similarity, an HNSW index, metadata
/// filters evaluated in the database, and a tenant on every row.
///
/// Made with [`PostgresStore::vectors`]. Each collection gets its own table (`ruxiq_vec_<collection>`), created
/// with the first stored chunk, when the embedding dimensions are known; a collection holds one embedding model
/// and one dimensionality, shared by all its tenants. The `vector` extension must be available on the server:
/// it is created if missing (that needs the right to create extensions the first time).
///
/// Filtered searches use pgvector's iterative index scans (0.8 and later), so a selective filter still returns
/// `top_k` results; with older pgvector versions a filtered search may return fewer.
#[derive(Clone)]
pub struct PgVectorStore {
    db: PostgresStore,
    collection: String,
    tenant: String,
    /// The schema of the `vector` extension, quoted.
    ns: String,
    iterative: bool,
}

impl PostgresStore {
    /// The vector store of `collection` (lowercase letters, digits and underscores). Creates the pgvector
    /// extension if it is missing.
    pub async fn vectors(&self, collection: &str) -> std::result::Result<PgVectorStore, PgError> {
        super::check_collection(collection)?;
        let c = self.client().await.map_err(PgError::Database)?;
        // creating an extension concurrently from several processes can fail; serialise it
        c.batch_execute("SELECT pg_advisory_lock(1651335800)")
            .await?;
        let created = c
            .batch_execute("CREATE EXTENSION IF NOT EXISTS vector SCHEMA public")
            .await;
        c.batch_execute("SELECT pg_advisory_unlock(1651335800)")
            .await?;
        let row = c
            .query_opt(
                "SELECT n.nspname, e.extversion FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace
                 WHERE e.extname = 'vector'",
                &[],
            )
            .await?;
        let Some(row) = row else {
            let why = created.err().map(|e| e.describe()).unwrap_or_default();
            return Err(PgError::Database(format!(
                "the pgvector extension is not available on this server ({why}); install pgvector and run `CREATE EXTENSION vector`"
            )));
        };
        let (ns, version): (String, String) = (row.get(0), row.get(1));
        let iterative = version_at_least(&version, 0, 8);
        if !iterative {
            tracing::warn!(%version, "pgvector before 0.8: filtered searches may return fewer than top_k results");
        }
        Ok(PgVectorStore {
            db: self.clone(),
            collection: collection.to_owned(),
            tenant: String::new(),
            ns: quote_ident(&ns),
            iterative,
        })
    }
}

use crate::Describe;

fn version_at_least(v: &str, major: u32, minor: u32) -> bool {
    let mut parts = v.split('.').map(|p| p.parse::<u32>().unwrap_or(0));
    let (a, b) = (parts.next().unwrap_or(0), parts.next().unwrap_or(0));
    (a, b) >= (major, minor)
}

fn quote_ident(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}

fn vector_text(v: &[f32]) -> Result<String> {
    if v.is_empty() {
        return Err(RagError::InvalidInput("empty embedding vector".into()));
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(RagError::InvalidInput(
            "embedding vectors must contain finite numbers".into(),
        ));
    }
    let parts: Vec<String> = v.iter().map(|x| x.to_string()).collect();
    Ok(format!("[{}]", parts.join(",")))
}

impl PgVectorStore {
    /// Keeps this store to one tenant's chunks (default: the empty tenant).
    pub fn tenant(mut self, tenant: impl Into<String>) -> Self {
        self.tenant = tenant.into();
        self
    }

    /// The collection this store reads and writes.
    pub fn collection(&self) -> &str {
        &self.collection
    }

    fn table(&self) -> String {
        format!("ruxiq_vec_{}", self.collection)
    }

    /// The column expression and query cast that the index matches, for `dims` dimensions.
    fn distance(&self, dims: usize, param: usize) -> String {
        let ns = &self.ns;
        if dims > MAX_VECTOR_INDEX && dims <= MAX_HALFVEC {
            format!(
                "(embedding::{ns}.halfvec({dims}) OPERATOR({ns}.<=>) ${param}::text::{ns}.halfvec({dims}))"
            )
        } else {
            format!("(embedding OPERATOR({ns}.<=>) ${param}::text::{ns}.vector({dims}))")
        }
    }

    async fn contract(&self) -> Result<Option<(String, usize)>> {
        let c = self.db.client().await.map_err(store_err)?;
        let row = c
            .query_opt(
                "SELECT embedding_model, dims FROM ruxiq_vector_collections WHERE name = $1",
                &[&self.collection],
            )
            .await
            .map_err(pg_err)?;
        Ok(row.map(|r| (r.get::<_, String>(0), r.get::<_, i32>(1) as usize)))
    }
}

#[async_trait]
impl VectorStore for PgVectorStore {
    async fn upsert(&self, items: Vec<EmbeddedChunk>) -> Result<()> {
        let Some(first) = items.first() else {
            return Ok(());
        };
        let (model, dims) = (first.embedding_model.clone(), first.vector.len());
        let rows: Vec<(String, String)> = items
            .iter()
            .map(|i| {
                if i.vector.len() != dims {
                    return Err(RagError::DimensionMismatch {
                        expected: dims,
                        actual: i.vector.len(),
                    });
                }
                if i.embedding_model != model {
                    return Err(RagError::ModelMismatch {
                        expected: model.clone(),
                        actual: i.embedding_model.clone(),
                    });
                }
                Ok((i.chunk.id.clone(), vector_text(&i.vector)?))
            })
            .collect::<Result<_>>()?;

        let mut c = self.db.client().await.map_err(store_err)?;
        let tx = c.transaction().await.map_err(pg_err)?;
        let known = |row: Option<tokio_postgres::Row>| {
            row.map(|r| (r.get::<_, String>(0), r.get::<_, i32>(1) as usize))
        };
        let select = "SELECT embedding_model, dims FROM ruxiq_vector_collections WHERE name = $1";
        let mut contract = known(
            tx.query_opt(select, &[&self.collection])
                .await
                .map_err(pg_err)?,
        );
        if contract.is_none() {
            // the first chunks of a collection: create its table, once
            tx.execute(
                "SELECT pg_advisory_xact_lock(hashtext('ruxiq_vec:' || $1))",
                &[&self.collection],
            )
            .await
            .map_err(pg_err)?;
            contract = known(
                tx.query_opt(select, &[&self.collection])
                    .await
                    .map_err(pg_err)?,
            );
            if contract.is_none() {
                if dims > 16000 {
                    return Err(RagError::InvalidInput(format!(
                        "pgvector stores at most 16000 dimensions, not {dims}"
                    )));
                }
                let (t, ns) = (self.table(), &self.ns);
                let index = if dims <= MAX_VECTOR_INDEX {
                    format!(
                        "CREATE INDEX IF NOT EXISTS {t}_hnsw ON {t} USING hnsw (embedding {ns}.vector_cosine_ops)"
                    )
                } else if dims <= MAX_HALFVEC {
                    format!(
                        "CREATE INDEX IF NOT EXISTS {t}_hnsw ON {t} USING hnsw ((embedding::{ns}.halfvec({dims})) {ns}.halfvec_cosine_ops)"
                    )
                } else {
                    tracing::warn!(collection = %self.collection, dims, "too many dimensions for an HNSW index: searches scan every row");
                    String::new()
                };
                tx.batch_execute(&format!(
                    "CREATE TABLE IF NOT EXISTS {t} (
                        tenant text COLLATE \"C\" NOT NULL,
                        id text COLLATE \"C\" NOT NULL,
                        doc_id text COLLATE \"C\" NOT NULL,
                        chunk json NOT NULL,
                        metadata jsonb NOT NULL,
                        embedding {ns}.vector({dims}) NOT NULL,
                        PRIMARY KEY (tenant, id)
                    );
                    CREATE INDEX IF NOT EXISTS {t}_doc ON {t} (tenant, doc_id);
                    {index};"
                ))
                .await
                .map_err(pg_err)?;
                tx.execute(
                    "INSERT INTO ruxiq_vector_collections (name, embedding_model, dims) VALUES ($1, $2, $3)",
                    &[&self.collection, &model, &(dims as i32)],
                )
                .await
                .map_err(pg_err)?;
                contract = Some((model.clone(), dims));
            }
        }
        let (want_model, want_dims) = contract.expect("set above");
        if want_dims != dims {
            return Err(RagError::DimensionMismatch {
                expected: want_dims,
                actual: dims,
            });
        }
        if want_model != model {
            return Err(RagError::ModelMismatch {
                expected: want_model,
                actual: model,
            });
        }
        let stmt = tx
            .prepare(&format!(
                "INSERT INTO {t} (tenant, id, doc_id, chunk, metadata, embedding)
                 VALUES ($1, $2, $3, $4, $5, $6::text::{ns}.vector({dims}))
                 ON CONFLICT (tenant, id) DO UPDATE SET doc_id = EXCLUDED.doc_id, chunk = EXCLUDED.chunk,
                     metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding",
                t = self.table(),
                ns = self.ns
            ))
            .await
            .map_err(pg_err)?;
        for (item, (id, vector)) in items.iter().zip(&rows) {
            let metadata = jsonb_safe(&serde_json::Value::Object(item.chunk.metadata.clone()));
            tx.execute(
                &stmt,
                &[
                    &self.tenant,
                    id,
                    &item.chunk.doc_id,
                    &Json(&item.chunk),
                    &Json(&metadata),
                    vector,
                ],
            )
            .await
            .map_err(pg_err)?;
        }
        tx.commit().await.map_err(pg_err)
    }

    async fn search(
        &self,
        query: &[f32],
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredChunk>> {
        if top_k == 0 {
            return Ok(vec![]);
        }
        let Some((_, dims)) = self.contract().await? else {
            return Ok(vec![]);
        };
        if query.len() != dims {
            return Err(RagError::DimensionMismatch {
                expected: dims,
                actual: query.len(),
            });
        }
        if query.iter().all(|x| *x == 0.0) {
            return Err(RagError::InvalidInput(
                "query vector has zero length".into(),
            ));
        }
        let mut params: Vec<Param> = vec![
            Box::new(vector_text(query)?),
            Box::new(self.tenant.clone()),
            Box::new(top_k.min(i64::MAX as usize) as i64),
        ];
        let distance = self.distance(dims, 1);
        let mut sql = format!(
            "SELECT chunk::text, 1 - {distance} AS score FROM {t} WHERE tenant = $2",
            t = self.table()
        );
        if let Some(f) = filter {
            sql.push_str(" AND ");
            sql.push_str(&filter_sql(f, "metadata", &mut params));
        }
        sql.push_str(&format!(" ORDER BY {distance} LIMIT $3"));

        let mut c = self.db.client().await.map_err(store_err)?;
        let tx = c.transaction().await.map_err(pg_err)?;
        let ef = top_k.clamp(40, 1000).to_string();
        tx.execute("SELECT set_config('hnsw.ef_search', $1, true)", &[&ef])
            .await
            .map_err(pg_err)?;
        if filter.is_some() && self.iterative {
            tx.batch_execute("SELECT set_config('hnsw.iterative_scan', 'strict_order', true)")
                .await
                .map_err(pg_err)?;
        }
        let rows = match tx.query(&sql, &refs(&params)).await {
            Ok(rows) => rows,
            Err(e) if is_missing_table(&e) => return Ok(vec![]),
            Err(e) => return Err(pg_err(e)),
        };
        tx.commit().await.map_err(pg_err)?;
        let mut out = rows
            .iter()
            .map(|r| {
                Ok(ScoredChunk {
                    chunk: chunk_from(&r.get::<_, String>(0))?,
                    score: r.get::<_, f64>(1) as f32,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // the index returns approximate order; make it exact for what was found
        out.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.chunk.id.cmp(&b.chunk.id))
        });
        Ok(out)
    }

    async fn chunk_ids(&self, doc_id: &str) -> Result<Vec<String>> {
        let c = self.db.client().await.map_err(store_err)?;
        let sql = format!(
            "SELECT id FROM {} WHERE tenant = $1 AND doc_id = $2 ORDER BY id",
            self.table()
        );
        match c.query(&sql, &[&self.tenant, &doc_id]).await {
            Ok(rows) => Ok(rows.iter().map(|r| r.get(0)).collect()),
            Err(e) if is_missing_table(&e) => Ok(vec![]),
            Err(e) => Err(pg_err(e)),
        }
    }

    async fn delete_chunks(&self, ids: &[String]) -> Result<()> {
        let c = self.db.client().await.map_err(store_err)?;
        let sql = format!(
            "DELETE FROM {} WHERE tenant = $1 AND id = ANY($2)",
            self.table()
        );
        match c.execute(&sql, &[&self.tenant, &ids]).await {
            Ok(_) => Ok(()),
            Err(e) if is_missing_table(&e) => Ok(()),
            Err(e) => Err(pg_err(e)),
        }
    }

    async fn delete_document(&self, doc_id: &str) -> Result<usize> {
        let c = self.db.client().await.map_err(store_err)?;
        let sql = format!(
            "DELETE FROM {} WHERE tenant = $1 AND doc_id = $2",
            self.table()
        );
        match c.execute(&sql, &[&self.tenant, &doc_id]).await {
            Ok(n) => Ok(n as usize),
            Err(e) if is_missing_table(&e) => Ok(0),
            Err(e) => Err(pg_err(e)),
        }
    }

    async fn count(&self) -> Result<usize> {
        let c = self.db.client().await.map_err(store_err)?;
        let sql = format!("SELECT count(*) FROM {} WHERE tenant = $1", self.table());
        match c.query_one(&sql, &[&self.tenant]).await {
            Ok(r) => Ok(r.get::<_, i64>(0) as usize),
            Err(e) if is_missing_table(&e) => Ok(0),
            Err(e) => Err(pg_err(e)),
        }
    }

    async fn documents(&self) -> Result<Vec<StoredDocument>> {
        let c = self.db.client().await.map_err(store_err)?;
        let t = self.table();
        let sql = format!(
            "SELECT d.doc_id, d.n, c.chunk::text
             FROM (SELECT doc_id, count(*) AS n, min(id) AS first FROM {t} WHERE tenant = $1 GROUP BY doc_id) d
             JOIN {t} c ON c.tenant = $1 AND c.id = d.first
             ORDER BY d.doc_id"
        );
        let rows = match c.query(&sql, &[&self.tenant]).await {
            Ok(rows) => rows,
            Err(e) if is_missing_table(&e) => return Ok(vec![]),
            Err(e) => return Err(pg_err(e)),
        };
        rows.iter()
            .map(|r| {
                let chunk: Chunk = chunk_from(&r.get::<_, String>(2))?;
                Ok(StoredDocument {
                    doc_id: r.get(0),
                    source: chunk.source,
                    chunks: r.get::<_, i64>(1) as usize,
                })
            })
            .collect()
    }

    async fn info(&self) -> Result<StoreInfo> {
        let chunks = self.count().await?;
        if chunks == 0 {
            return Ok(StoreInfo::default());
        }
        let (model, dims) = self.contract().await?.unzip();
        Ok(StoreInfo {
            embedding_model: model,
            dimensions: dims,
            chunks,
        })
    }

    async fn scan(&self, cursor: Option<&str>, limit: usize) -> Result<ScanPage> {
        let c = self.db.client().await.map_err(store_err)?;
        let sql = format!(
            "SELECT id, chunk::text FROM {} WHERE tenant = $1 AND id > $2 ORDER BY id LIMIT $3",
            self.table()
        );
        let after = cursor.unwrap_or_default();
        let rows = match c
            .query(&sql, &[&self.tenant, &after, &(limit as i64 + 1)])
            .await
        {
            Ok(rows) => rows,
            Err(e) if is_missing_table(&e) => return Ok(ScanPage::default()),
            Err(e) => return Err(pg_err(e)),
        };
        let more = rows.len() > limit;
        let chunks = rows
            .iter()
            .take(limit)
            .map(|r| chunk_from(&r.get::<_, String>(1)))
            .collect::<Result<Vec<_>>>()?;
        let next = (more && !chunks.is_empty()).then(|| chunks[chunks.len() - 1].id.clone());
        Ok(ScanPage { chunks, next })
    }
}
