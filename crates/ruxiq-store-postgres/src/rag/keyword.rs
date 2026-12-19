use async_trait::async_trait;
use ruxiq_rag::model::Chunk;
use ruxiq_rag::store::ScoredChunk;
use ruxiq_rag::{Filter, KeywordIndex, RagError, Result};
use tokio_postgres::types::Json;

use super::{Param, chunk_from, filter_sql, jsonb_safe, pg_err, refs, store_err, without_nul};
use crate::{PgError, PostgresStore};

/// A [`KeywordIndex`] on PostgreSQL full-text search (`tsvector` with a GIN index, ranked with `ts_rank_cd`),
/// scoped to a collection and a tenant. Made with [`PostgresStore::keywords`].
///
/// A query matches chunks containing any of its words. The text search configuration
/// ([`language`](Self::language), default `simple`: lowercased words, no stemming, any language) is fixed when a
/// collection first stores chunks; using another one later is refused.
#[derive(Clone)]
pub struct PgKeywordIndex {
    db: PostgresStore,
    collection: String,
    tenant: String,
    language: String,
}

impl PostgresStore {
    /// The keyword index of `collection` (lowercase letters, digits and underscores).
    pub fn keywords(&self, collection: &str) -> std::result::Result<PgKeywordIndex, PgError> {
        super::check_collection(collection)?;
        Ok(PgKeywordIndex {
            db: self.clone(),
            collection: collection.to_owned(),
            tenant: String::new(),
            language: "simple".into(),
        })
    }
}

impl PgKeywordIndex {
    /// Keeps this index to one tenant's chunks (default: the empty tenant).
    pub fn tenant(mut self, tenant: impl Into<String>) -> Self {
        self.tenant = tenant.into();
        self
    }

    /// A PostgreSQL text search configuration such as `english`, `german` or `simple`: it decides stemming and
    /// stop words.
    pub fn language(mut self, config: impl Into<String>) -> Self {
        self.language = config.into();
        self
    }
}

#[async_trait]
impl KeywordIndex for PgKeywordIndex {
    async fn replace_document(&self, doc_id: &str, chunks: &[Chunk]) -> Result<()> {
        let mut c = self.db.client().await.map_err(store_err)?;
        let tx = c.transaction().await.map_err(pg_err)?;
        tx.execute(
            "INSERT INTO ruxiq_keyword_collections (name, language) VALUES ($1, $2::text::regconfig::text)
             ON CONFLICT (name) DO NOTHING",
            &[&self.collection, &self.language],
        )
        .await
        .map_err(pg_err)?;
        let used: String = tx
            .query_one(
                "SELECT language FROM ruxiq_keyword_collections WHERE name = $1",
                &[&self.collection],
            )
            .await
            .map_err(pg_err)?
            .get(0);
        let mine: String = tx
            .query_one("SELECT $1::text::regconfig::text", &[&self.language])
            .await
            .map_err(pg_err)?
            .get(0);
        if used != mine {
            return Err(RagError::InvalidInput(format!(
                "collection `{}` is indexed with the text search configuration `{used}`, not `{mine}`",
                self.collection
            )));
        }
        tx.execute(
            "DELETE FROM ruxiq_keyword_chunks WHERE collection = $1 AND tenant = $2 AND doc_id = $3",
            &[&self.collection, &self.tenant, &doc_id],
        )
        .await
        .map_err(pg_err)?;
        let stmt = tx
            .prepare(
                "INSERT INTO ruxiq_keyword_chunks (collection, tenant, id, doc_id, chunk, metadata, tsv)
                 VALUES ($1, $2, $3, $4, $5, $6, to_tsvector($7::text::regconfig, $8))
                 ON CONFLICT (collection, tenant, id) DO UPDATE SET doc_id = EXCLUDED.doc_id,
                     chunk = EXCLUDED.chunk, metadata = EXCLUDED.metadata, tsv = EXCLUDED.tsv",
            )
            .await
            .map_err(pg_err)?;
        for chunk in chunks {
            let metadata = jsonb_safe(&serde_json::Value::Object(chunk.metadata.clone()));
            let text = chunk.indexed_text();
            tx.execute(
                &stmt,
                &[
                    &self.collection,
                    &self.tenant,
                    &chunk.id,
                    &doc_id,
                    &Json(chunk),
                    &Json(&metadata),
                    &self.language,
                    &without_nul(&text).as_ref(),
                ],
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
                "DELETE FROM ruxiq_keyword_chunks WHERE collection = $1 AND tenant = $2 AND doc_id = $3",
                &[&self.collection, &self.tenant, &doc_id],
            )
            .await
            .map_err(pg_err)?;
        Ok(n as usize)
    }

    async fn search(
        &self,
        query: &str,
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredChunk>> {
        if top_k == 0 || query.trim().is_empty() {
            return Ok(vec![]);
        }
        let mut params: Vec<Param> = vec![
            Box::new(self.language.clone()),
            Box::new(without_nul(query).into_owned()),
            Box::new(self.collection.clone()),
            Box::new(self.tenant.clone()),
            Box::new(top_k.min(i64::MAX as usize) as i64),
        ];
        // any of the query's words: its lexemes joined with `|`, quoted so no input is read as query syntax
        let mut sql = String::from(
            "SELECT k.chunk::text, ts_rank_cd(k.tsv, q.q) AS score
             FROM ruxiq_keyword_chunks k,
                  (SELECT (SELECT string_agg(quote_literal(l), ' | ')
                           FROM unnest(tsvector_to_array(to_tsvector($1::text::regconfig, $2))) l)::tsquery AS q) q
             WHERE k.collection = $3 AND k.tenant = $4 AND k.tsv @@ q.q",
        );
        if let Some(f) = filter {
            sql.push_str(" AND ");
            sql.push_str(&filter_sql(f, "k.metadata", &mut params));
        }
        sql.push_str(" ORDER BY score DESC, k.id LIMIT $5");
        let c = self.db.client().await.map_err(store_err)?;
        let rows = c.query(&sql, &refs(&params)).await.map_err(pg_err)?;
        rows.iter()
            .map(|r| {
                Ok(ScoredChunk {
                    chunk: chunk_from(&r.get::<_, String>(0))?,
                    score: r.get::<_, f32>(1),
                })
            })
            .collect()
    }

    async fn count(&self) -> Result<usize> {
        let c = self.db.client().await.map_err(store_err)?;
        let r = c
            .query_one(
                "SELECT count(*) FROM ruxiq_keyword_chunks WHERE collection = $1 AND tenant = $2",
                &[&self.collection, &self.tenant],
            )
            .await
            .map_err(pg_err)?;
        Ok(r.get::<_, i64>(0) as usize)
    }
}
