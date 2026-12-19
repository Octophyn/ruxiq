use std::fmt;
use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use reqwest::Method;
use ruxiq_models::reliability::backoff_delay;
use serde_json::{Value, json};

use super::{ScanPage, ScoredChunk, StoreInfo, StoredDocument, VectorStore};
use crate::error::{RagError, Result};
use crate::filter::Filter;
use crate::model::{Chunk, EmbeddedChunk, Source, sha256_hex};

const UPSERT_BATCH: usize = 256;
const SCROLL_PAGE: usize = 512;

/// Where a Qdrant collection is.
#[derive(Clone)]
#[non_exhaustive]
pub struct QdrantConfig {
    /// REST endpoint, e.g. `http://localhost:6333`.
    pub url: String,
    /// The collection.
    pub collection: String,
    /// The API key. Read it from the environment or a secret store.
    pub api_key: Option<String>,
    /// Longest a request may take (default 30 s).
    pub timeout: Duration,
    /// Extra attempts for transport errors, 429 and 5xx responses.
    pub max_retries: u32,
}

impl QdrantConfig {
    /// The collection at `url`, with no key, 30 s timeout and 2 retries.
    pub fn new(url: impl Into<String>, collection: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            collection: collection.into(),
            api_key: None,
            timeout: Duration::from_secs(30),
            max_retries: 2,
        }
    }

    /// Sends this API key.
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Longest a request may take.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Extra attempts for transient failures.
    pub fn max_retries(mut self, n: u32) -> Self {
        self.max_retries = n;
        self
    }
}

impl fmt::Debug for QdrantConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QdrantConfig")
            .field("url", &self.url)
            .field("collection", &self.collection)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

#[derive(Clone)]
struct Verified {
    dims: usize,
    /// Unknown while the collection is still empty.
    model: Option<String>,
}

/// Vector store backed by a Qdrant collection (cosine distance), over REST.
///
/// The collection is created on first upsert with the dimension of the first
/// vector. An existing collection is validated: its dimension must match, and
/// so must the embedding model recorded in its points.
pub struct QdrantVectorStore {
    client: reqwest::Client,
    config: QdrantConfig,
    verified: Mutex<Option<Verified>>,
}

/// Qdrant point ids must be UUIDs or integers; derive a stable UUID from the chunk id.
fn point_id(chunk_id: &str) -> String {
    let h = sha256_hex(&[chunk_id.as_bytes()]);
    format!(
        "{}-{}-{}-{}-{}",
        &h[0..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..32]
    )
}

fn condition(key: &str, value: &Value) -> Result<Value> {
    match value {
        Value::String(_) | Value::Bool(_) => {}
        Value::Number(n) if n.is_i64() || n.is_u64() => {}
        other => {
            return Err(RagError::InvalidInput(format!(
                "qdrant can only match strings, integers and booleans, got {other}"
            )));
        }
    }
    Ok(json!({ "key": format!("meta.{key}"), "match": { "value": value } }))
}

fn range(key: &str, op: &str, n: f64) -> Value {
    json!({ "must": [{ "key": format!("meta.{key}"), "range": { op: n } }] })
}

/// Translates a [`Filter`] over chunk metadata into a Qdrant filter over the
/// `meta.*` payload.
///
/// Differences from in-memory filtering: `Exists` is false for empty arrays,
/// and equality only supports strings, integers and booleans.
pub(crate) fn translate(filter: &Filter) -> Result<Value> {
    Ok(match filter {
        Filter::Eq(k, v) => json!({ "must": [condition(k, v)?] }),
        Filter::Ne(k, v) => json!({ "must_not": [condition(k, v)?] }),
        Filter::In(k, vs) if vs.is_empty() => {
            // matches nothing: no point carries this payload key
            json!({ "must": [{ "key": "__no_match__", "match": { "value": k } }] })
        }
        Filter::In(k, vs) => json!({
            "should": vs.iter().map(|v| condition(k, v)).collect::<Result<Vec<_>>>()?
        }),
        Filter::Gt(k, n) => range(k, "gt", *n),
        Filter::Gte(k, n) => range(k, "gte", *n),
        Filter::Lt(k, n) => range(k, "lt", *n),
        Filter::Lte(k, n) => range(k, "lte", *n),
        Filter::Exists(k) => {
            json!({ "must_not": [{ "is_empty": { "key": format!("meta.{k}") } }] })
        }
        Filter::And(fs) => json!({ "must": fs.iter().map(translate).collect::<Result<Vec<_>>>()? }),
        Filter::Or(fs) if fs.is_empty() => translate(&Filter::In(String::new(), vec![]))?,
        Filter::Or(fs) => {
            json!({ "should": fs.iter().map(translate).collect::<Result<Vec<_>>>()? })
        }
        Filter::Not(f) => json!({ "must_not": [translate(f)?] }),
    })
}

impl QdrantVectorStore {
    /// A client for `config`; fails on an invalid URL.
    pub fn new(config: QdrantConfig) -> Result<Self> {
        if config.collection.is_empty()
            || !config
                .collection
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(RagError::Config(
                "collection name must be non-empty and contain only letters, digits, `_` and `-`"
                    .into(),
            ));
        }
        let client = reqwest::Client::builder()
            .timeout(config.timeout)
            .redirect(crate::http_util::same_origin_redirects())
            .build()
            .map_err(|e| RagError::Config(format!("failed to build http client: {e}")))?;
        Ok(Self {
            client,
            config,
            verified: Mutex::new(None),
        })
    }

    fn url(&self, path: &str) -> String {
        format!(
            "{}/collections/{}{}",
            self.config.url.trim_end_matches('/'),
            self.config.collection,
            path
        )
    }

    /// Sends a request, retrying transport failures, 429 and 5xx. Any other
    /// status is returned to the caller together with the decoded body.
    async fn call(&self, method: Method, path: &str, body: Option<Value>) -> Result<(u16, Value)> {
        let mut attempt = 0;
        loop {
            let mut req = self.client.request(method.clone(), self.url(path));
            if let Some(key) = &self.config.api_key {
                req = req.header("api-key", key);
            }
            if let Some(body) = &body {
                req = req.json(body);
            }
            let outcome: std::result::Result<(), String> = match req.send().await {
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    let text = resp.text().await.unwrap_or_default();
                    if status == 429 || status >= 500 {
                        Err(format!("qdrant returned {status}: {}", text.trim()))
                    } else {
                        let value = serde_json::from_str(&text).unwrap_or(Value::Null);
                        return Ok((status, value));
                    }
                }
                Err(e) => Err(format!("qdrant request failed: {e}")),
            };
            let Err(message) = outcome else {
                unreachable!("success returns early")
            };
            if attempt >= self.config.max_retries {
                return Err(RagError::Store(message));
            }
            tokio::time::sleep(backoff_delay(attempt, None)).await;
            attempt += 1;
        }
    }

    async fn ok(&self, method: Method, path: &str, body: Option<Value>) -> Result<Value> {
        let (status, value) = self.call(method, path, body).await?;
        if (200..300).contains(&status) {
            Ok(value)
        } else {
            Err(RagError::Store(format!(
                "qdrant returned {status}: {value}"
            )))
        }
    }

    fn cached(&self) -> Option<Verified> {
        self.verified.lock().ok().and_then(|g| g.clone())
    }

    fn remember(&self, v: Verified) {
        if let Ok(mut g) = self.verified.lock() {
            *g = Some(v);
        }
    }

    /// Checks (and, when `create_with` is given, creates) the collection.
    /// `None` means the collection does not exist and was not created.
    async fn ensure(&self, create_with: Option<usize>) -> Result<Option<Verified>> {
        if let Some(v) = self.cached() {
            return Ok(Some(v));
        }
        let (status, info) = self.call(Method::GET, "", None).await?;
        let dims = match status {
            200 => info
                .pointer("/result/config/params/vectors/size")
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    RagError::Store("collection does not use a single unnamed vector".into())
                })? as usize,
            404 => {
                let Some(dims) = create_with else {
                    return Ok(None);
                };
                self.ok(
                    Method::PUT,
                    "",
                    Some(json!({ "vectors": { "size": dims, "distance": "Cosine" } })),
                )
                .await?;
                // speeds up per-document lookups; failure only costs performance
                let _ = self
                    .call(
                        Method::PUT,
                        "/index?wait=true",
                        Some(json!({ "field_name": "doc_id", "field_schema": "keyword" })),
                    )
                    .await;
                dims
            }
            other => return Err(RagError::Store(format!("qdrant returned {other}: {info}"))),
        };

        let sample = self
            .ok(
                Method::POST,
                "/points/scroll",
                Some(json!({ "limit": 1, "with_payload": ["model"], "with_vector": false })),
            )
            .await?;
        let model = sample
            .pointer("/result/points/0/payload/model")
            .and_then(Value::as_str)
            .map(str::to_owned);

        let verified = Verified { dims, model };
        self.remember(verified.clone());
        Ok(Some(verified))
    }
}

#[async_trait]
impl VectorStore for QdrantVectorStore {
    async fn upsert(&self, items: Vec<EmbeddedChunk>) -> Result<()> {
        let Some(first) = items.first() else {
            return Ok(());
        };
        let batch_dims = first.vector.len();
        let batch_model = first.embedding_model.clone();
        if batch_dims == 0 {
            return Err(RagError::InvalidInput("empty embedding vector".into()));
        }
        for item in &items {
            if item.vector.len() != batch_dims {
                return Err(RagError::DimensionMismatch {
                    expected: batch_dims,
                    actual: item.vector.len(),
                });
            }
            if item.embedding_model != batch_model {
                return Err(RagError::ModelMismatch {
                    expected: batch_model,
                    actual: item.embedding_model.clone(),
                });
            }
        }

        let state = self
            .ensure(Some(batch_dims))
            .await?
            .expect("collection was created");
        if state.dims != batch_dims {
            return Err(RagError::DimensionMismatch {
                expected: state.dims,
                actual: batch_dims,
            });
        }
        if let Some(model) = &state.model
            && *model != batch_model
        {
            return Err(RagError::ModelMismatch {
                expected: model.clone(),
                actual: batch_model,
            });
        }

        for batch in items.chunks(UPSERT_BATCH) {
            let points: Vec<Value> = batch
                .iter()
                .map(|item| {
                    json!({
                        "id": point_id(&item.chunk.id),
                        "vector": item.vector,
                        "payload": {
                            "chunk_id": item.chunk.id,
                            "doc_id": item.chunk.doc_id,
                            "model": item.embedding_model,
                            "chunk": item.chunk,
                            "meta": item.chunk.metadata,
                        }
                    })
                })
                .collect();
            self.ok(
                Method::PUT,
                "/points?wait=true",
                Some(json!({ "points": points })),
            )
            .await?;
        }
        self.remember(Verified {
            dims: state.dims,
            model: Some(batch_model),
        });
        Ok(())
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
        let Some(state) = self.ensure(None).await? else {
            return Ok(vec![]);
        };
        if query.len() != state.dims {
            return Err(RagError::DimensionMismatch {
                expected: state.dims,
                actual: query.len(),
            });
        }
        if query.iter().all(|x| *x == 0.0) {
            return Err(RagError::InvalidInput(
                "query vector has zero length".into(),
            ));
        }
        let mut body = json!({
            "vector": query,
            "limit": top_k,
            "with_payload": ["chunk"],
        });
        if let Some(f) = filter {
            body["filter"] = translate(f)?;
        }
        let response = self.ok(Method::POST, "/points/search", Some(body)).await?;
        response["result"]
            .as_array()
            .ok_or_else(|| RagError::Store("search response had no result array".into()))?
            .iter()
            .map(|point| {
                let chunk: Chunk = serde_json::from_value(point["payload"]["chunk"].clone())
                    .map_err(|e| RagError::Store(format!("point payload is not a chunk: {e}")))?;
                let score = point["score"]
                    .as_f64()
                    .ok_or_else(|| RagError::Store("point had no score".into()))?
                    as f32;
                Ok(ScoredChunk { chunk, score })
            })
            .collect()
    }

    async fn chunk_ids(&self, doc_id: &str) -> Result<Vec<String>> {
        if self.ensure(None).await?.is_none() {
            return Ok(vec![]);
        }
        let mut ids = Vec::new();
        let mut offset = Value::Null;
        loop {
            let mut body = json!({
                "filter": { "must": [{ "key": "doc_id", "match": { "value": doc_id } }] },
                "limit": SCROLL_PAGE,
                "with_payload": ["chunk_id"],
                "with_vector": false,
            });
            if !offset.is_null() {
                body["offset"] = offset;
            }
            let page = self.ok(Method::POST, "/points/scroll", Some(body)).await?;
            for point in page["result"]["points"].as_array().into_iter().flatten() {
                if let Some(id) = point["payload"]["chunk_id"].as_str() {
                    ids.push(id.to_owned());
                }
            }
            offset = page["result"]["next_page_offset"].clone();
            if offset.is_null() {
                return Ok(ids);
            }
        }
    }

    async fn delete_chunks(&self, ids: &[String]) -> Result<()> {
        if ids.is_empty() || self.ensure(None).await?.is_none() {
            return Ok(());
        }
        for batch in ids.chunks(UPSERT_BATCH) {
            let points: Vec<String> = batch.iter().map(|id| point_id(id)).collect();
            self.ok(
                Method::POST,
                "/points/delete?wait=true",
                Some(json!({ "points": points })),
            )
            .await?;
        }
        Ok(())
    }

    async fn delete_document(&self, doc_id: &str) -> Result<usize> {
        if self.ensure(None).await?.is_none() {
            return Ok(0);
        }
        let filter = json!({ "must": [{ "key": "doc_id", "match": { "value": doc_id } }] });
        let counted = self
            .ok(
                Method::POST,
                "/points/count",
                Some(json!({ "filter": filter, "exact": true })),
            )
            .await?;
        let n = counted["result"]["count"].as_u64().unwrap_or(0) as usize;
        if n > 0 {
            self.ok(
                Method::POST,
                "/points/delete?wait=true",
                Some(json!({ "filter": filter })),
            )
            .await?;
        }
        Ok(n)
    }

    async fn documents(&self) -> Result<Vec<StoredDocument>> {
        if self.ensure(None).await?.is_none() {
            return Ok(vec![]);
        }
        let mut docs: std::collections::BTreeMap<String, StoredDocument> = Default::default();
        let mut offset = Value::Null;
        loop {
            let mut body = json!({
                "limit": SCROLL_PAGE,
                "with_payload": ["doc_id", "chunk.source"],
                "with_vector": false,
            });
            if !offset.is_null() {
                body["offset"] = offset;
            }
            let page = self.ok(Method::POST, "/points/scroll", Some(body)).await?;
            for point in page["result"]["points"].as_array().into_iter().flatten() {
                let payload = &point["payload"];
                let Some(doc_id) = payload["doc_id"].as_str() else {
                    continue;
                };
                let source: Source = serde_json::from_value(payload["chunk"]["source"].clone())
                    .map_err(|e| RagError::Store(format!("point has no usable source: {e}")))?;
                docs.entry(doc_id.to_owned())
                    .and_modify(|d| d.chunks += 1)
                    .or_insert(StoredDocument {
                        doc_id: doc_id.to_owned(),
                        source,
                        chunks: 1,
                    });
            }
            offset = page["result"]["next_page_offset"].clone();
            if offset.is_null() {
                return Ok(docs.into_values().collect());
            }
        }
    }

    async fn info(&self) -> Result<StoreInfo> {
        let Some(state) = self.ensure(None).await? else {
            return Ok(StoreInfo::default());
        };
        Ok(StoreInfo {
            embedding_model: state.model,
            dimensions: Some(state.dims),
            chunks: self.count().await?,
        })
    }

    async fn scan(&self, cursor: Option<&str>, limit: usize) -> Result<ScanPage> {
        if self.ensure(None).await?.is_none() {
            return Ok(ScanPage::default());
        }
        let mut body = json!({ "limit": limit, "with_payload": ["chunk"], "with_vector": false });
        if let Some(c) = cursor {
            body["offset"] = serde_json::from_str(c).map_err(|e| {
                RagError::InvalidInput(format!("not a scan cursor of this store: {e}"))
            })?;
        }
        let page = self.ok(Method::POST, "/points/scroll", Some(body)).await?;
        let chunks = page["result"]["points"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|p| {
                serde_json::from_value::<Chunk>(p["payload"]["chunk"].clone())
                    .map_err(|e| RagError::Store(format!("point payload is not a chunk: {e}")))
            })
            .collect::<Result<Vec<_>>>()?;
        let next = Some(&page["result"]["next_page_offset"])
            .filter(|o| !o.is_null())
            .map(|o| o.to_string());
        Ok(ScanPage { chunks, next })
    }

    async fn count(&self) -> Result<usize> {
        if self.ensure(None).await?.is_none() {
            return Ok(0);
        }
        let counted = self
            .ok(
                Method::POST,
                "/points/count",
                Some(json!({ "exact": true })),
            )
            .await?;
        Ok(counted["result"]["count"].as_u64().unwrap_or(0) as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_ids_are_stable_uuids() {
        let id = point_id("chunk-1");
        assert_eq!(id, point_id("chunk-1"));
        assert_ne!(id, point_id("chunk-2"));
        let parts: Vec<_> = id.split('-').map(str::len).collect();
        assert_eq!(parts, [8, 4, 4, 4, 12]);
    }

    #[test]
    fn rejects_unsafe_collection_names() {
        for bad in ["", "a/b", "a b", "../x", "a?b"] {
            assert!(
                QdrantVectorStore::new(QdrantConfig::new("http://x", bad)).is_err(),
                "{bad}"
            );
        }
        assert!(QdrantVectorStore::new(QdrantConfig::new("http://x", "docs_v1-a")).is_ok());
    }

    #[test]
    fn debug_hides_the_api_key() {
        let s = format!("{:?}", QdrantConfig::new("http://x", "c").api_key("secret"));
        assert!(!s.contains("secret"));
    }

    #[test]
    fn translates_leaf_filters() {
        assert_eq!(
            translate(&Filter::eq("lang", "en")).unwrap(),
            json!({ "must": [{ "key": "meta.lang", "match": { "value": "en" } }] })
        );
        assert_eq!(
            translate(&Filter::Ne("lang".into(), json!("en"))).unwrap(),
            json!({ "must_not": [{ "key": "meta.lang", "match": { "value": "en" } }] })
        );
        assert_eq!(
            translate(&Filter::Gte("year".into(), 2020.0)).unwrap(),
            json!({ "must": [{ "key": "meta.year", "range": { "gte": 2020.0 } }] })
        );
        assert_eq!(
            translate(&Filter::Exists("tag".into())).unwrap(),
            json!({ "must_not": [{ "is_empty": { "key": "meta.tag" } }] })
        );
        assert_eq!(
            translate(&Filter::In("l".into(), vec![json!("a"), json!(2)])).unwrap(),
            json!({ "should": [
                { "key": "meta.l", "match": { "value": "a" } },
                { "key": "meta.l", "match": { "value": 2 } }
            ] })
        );
    }

    #[test]
    fn translates_combinators_recursively() {
        let f = Filter::eq("a", "x")
            .and(Filter::eq("b", 1).or(Filter::Not(Box::new(Filter::eq("c", true)))));
        let v = translate(&f).unwrap();
        assert_eq!(v["must"][0]["must"][0]["key"], "meta.a");
        assert_eq!(
            v["must"][1]["should"][1]["must_not"][0]["must"][0]["match"]["value"],
            true
        );
    }

    #[test]
    fn unsupported_values_are_rejected_instead_of_mistranslated() {
        assert!(translate(&Filter::eq("x", 1.5)).is_err());
        assert!(translate(&Filter::eq("x", Value::Null)).is_err());
        assert!(translate(&Filter::eq("x", json!({"a": 1}))).is_err());
    }

    #[test]
    fn empty_in_matches_nothing() {
        let v = translate(&Filter::In("k".into(), vec![])).unwrap();
        assert_eq!(v["must"][0]["key"], "__no_match__");
    }
}
