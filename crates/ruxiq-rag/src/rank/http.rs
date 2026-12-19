use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use super::{Reranker, finalize};
use crate::error::{RagError, Result};
use crate::model::Hit;

/// A Cohere- or Jina-compatible rerank API.
#[derive(Clone)]
#[non_exhaustive]
pub struct HttpRerankerConfig {
    /// e.g. `https://api.cohere.com/v2` or `https://api.jina.ai/v1`.
    pub base_url: String,
    /// The API key. Read it from the environment or a secret store.
    pub api_key: String,
    /// The rerank model.
    pub model: String,
    /// Longest a request may take (default 30 s).
    pub timeout: Duration,
}

impl HttpRerankerConfig {
    /// Settings for `model` at `base_url`.
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            base_url: base_url.into(),
            api_key: api_key.into(),
            model: model.into(),
            timeout: Duration::from_secs(30),
        }
    }

    /// Longest a request may take.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

impl fmt::Debug for HttpRerankerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpRerankerConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &"<redacted>")
            .field("model", &self.model)
            .finish()
    }
}

#[derive(Deserialize)]
struct Response {
    #[serde(alias = "data")]
    results: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    index: usize,
    relevance_score: f32,
}

/// Cross-encoder reranking through a hosted `/rerank` endpoint. Speaks the
/// request/response shape shared by Cohere, Jina and Voyage.
pub struct HttpReranker {
    client: reqwest::Client,
    config: HttpRerankerConfig,
}

impl HttpReranker {
    /// A client for `config`; fails on an invalid URL.
    pub fn new(config: HttpRerankerConfig) -> Result<Self> {
        if config.api_key.trim().is_empty() || config.model.trim().is_empty() {
            return Err(RagError::Config(
                "reranker api key and model are required".into(),
            ));
        }
        let client = reqwest::Client::builder()
            .timeout(config.timeout)
            .redirect(crate::http_util::same_origin_redirects())
            .build()
            .map_err(|e| RagError::Config(format!("failed to build http client: {e}")))?;
        Ok(Self { client, config })
    }
}

#[async_trait]
impl Reranker for HttpReranker {
    fn name(&self) -> &str {
        "http-rerank"
    }

    async fn rerank(&self, query: &str, hits: Vec<Hit>) -> Result<Vec<Hit>> {
        if hits.is_empty() {
            return Ok(hits);
        }
        let body = json!({
            "model": self.config.model,
            "query": query,
            "documents": hits.iter().map(|h| h.chunk.text.as_str()).collect::<Vec<_>>(),
            "top_n": hits.len(),
        });
        let url = format!("{}/rerank", self.config.base_url.trim_end_matches('/'));
        let resp = self
            .client
            .post(url)
            .bearer_auth(&self.config.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| RagError::Rerank(format!("request failed: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(RagError::Rerank(format!("{status}: {}", text.trim())));
        }
        let parsed: Response = resp
            .json()
            .await
            .map_err(|e| RagError::Rerank(format!("unexpected response shape: {e}")))?;

        let mut slots: Vec<Option<Hit>> = hits.into_iter().map(Some).collect();
        let mut out = Vec::new();
        for entry in parsed.results {
            // ignore indexes the service invented or repeated
            if let Some(mut hit) = slots.get_mut(entry.index).and_then(Option::take) {
                hit.score = entry.relevance_score;
                out.push(hit);
            }
        }
        Ok(finalize(out, self.name()))
    }
}
