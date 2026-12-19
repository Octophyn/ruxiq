use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::embedding::EmbeddingModel;
use crate::error::ModelError;
use crate::http::{build_client, check_status};
use crate::llm::OpenAIConfig;
use crate::reliability::with_retry;

/// Embeddings from OpenAI (`text-embedding-3-small`, ...) or an OpenAI-compatible server (`/embeddings`).
pub struct OpenAiEmbedding {
    client: reqwest::Client,
    config: OpenAIConfig,
    dimensions: Option<u32>,
    batch_size: usize,
    timeout: Option<Duration>,
    max_retries: u32,
}

impl OpenAiEmbedding {
    /// An embedder for `config`'s model; fails on an invalid configuration.
    pub fn new(config: OpenAIConfig) -> Result<Self, ModelError> {
        if config.api_key.trim().is_empty() {
            return Err(ModelError::Config("openai api key is empty".into()));
        }
        if config.model.trim().is_empty() {
            return Err(ModelError::Config("embedding model name is empty".into()));
        }
        Ok(Self {
            client: build_client()?,
            config,
            dimensions: None,
            batch_size: 512,
            timeout: Some(Duration::from_secs(60)),
            max_retries: 2,
        })
    }

    /// Shorter vectors, for models that support it (`text-embedding-3-*`).
    pub fn dimensions(mut self, n: u32) -> Self {
        self.dimensions = Some(n);
        self
    }

    /// Texts per request (the API takes up to 2048).
    pub fn batch_size(mut self, n: usize) -> Self {
        self.batch_size = n.clamp(1, 2048);
        self
    }

    /// Per-attempt deadline (default 60 s); `None` waits indefinitely.
    pub fn timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }

    /// Extra attempts for retryable errors (default 2).
    pub fn max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }
}

#[async_trait]
impl EmbeddingModel for OpenAiEmbedding {
    fn model(&self) -> &str {
        &self.config.model
    }

    async fn batch_embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, ModelError> {
        let url = format!("{}/embeddings", self.config.base_url.trim_end_matches('/'));
        let mut out = Vec::with_capacity(texts.len());
        for batch in texts.chunks(self.batch_size) {
            let mut body =
                json!({ "model": self.config.model, "input": batch, "encoding_format": "float" });
            if let Some(n) = self.dimensions {
                body["dimensions"] = json!(n);
            }
            let v: Value = with_retry(self.timeout, self.max_retries, || async {
                let mut req = self
                    .client
                    .post(&url)
                    .bearer_auth(&self.config.api_key)
                    .json(&body);
                if let Some(org) = &self.config.organization {
                    req = req.header("OpenAI-Organization", org);
                }
                Ok(check_status(req.send().await?)
                    .await?
                    .json::<Value>()
                    .await?)
            })
            .await?;
            let mut data: Vec<(u64, Vec<f32>)> = v["data"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|d| {
                    Ok((
                        d["index"].as_u64().unwrap_or(0),
                        serde_json::from_value(d["embedding"].clone())?,
                    ))
                })
                .collect::<Result<_, ModelError>>()?;
            if data.len() != batch.len() {
                return Err(ModelError::Provider {
                    status: None,
                    message: format!("expected {} embeddings, got {}", batch.len(), data.len()),
                });
            }
            // the API does not promise order: `index` does
            data.sort_by_key(|(i, _)| *i);
            out.extend(data.into_iter().map(|(_, v)| v));
        }
        Ok(out)
    }
}
