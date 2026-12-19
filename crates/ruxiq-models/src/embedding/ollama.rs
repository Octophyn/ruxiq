use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::embedding::EmbeddingModel;
use crate::error::ModelError;
use crate::http::{build_client, check_status};
use crate::llm::OllamaConfig;
use crate::reliability::with_retry;

/// Embeddings from an Ollama server (`/api/embed`).
pub struct OllamaEmbedding {
    client: reqwest::Client,
    base: String,
    config: OllamaConfig,
    dimensions: Option<u32>,
    timeout: Option<Duration>,
    max_retries: u32,
}

impl OllamaEmbedding {
    /// An embedder for `config`'s model; fails on an invalid configuration.
    pub fn new(config: OllamaConfig) -> Result<Self, ModelError> {
        if config.model.trim().is_empty() {
            return Err(ModelError::Config("embedding model name is empty".into()));
        }
        Ok(Self {
            client: build_client()?,
            base: config.base_url()?,
            config,
            dimensions: None,
            timeout: Some(Duration::from_secs(60)),
            max_retries: 2,
        })
    }

    /// Shorter vectors, for models that support it.
    pub fn dimensions(mut self, n: u32) -> Self {
        self.dimensions = Some(n);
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
impl EmbeddingModel for OllamaEmbedding {
    fn model(&self) -> &str {
        &self.config.model
    }

    async fn batch_embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, ModelError> {
        if texts.is_empty() {
            return Ok(vec![]);
        }
        let mut body = json!({ "model": self.config.model, "input": texts });
        if let Some(n) = self.dimensions {
            body["dimensions"] = json!(n);
        }
        if let Some(k) = &self.config.keep_alive {
            body["keep_alive"] = json!(k);
        }
        let v: Value = with_retry(self.timeout, self.max_retries, || async {
            let req = self
                .config
                .post(&self.client, &self.base, "/api/embed", &body);
            Ok(check_status(req.send().await?)
                .await?
                .json::<Value>()
                .await?)
        })
        .await?;
        let embeddings: Vec<Vec<f32>> = serde_json::from_value(v["embeddings"].clone())?;
        if embeddings.len() != texts.len() {
            return Err(ModelError::Provider {
                status: None,
                message: format!(
                    "expected {} embeddings, got {}",
                    texts.len(),
                    embeddings.len()
                ),
            });
        }
        Ok(embeddings)
    }
}
