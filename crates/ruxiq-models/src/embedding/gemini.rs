use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::embedding::EmbeddingModel;
use crate::error::ModelError;
use crate::http::{build_client, check_status};
use crate::llm::{GeminiAuth, GeminiConfig};
use crate::reliability::with_retry;

/// Embeddings from Gemini (`gemini-embedding-001` and later), on the Gemini API or Vertex AI.
///
/// Documents are embedded as `RETRIEVAL_DOCUMENT` and queries ([`EmbeddingModel::embed_query`]) as
/// `RETRIEVAL_QUERY`, which is what these models are trained for.
pub struct GeminiEmbedding {
    client: reqwest::Client,
    config: GeminiConfig,
    dimensions: Option<u32>,
    batch_size: usize,
    timeout: Option<Duration>,
    max_retries: u32,
}

impl GeminiEmbedding {
    /// An embedder for `config`'s model; fails on an invalid configuration.
    pub fn new(config: GeminiConfig) -> Result<Self, ModelError> {
        config.validate()?;
        // Vertex takes one text per request for Gemini embedding models
        let batch_size = match &config.auth {
            GeminiAuth::Vertex { .. } if config.model.starts_with("gemini-embedding") => 1,
            GeminiAuth::Vertex { .. } => 250,
            _ => 100,
        };
        Ok(Self {
            client: build_client()?,
            config,
            dimensions: None,
            batch_size,
            timeout: Some(Duration::from_secs(60)),
            max_retries: 2,
        })
    }

    /// Shorter vectors (`outputDimensionality`), such as 768 or 1536.
    pub fn dimensions(mut self, n: u32) -> Self {
        self.dimensions = Some(n);
        self
    }

    /// Texts per request.
    pub fn batch_size(mut self, n: usize) -> Self {
        self.batch_size = n.max(1);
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

    fn request(&self, texts: &[String], task: &str) -> (String, Value) {
        let model = &self.config.model;
        match &self.config.auth {
            GeminiAuth::Vertex { .. } => {
                let mut body = json!({
                    "instances": texts.iter().map(|t| json!({ "content": t, "task_type": task })).collect::<Vec<_>>(),
                });
                if let Some(n) = self.dimensions {
                    body["parameters"] = json!({ "outputDimensionality": n });
                }
                ("predict".into(), body)
            }
            _ => {
                let requests: Vec<Value> = texts
                    .iter()
                    .map(|t| {
                        let mut r = json!({
                            "model": format!("models/{model}"),
                            "content": { "parts": [{ "text": t }] },
                            "taskType": task,
                        });
                        if let Some(n) = self.dimensions {
                            r["outputDimensionality"] = json!(n);
                        }
                        r
                    })
                    .collect();
                ("batchEmbedContents".into(), json!({ "requests": requests }))
            }
        }
    }

    async fn embed_as(&self, texts: &[String], task: &str) -> Result<Vec<Vec<f32>>, ModelError> {
        let mut out = Vec::with_capacity(texts.len());
        for batch in texts.chunks(self.batch_size) {
            let (method, body) = self.request(batch, task);
            let url = format!(
                "{}/models/{}:{method}",
                self.config.root(),
                self.config.model
            );
            let v: Value = with_retry(self.timeout, self.max_retries, || async {
                let req = self
                    .config
                    .authorize(self.client.post(&url).json(&body))
                    .await?;
                Ok(check_status(req.send().await?)
                    .await?
                    .json::<Value>()
                    .await?)
            })
            .await?;
            let vectors: Vec<Vec<f32>> = match v.get("predictions").and_then(Value::as_array) {
                Some(p) => p
                    .iter()
                    .map(|p| serde_json::from_value(p["embeddings"]["values"].clone()))
                    .collect::<Result<_, _>>()?,
                None => v["embeddings"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|e| serde_json::from_value(e["values"].clone()))
                    .collect::<Result<_, _>>()?,
            };
            if vectors.len() != batch.len() {
                return Err(ModelError::Provider {
                    status: None,
                    message: format!("expected {} embeddings, got {}", batch.len(), vectors.len()),
                });
            }
            out.extend(vectors);
        }
        Ok(out)
    }
}

#[async_trait]
impl EmbeddingModel for GeminiEmbedding {
    fn model(&self) -> &str {
        &self.config.model
    }

    async fn batch_embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, ModelError> {
        self.embed_as(texts, "RETRIEVAL_DOCUMENT").await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, ModelError> {
        self.embed_as(&[text.to_owned()], "RETRIEVAL_QUERY")
            .await?
            .pop()
            .ok_or_else(|| ModelError::Provider {
                status: None,
                message: "embedding response was empty".into(),
            })
    }
}
