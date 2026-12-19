#[cfg(feature = "gemini")]
mod gemini;
#[cfg(feature = "ollama")]
mod ollama;
#[cfg(feature = "openai")]
mod openai;

#[cfg(feature = "gemini")]
pub use gemini::GeminiEmbedding;
#[cfg(feature = "ollama")]
pub use ollama::OllamaEmbedding;
#[cfg(feature = "openai")]
pub use openai::OpenAiEmbedding;

use async_trait::async_trait;

use crate::error::ModelError;

/// Turns text into dense vectors (for RAG, memory, semantic search).
///
/// Implementors must guarantee that `batch_embed` returns exactly one vector per input, in input order, that
/// every vector from one model has the same dimensions, and that `model` names the model consistently (it is
/// stored next to the vectors, and stores refuse to mix models). Map failures to [`ModelError`] as for
/// [`LLM`](crate::llm::LLM).
///
/// `embed` defaults to a one-text `batch_embed`, and `embed_query` to `embed`. Models that embed search queries
/// differently from the documents searched (Gemini's task types, instruction-tuned models) override
/// `embed_query`; retrievers call it for queries and `batch_embed` for documents.
///
/// Check an implementation with `ruxiq_testkit::conformance::embedding`.
#[async_trait]
pub trait EmbeddingModel: Send + Sync {
    /// The model's name; stored with the vectors.
    fn model(&self) -> &str;

    /// Embeds many texts in one request; output order matches `texts`.
    async fn batch_embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, ModelError>;

    /// Embeds one text.
    async fn embed(&self, text: &str) -> Result<Vec<f32>, ModelError> {
        self.batch_embed(&[text.to_owned()])
            .await?
            .pop()
            .ok_or_else(|| ModelError::Provider {
                status: None,
                message: "embedding response was empty".into(),
            })
    }

    /// Embeds a search query, to be compared with documents embedded by `batch_embed`.
    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, ModelError> {
        self.embed(text).await
    }
}
