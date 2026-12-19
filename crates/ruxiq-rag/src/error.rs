use ruxiq_models::error::ModelError;

/// What can go wrong loading, indexing or retrieving.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RagError {
    /// The pipeline or a component is set up wrongly.
    #[error("configuration error: {0}")]
    Config(String),

    /// A file could not be read.
    #[error("io error on {path}: {source}")]
    Io {
        /// The file.
        path: String,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },

    /// The embedding model failed.
    #[error("embedding error: {0}")]
    Embedding(#[from] ModelError),

    /// The vector store or another store failed.
    #[error("vector store error: {0}")]
    Store(String),

    /// A vector's length does not match the store's.
    #[error("embedding dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// The store's dimensions.
        expected: usize,
        /// The vector's.
        actual: usize,
    },

    /// Vectors from a different embedding model than the store holds.
    #[error("embedding model mismatch: store holds `{expected}` vectors, got `{actual}`")]
    ModelMismatch {
        /// The store's model.
        expected: String,
        /// The model given.
        actual: String,
    },

    /// A query, document or setting that cannot be used.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// A document could not be parsed.
    #[error("parse error: {0}")]
    Parse(String),

    /// The reranker failed.
    #[error("rerank error: {0}")]
    Rerank(String),

    /// An enricher failed.
    #[error("enrichment error: {0}")]
    Enrich(String),

    /// A model's answer could not be used.
    #[error("model produced unusable output: {0}")]
    Llm(String),

    /// The caller may not see this.
    #[error("access denied: {0}")]
    AccessDenied(String),
}

/// A result with a [`RagError`].
pub type Result<T> = std::result::Result<T, RagError>;
