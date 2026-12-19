use std::time::Duration;

/// Every failure the models crate can surface.
///
/// Providers translate their native errors into these variants so callers
/// (agents, the router, retry logic) can reason about them uniformly.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ModelError {
    /// The provider is set up wrongly (missing key, bad URL, …).
    #[error("invalid configuration: {0}")]
    Config(String),

    /// The request could not be sent or the answer read.
    #[error("network error: {0}")]
    Network(String),

    /// No answer within the deadline.
    #[error("request timed out after {0:?}")]
    Timeout(Duration),

    /// The provider refused the credentials.
    #[error("authentication failed: {0}")]
    Auth(String),

    /// The provider asked to slow down.
    #[error("rate limited: {message}")]
    RateLimited {
        /// What the provider said.
        message: String,
        /// When to try again, if the provider said.
        retry_after: Option<Duration>,
    },

    /// The provider reported a failure.
    #[error("provider error{}: {message}", status.map(|s| format!(" ({s})")).unwrap_or_default())]
    Provider {
        /// The HTTP status, if any.
        status: Option<u16>,
        /// What the provider said.
        message: String,
    },

    /// The provider rejected the request as malformed.
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    /// A request or answer could not be (de)serialized.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// A stream broke off or carried something unreadable.
    #[error("stream error: {0}")]
    Stream(String),

    /// The model or provider cannot do this (an attachment kind, JSON mode, …).
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// Every route of a router failed or none fits.
    #[error("routing failed: {0}")]
    Routing(String),
}

impl ModelError {
    /// Whether retrying the same request has a realistic chance of succeeding.
    pub fn is_retryable(&self) -> bool {
        match self {
            ModelError::Network(_) | ModelError::Timeout(_) | ModelError::RateLimited { .. } => {
                true
            }
            ModelError::Provider { status, .. } => status.is_some_and(|s| s >= 500),
            _ => false,
        }
    }

    /// Server supplied hint for how long to wait before retrying.
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            ModelError::RateLimited { retry_after, .. } => *retry_after,
            _ => None,
        }
    }

    /// Maps an HTTP error status (and body) to the closest variant.
    pub fn from_status(status: u16, message: String, retry_after: Option<Duration>) -> Self {
        match status {
            401 | 403 => ModelError::Auth(message),
            429 => ModelError::RateLimited {
                message,
                retry_after,
            },
            s => ModelError::Provider {
                status: Some(s),
                message,
            },
        }
    }
}

impl From<serde_json::Error> for ModelError {
    fn from(e: serde_json::Error) -> Self {
        ModelError::Serialization(e.to_string())
    }
}

#[cfg(feature = "http")]
impl From<reqwest::Error> for ModelError {
    fn from(e: reqwest::Error) -> Self {
        if e.is_decode() {
            ModelError::Serialization(e.to_string())
        } else {
            ModelError::Network(e.to_string())
        }
    }
}
