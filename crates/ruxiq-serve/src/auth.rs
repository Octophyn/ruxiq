use std::collections::HashMap;

use async_trait::async_trait;
use axum::http::HeaderMap;
use ruxiq_tools::Principal;

/// Why a request was refused.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AuthError {
    /// Shown to the caller.
    pub message: String,
    /// The caller is known but not allowed (HTTP 403), as opposed to not identified (HTTP 401).
    pub forbidden: bool,
}

impl std::fmt::Display for AuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for AuthError {}

impl AuthError {
    /// The caller could not be identified.
    pub fn unauthorized(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            forbidden: false,
        }
    }

    /// The caller is identified but may not do this.
    pub fn forbidden(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            forbidden: true,
        }
    }
}

/// Turns a request's headers into the identity tools act for.
#[async_trait]
pub trait Authenticator: Send + Sync {
    /// The caller of this request, or why it is refused.
    async fn authenticate(&self, headers: &HeaderMap) -> Result<Principal, AuthError>;
}

/// API keys sent as `Authorization: Bearer <key>` or `X-API-Key: <key>`, each mapped to a principal
/// (so a key carries a user, tenant and permissions).
#[derive(Default)]
pub struct ApiKeys {
    keys: HashMap<String, Principal>,
}

impl ApiKeys {
    /// No keys yet: every request is refused.
    pub fn new() -> Self {
        Self::default()
    }

    /// Accepts `key` as a bearer token, acting as `principal`.
    pub fn key(mut self, key: impl Into<String>, principal: Principal) -> Self {
        self.keys.insert(key.into(), principal);
        self
    }
}

/// Compares in time that does not depend on where the strings differ.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

#[async_trait]
impl Authenticator for ApiKeys {
    async fn authenticate(&self, headers: &HeaderMap) -> Result<Principal, AuthError> {
        let presented = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| {
                v.strip_prefix("Bearer ")
                    .or_else(|| v.strip_prefix("bearer "))
            })
            .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()))
            .ok_or_else(|| {
                AuthError::unauthorized("missing credentials: send `Authorization: Bearer <key>`")
            })?;
        // an empty value never authenticates, even if an empty key was registered (an unset variable, say)
        if presented.trim().is_empty() {
            return Err(AuthError::unauthorized("empty credentials"));
        }
        // check every key so the time taken does not reveal how many characters matched
        let mut found = None;
        for (k, p) in &self.keys {
            if same(k, presented) {
                found = Some(p.clone());
            }
        }
        found.ok_or_else(|| AuthError::unauthorized("unknown API key"))
    }
}

/// Lets every request through as one fixed principal. For local development and trusted networks only.
pub struct NoAuth(pub Principal);

#[async_trait]
impl Authenticator for NoAuth {
    async fn authenticate(&self, _: &HeaderMap) -> Result<Principal, AuthError> {
        Ok(self.0.clone())
    }
}
