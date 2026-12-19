use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use axum::http::HeaderMap;
use ruxiq_serve::{AuthError, Authenticator};
use ruxiq_tools::Principal;
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::time::Instant;

use crate::claims::ClaimMapping;
use crate::jwt::bearer;

fn form_encode(s: &str) -> String {
    s.bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}

/// Checks opaque access tokens with the provider (OAuth 2.0 token introspection, RFC 7662). Use it for providers
/// that do not issue JWTs, or when tokens must be revocable immediately. Answers are cached briefly.
pub struct IntrospectionAuthenticator {
    endpoint: String,
    client_id: String,
    client_secret: String,
    http: reqwest::Client,
    ttl: Duration,
    cache: Mutex<HashMap<[u8; 32], (Instant, Principal)>>,
    mapping: ClaimMapping,
}

impl IntrospectionAuthenticator {
    /// Checks tokens at the OAuth 2.0 introspection `endpoint` (RFC 7662), authenticating as the client `client_id`. Load the secret from a secret manager or the environment.
    pub fn new(
        endpoint: impl Into<String>,
        client_id: impl Into<String>,
        client_secret: impl Into<String>,
    ) -> Self {
        Self {
            endpoint: endpoint.into(),
            client_id: client_id.into(),
            client_secret: client_secret.into(),
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                .build()
                .expect("static client configuration"),
            ttl: Duration::from_secs(60),
            cache: Mutex::new(HashMap::new()),
            mapping: ClaimMapping::default(),
        }
    }

    /// How the introspection answer becomes a principal.
    pub fn mapping(mut self, m: ClaimMapping) -> Self {
        self.mapping = m;
        self
    }

    /// How long a positive answer is reused (default 60 seconds). Revoked tokens stay usable this long.
    pub fn cache_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = ttl;
        self
    }
}

#[async_trait]
impl Authenticator for IntrospectionAuthenticator {
    async fn authenticate(&self, headers: &HeaderMap) -> Result<Principal, AuthError> {
        let token = bearer(headers)?;
        // the cache is keyed by a hash so tokens themselves are not kept in memory
        let key: [u8; 32] = Sha256::digest(token.as_bytes()).into();
        if let Some((until, p)) = self
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            && *until > Instant::now()
        {
            return Ok(p.clone());
        }
        let resp = self
            .http
            .post(&self.endpoint)
            .basic_auth(&self.client_id, Some(&self.client_secret))
            .header("Content-Type", "application/x-www-form-urlencoded")
            .body(format!(
                "token={}&token_type_hint=access_token",
                form_encode(token)
            ))
            .send()
            .await
            .map_err(|e| AuthError::unauthorized(format!("the token could not be checked: {e}")))?;
        if !resp.status().is_success() {
            return Err(AuthError::unauthorized(format!(
                "the token could not be checked (HTTP {})",
                resp.status()
            )));
        }
        let claims: Value = resp.json().await.map_err(|e| {
            AuthError::unauthorized(format!("the introspection answer is not JSON: {e}"))
        })?;
        if claims["active"] != Value::Bool(true) {
            return Err(AuthError::unauthorized("the token is not active"));
        }
        let principal = self.mapping.principal(&claims)?;
        // never reuse an answer beyond the token's own expiry
        let mut keep = self.ttl;
        if let Some(exp) = claims["exp"].as_u64() {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            keep = keep.min(Duration::from_secs(exp.saturating_sub(now)));
        }
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.retain(|_, (until, _)| *until > Instant::now());
        if cache.len() < 10_000 {
            cache.insert(key, (Instant::now() + keep, principal.clone()));
        }
        Ok(principal)
    }
}
