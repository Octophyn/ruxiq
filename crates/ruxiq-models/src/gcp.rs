//! Google Cloud access tokens, for Gemini on Vertex AI.
//!
//! [`TokenProvider`] is the extension point: anything that can produce an OAuth access token works. Built in are
//! a fixed token, the metadata server (Compute Engine, Cloud Run, GKE workload identity) and gcloud user
//! credentials (`gcloud auth application-default login`). Service-account key files are deliberately not read:
//! prefer an attached service account or workload identity, or implement [`TokenProvider`] with the auth library
//! of your choice.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::Mutex;

use crate::error::ModelError;
use crate::http::{build_client, check_status};

/// Produces OAuth access tokens for Google Cloud APIs. Implementations should cache tokens until shortly before
/// they expire; the built-in providers do.
#[async_trait]
pub trait TokenProvider: Send + Sync {
    /// A valid access token.
    async fn token(&self) -> Result<String, ModelError>;
}

#[async_trait]
impl<T: TokenProvider + ?Sized> TokenProvider for Arc<T> {
    async fn token(&self) -> Result<String, ModelError> {
        (**self).token().await
    }
}

/// A token you already have (for example from `gcloud auth print-access-token`). It is not refreshed.
pub struct StaticToken(String);

impl StaticToken {
    /// Wraps `token`.
    pub fn new(token: impl Into<String>) -> Self {
        Self(token.into())
    }
}

impl fmt::Debug for StaticToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StaticToken(<redacted>)")
    }
}

#[async_trait]
impl TokenProvider for StaticToken {
    async fn token(&self) -> Result<String, ModelError> {
        Ok(self.0.clone())
    }
}

/// Refresh this long before the token expires.
const EARLY: Duration = Duration::from_secs(120);

#[derive(Default)]
struct Cached {
    token: Option<(String, Instant)>,
}

impl Cached {
    fn get(&self) -> Option<String> {
        self.token
            .as_ref()
            .filter(|(_, expires)| Instant::now() + EARLY < *expires)
            .map(|(t, _)| t.clone())
    }

    fn put(&mut self, v: &Value) -> Result<String, ModelError> {
        let token = v["access_token"]
            .as_str()
            .filter(|t| !t.is_empty())
            .ok_or_else(|| ModelError::Auth("the token response had no access_token".into()))?
            .to_owned();
        let ttl = v["expires_in"].as_u64().unwrap_or(300);
        self.token = Some((token.clone(), Instant::now() + Duration::from_secs(ttl)));
        Ok(token)
    }
}

/// The service account attached to the machine or workload, from the metadata server.
pub struct MetadataServer {
    client: reqwest::Client,
    url: String,
    cache: Mutex<Cached>,
}

impl MetadataServer {
    /// The standard metadata server, `metadata.google.internal`.
    pub fn new() -> Result<Self, ModelError> {
        Self::at("http://metadata.google.internal")
    }

    /// A different metadata server address (tests, emulators).
    pub fn at(base: &str) -> Result<Self, ModelError> {
        Ok(Self {
            client: build_client()?,
            url: format!(
                "{}/computeMetadata/v1/instance/service-accounts/default/token",
                base.trim_end_matches('/')
            ),
            cache: Mutex::new(Cached::default()),
        })
    }
}

#[async_trait]
impl TokenProvider for MetadataServer {
    async fn token(&self) -> Result<String, ModelError> {
        let mut cache = self.cache.lock().await;
        if let Some(t) = cache.get() {
            return Ok(t);
        }
        let resp = self
            .client
            .get(&self.url)
            .header("Metadata-Flavor", "Google")
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .map_err(|e| ModelError::Auth(format!("the metadata server is not reachable: {e}")))?;
        let v: Value = check_status(resp).await?.json().await?;
        cache.put(&v)
    }
}

/// gcloud user credentials: a refresh token from `gcloud auth application-default login`.
pub struct AuthorizedUser {
    client: reqwest::Client,
    client_id: String,
    client_secret: String,
    refresh_token: String,
    token_url: String,
    cache: Mutex<Cached>,
}

impl fmt::Debug for AuthorizedUser {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuthorizedUser")
            .field("client_id", &self.client_id)
            .finish_non_exhaustive()
    }
}

impl AuthorizedUser {
    /// Reads an `authorized_user` credentials file.
    pub fn from_file(path: &Path) -> Result<Self, ModelError> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| ModelError::Config(format!("cannot read {}: {e}", path.display())))?;
        let v: Value = serde_json::from_str(&raw)
            .map_err(|e| ModelError::Config(format!("{} is not JSON: {e}", path.display())))?;
        Self::from_json(&v)
    }

    /// Credentials from a parsed credentials file.
    pub fn from_json(v: &Value) -> Result<Self, ModelError> {
        match v["type"].as_str() {
            Some("authorized_user") => {}
            Some(other) => {
                return Err(ModelError::Config(format!(
                    "`{other}` credentials are not supported; use gcloud user credentials, the metadata server, \
                     or your own TokenProvider"
                )));
            }
            None => return Err(ModelError::Config("credentials have no `type`".into())),
        }
        let field = |k: &str| {
            v[k].as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| ModelError::Config(format!("credentials have no `{k}`")))
        };
        Ok(Self {
            client: build_client()?,
            client_id: field("client_id")?,
            client_secret: field("client_secret")?,
            refresh_token: field("refresh_token")?,
            token_url: "https://oauth2.googleapis.com/token".into(),
            cache: Mutex::new(Cached::default()),
        })
    }

    /// A different token endpoint (tests).
    pub fn token_url(mut self, url: impl Into<String>) -> Self {
        self.token_url = url.into();
        self
    }
}

#[async_trait]
impl TokenProvider for AuthorizedUser {
    async fn token(&self) -> Result<String, ModelError> {
        let mut cache = self.cache.lock().await;
        if let Some(t) = cache.get() {
            return Ok(t);
        }
        let resp = self
            .client
            .post(&self.token_url)
            .form(&[
                ("grant_type", "refresh_token"),
                ("client_id", self.client_id.as_str()),
                ("client_secret", self.client_secret.as_str()),
                ("refresh_token", self.refresh_token.as_str()),
            ])
            .send()
            .await?;
        let v: Value = check_status(resp).await?.json().await?;
        cache.put(&v)
    }
}

/// Where gcloud keeps application-default credentials.
fn adc_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("GOOGLE_APPLICATION_CREDENTIALS")
        && !p.is_empty()
    {
        return Some(PathBuf::from(p));
    }
    let config = match std::env::var("CLOUDSDK_CONFIG") {
        Ok(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ if cfg!(windows) => PathBuf::from(std::env::var("APPDATA").ok()?).join("gcloud"),
        _ => PathBuf::from(std::env::var("HOME").ok()?).join(".config/gcloud"),
    };
    let path = config.join("application_default_credentials.json");
    path.exists().then_some(path)
}

/// Application-default credentials: the file gcloud wrote (or `GOOGLE_APPLICATION_CREDENTIALS` names) when there
/// is one, otherwise the metadata server.
pub fn default_credentials() -> Result<Arc<dyn TokenProvider>, ModelError> {
    match adc_path() {
        Some(path) => Ok(Arc::new(AuthorizedUser::from_file(&path)?)),
        None => Ok(Arc::new(MetadataServer::new()?)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn refuses_other_credential_types() {
        let err = AuthorizedUser::from_json(&json!({ "type": "service_account" })).unwrap_err();
        assert!(matches!(err, ModelError::Config(m) if m.contains("service_account")));
        let ok = AuthorizedUser::from_json(&json!({
            "type": "authorized_user", "client_id": "id", "client_secret": "s", "refresh_token": "r"
        }))
        .unwrap();
        assert!(!format!("{ok:?}").contains("\"r\""));
    }

    #[test]
    fn cache_expires_early() {
        let mut c = Cached::default();
        assert_eq!(
            c.put(&json!({ "access_token": "t", "expires_in": 3600 }))
                .unwrap(),
            "t"
        );
        assert_eq!(c.get().as_deref(), Some("t"));
        c.put(&json!({ "access_token": "t2", "expires_in": 60 }))
            .unwrap();
        assert_eq!(c.get(), None, "a token about to expire is refreshed");
    }
}
