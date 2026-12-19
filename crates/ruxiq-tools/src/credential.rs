//! Secrets for tools that call other services, looked up per call so they can depend on who is calling.

use std::collections::BTreeMap;

use async_trait::async_trait;

use crate::{ToolContext, ToolError};

/// A secret for one security scheme. `Debug` never shows it.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Credential {
    /// A bearer token, OAuth access token or API key: whatever the scheme sends as one value.
    Token(String),
    /// HTTP basic authentication.
    Basic {
        /// The user name.
        username: String,
        /// The password.
        password: String,
    },
}

impl Credential {
    /// A token.
    pub fn token(value: impl Into<String>) -> Self {
        Self::Token(value.into())
    }

    /// Basic authentication.
    pub fn basic(username: impl Into<String>, password: impl Into<String>) -> Self {
        Self::Basic {
            username: username.into(),
            password: password.into(),
        }
    }
}

impl std::fmt::Debug for Credential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Token(_) => f.write_str("Credential::Token(<redacted>)"),
            Self::Basic { username, .. } => write!(f, "Credential::Basic({username}, <redacted>)"),
        }
    }
}

/// Supplies credentials by security-scheme name (for OpenAPI tools, the names under `components.securitySchemes`).
///
/// It sees the call's [`ToolContext`], so it can return the calling user's own token (from a vault, an OAuth token
/// store, or [`Extensions`](crate::Extensions) your code passed down). Return `Ok(None)` when you have nothing for the
/// scheme.
#[async_trait]
pub trait CredentialProvider: Send + Sync {
    /// The credential for `scheme` on this call.
    async fn credential(
        &self,
        scheme: &str,
        ctx: &ToolContext,
    ) -> Result<Option<Credential>, ToolError>;
}

/// Credentials from environment variables, read at call time (so rotated secrets are picked up).
#[derive(Debug, Clone, Default)]
pub struct EnvCredentials {
    schemes: BTreeMap<String, EnvSource>,
}

#[derive(Debug, Clone)]
enum EnvSource {
    Token(String),
    Basic(String, String),
}

impl EnvCredentials {
    /// No schemes yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// `scheme`'s token, bearer token or API key is in `var`.
    pub fn token(mut self, scheme: impl Into<String>, var: impl Into<String>) -> Self {
        self.schemes
            .insert(scheme.into(), EnvSource::Token(var.into()));
        self
    }

    /// `scheme` is basic authentication with the user name in `user_var` and the password in `password_var`.
    pub fn basic(
        mut self,
        scheme: impl Into<String>,
        user_var: impl Into<String>,
        password_var: impl Into<String>,
    ) -> Self {
        self.schemes.insert(
            scheme.into(),
            EnvSource::Basic(user_var.into(), password_var.into()),
        );
        self
    }
}

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

#[async_trait]
impl CredentialProvider for EnvCredentials {
    async fn credential(
        &self,
        scheme: &str,
        _ctx: &ToolContext,
    ) -> Result<Option<Credential>, ToolError> {
        Ok(match self.schemes.get(scheme) {
            Some(EnvSource::Token(v)) => var(v).map(Credential::Token),
            Some(EnvSource::Basic(u, p)) => match (var(u), var(p)) {
                (Some(u), Some(p)) => Some(Credential::basic(u, p)),
                _ => None,
            },
            None => None,
        })
    }
}

/// Fixed credentials, for tests and for secrets your code already holds.
#[derive(Debug, Clone, Default)]
pub struct StaticCredentials {
    schemes: BTreeMap<String, Credential>,
}

impl StaticCredentials {
    /// No schemes yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Uses `credential` for `scheme`.
    pub fn with(mut self, scheme: impl Into<String>, credential: Credential) -> Self {
        self.schemes.insert(scheme.into(), credential);
        self
    }
}

#[async_trait]
impl CredentialProvider for StaticCredentials {
    async fn credential(
        &self,
        scheme: &str,
        _ctx: &ToolContext,
    ) -> Result<Option<Credential>, ToolError> {
        Ok(self.schemes.get(scheme).cloned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secrets_never_print() {
        let s = format!(
            "{:?} {:?}",
            Credential::token("sk-1"),
            Credential::basic("ada", "pw")
        );
        assert!(
            !s.contains("sk-1") && !s.contains("pw") && s.contains("ada"),
            "{s}"
        );
    }

    #[tokio::test]
    async fn env_and_static() {
        let ctx = ToolContext::new("c");
        let env = EnvCredentials::new().token("api", "RUXIQ_TEST_UNSET_VAR_XYZ");
        assert_eq!(env.credential("api", &ctx).await.unwrap(), None);
        assert_eq!(env.credential("other", &ctx).await.unwrap(), None);
        let st = StaticCredentials::new().with("api", Credential::token("t"));
        assert_eq!(
            st.credential("api", &ctx).await.unwrap(),
            Some(Credential::token("t"))
        );
    }
}
