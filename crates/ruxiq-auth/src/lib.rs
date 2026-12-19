//! Identity for Ruxiq servers: OAuth 2.0 / OpenID Connect tokens, mapped to who the caller is and what they may do.
//!
//! * [`JwtAuthenticator`] verifies signed access tokens against an OIDC provider's published keys (JWKS), a static
//!   key or a shared secret; checks signature, expiry, issuer and audience; refreshes keys on rotation.
//! * [`IntrospectionAuthenticator`] asks the provider whether an opaque token is active (RFC 7662).
//! * [`ClaimMapping`] turns claims into a [`ruxiq_tools::Principal`]: subject, tenant, scopes as
//!   permissions, roles expanded to permissions (RBAC), and attribute rules (ABAC).
//! * [`AnyOf`] accepts any one of several authenticators (API keys for services, tokens for people).
//!
//! These implement `ruxiq_serve::Authenticator`, so they plug into the HTTP server and the A2A server;
//! `Server::require_permission` then enforces per-agent permissions.
#![warn(missing_docs)]

mod claims;
mod introspect;
mod jwt;

use async_trait::async_trait;
use axum::http::HeaderMap;
use ruxiq_serve::{AuthError, Authenticator};
use ruxiq_tools::Principal;
use std::sync::Arc;

pub use claims::{AttributeRule, ClaimMapping, claim, claim_list};
pub use introspect::IntrospectionAuthenticator;
pub use jwt::JwtAuthenticator;

/// Tries each authenticator in order and accepts the first that recognises the caller.
pub struct AnyOf(Vec<Arc<dyn Authenticator>>);

impl AnyOf {
    /// Tries `authenticators` in order; the first that recognises the request decides.
    pub fn new(authenticators: Vec<Arc<dyn Authenticator>>) -> Self {
        Self(authenticators)
    }
}

#[async_trait]
impl Authenticator for AnyOf {
    async fn authenticate(&self, headers: &HeaderMap) -> Result<Principal, AuthError> {
        let mut reasons = vec![];
        for a in &self.0 {
            match a.authenticate(headers).await {
                Ok(p) => return Ok(p),
                // a caller who is recognised but not allowed should hear that, not a vaguer message from another scheme
                Err(e) if e.forbidden => return Err(e),
                Err(e) => reasons.push(e.message),
            }
        }
        Err(AuthError::unauthorized(if reasons.is_empty() {
            "no way to authenticate is configured".to_string()
        } else {
            reasons.join("; ")
        }))
    }
}
