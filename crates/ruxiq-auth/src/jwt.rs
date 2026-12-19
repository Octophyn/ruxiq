use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::http::HeaderMap;
use jsonwebtoken::jwk::JwkSet;
use jsonwebtoken::{Algorithm, DecodingKey, Validation, decode, decode_header};
use ruxiq_serve::{AuthError, Authenticator};
use ruxiq_tools::Principal;
use serde_json::Value;
use tokio::sync::Mutex;
use tokio::time::Instant;

use crate::claims::ClaimMapping;

/// The bearer token in an `Authorization` header.
pub(crate) fn bearer(headers: &HeaderMap) -> Result<&str, AuthError> {
    headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            v.strip_prefix("Bearer ")
                .or_else(|| v.strip_prefix("bearer "))
        })
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .ok_or_else(|| {
            AuthError::unauthorized("missing credentials: send `Authorization: Bearer <token>`")
        })
}

struct JwksState {
    keys: HashMap<String, DecodingKey>,
    unnamed: Vec<DecodingKey>,
    fetched: Option<Instant>,
    last_forced: Option<Instant>,
    /// When a fetch last failed: an unreachable provider is not asked again until `min_refetch` has passed,
    /// so requests are not queued one by one behind its timeouts.
    failed: Option<Instant>,
}

/// A provider's public keys, fetched from its JWKS URL and refreshed when they age or an unknown key id shows up.
struct Jwks {
    url: String,
    http: reqwest::Client,
    ttl: Duration,
    /// An unknown key id forces a refresh at most this often, so garbage tokens cannot make us hammer the provider.
    min_refetch: Duration,
    state: Mutex<JwksState>,
}

impl Jwks {
    fn new(url: String) -> Self {
        Self {
            url,
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                .build()
                .expect("static client configuration"),
            ttl: Duration::from_secs(600),
            min_refetch: Duration::from_secs(30),
            state: Mutex::new(JwksState {
                keys: HashMap::new(),
                unnamed: vec![],
                fetched: None,
                last_forced: None,
                failed: None,
            }),
        }
    }

    async fn refresh(&self, s: &mut JwksState) -> Result<(), String> {
        if s.failed.is_some_and(|t| t.elapsed() < self.min_refetch) {
            return Err("the key provider failed moments ago; not asking again yet".into());
        }
        let result = match self.fetch().await {
            Ok(set) => self.apply(s, set),
            Err(e) => Err(e),
        };
        match &result {
            Ok(()) => s.failed = None,
            Err(_) => s.failed = Some(Instant::now()),
        }
        result
    }

    async fn fetch(&self) -> Result<JwkSet, String> {
        let set: JwkSet = self
            .http
            .get(&self.url)
            .send()
            .await
            .map_err(|e| e.to_string())?
            .error_for_status()
            .map_err(|e| e.to_string())?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        Ok(set)
    }

    fn apply(&self, s: &mut JwksState, set: JwkSet) -> Result<(), String> {
        let (mut keys, mut unnamed) = (HashMap::new(), vec![]);
        for jwk in &set.keys {
            // keys meant for encryption are not for verifying tokens
            if jwk
                .common
                .public_key_use
                .as_ref()
                .is_some_and(|u| !matches!(u, jsonwebtoken::jwk::PublicKeyUse::Signature))
            {
                continue;
            }
            let Ok(k) = DecodingKey::from_jwk(jwk) else {
                continue;
            };
            match &jwk.common.key_id {
                Some(id) => {
                    keys.insert(id.clone(), k);
                }
                None => unnamed.push(k),
            }
        }
        if keys.is_empty() && unnamed.is_empty() {
            return Err("the key set holds no usable signing keys".into());
        }
        s.keys = keys;
        s.unnamed = unnamed;
        s.fetched = Some(Instant::now());
        Ok(())
    }

    async fn key(&self, kid: Option<&str>) -> Result<DecodingKey, AuthError> {
        let mut s = self.state.lock().await;
        let stale = s.fetched.is_none_or(|t| t.elapsed() >= self.ttl);
        if stale && let Err(e) = self.refresh(&mut s).await {
            if s.keys.is_empty() && s.unnamed.is_empty() {
                return Err(AuthError::unauthorized(format!(
                    "cannot fetch the signing keys: {e}"
                )));
            }
            tracing::warn!(error = %e, "could not refresh the signing keys; using the ones we have");
        }
        let find = |s: &JwksState| match kid {
            Some(id) => s.keys.get(id).cloned(),
            None if s.keys.len() + s.unnamed.len() == 1 => s
                .keys
                .values()
                .next()
                .cloned()
                .or_else(|| s.unnamed.first().cloned()),
            None => None,
        };
        if let Some(k) = find(&s) {
            return Ok(k);
        }
        // a key we have not seen: the provider may have rotated, so look again, but not too often
        if s.last_forced
            .is_none_or(|t| t.elapsed() >= self.min_refetch)
        {
            s.last_forced = Some(Instant::now());
            if self.refresh(&mut s).await.is_ok()
                && let Some(k) = find(&s)
            {
                return Ok(k);
            }
        }
        Err(AuthError::unauthorized(
            "the token was signed with an unknown key",
        ))
    }
}

enum Source {
    Static(Vec<DecodingKey>),
    Jwks(Arc<Jwks>),
}

/// Verifies signed JWT access tokens (as issued by OIDC/OAuth providers such as Keycloak, Auth0, Entra ID, Okta, Google)
/// and turns their claims into a [`Principal`] through a [`ClaimMapping`].
///
/// The signature, expiry, not-before, issuer and audience are all checked; the accepted algorithms are an explicit list
/// (never `none`, and never a shared-secret algorithm for keys fetched from a provider). Audience checking is mandatory:
/// give the audience your tokens are issued for with [`audience`](Self::audience), or opt out with
/// [`any_audience`](Self::any_audience). Until one of those is called every token is refused.
pub struct JwtAuthenticator {
    source: Source,
    issuer: Option<String>,
    audience: Option<Vec<String>>,
    any_audience: bool,
    algorithms: Vec<Algorithm>,
    leeway: u64,
    mapping: ClaimMapping,
}

const ASYMMETRIC: [Algorithm; 6] = [
    Algorithm::RS256,
    Algorithm::RS384,
    Algorithm::RS512,
    Algorithm::PS256,
    Algorithm::ES256,
    Algorithm::ES384,
];

impl JwtAuthenticator {
    fn base(source: Source, algorithms: Vec<Algorithm>) -> Self {
        Self {
            source,
            issuer: None,
            audience: None,
            any_audience: false,
            algorithms,
            leeway: 30,
            mapping: ClaimMapping::default(),
        }
    }

    /// Tokens signed with a shared secret (HS256). Both sides hold the secret, so use it only between services you control.
    pub fn hs256(secret: &[u8]) -> Self {
        Self::base(
            Source::Static(vec![DecodingKey::from_secret(secret)]),
            vec![Algorithm::HS256],
        )
    }

    /// Tokens signed with the private half of this RSA public key (PEM), RS256.
    pub fn rsa_pem(public_key_pem: &[u8]) -> Result<Self, AuthError> {
        let k = DecodingKey::from_rsa_pem(public_key_pem)
            .map_err(|e| AuthError::unauthorized(format!("bad RSA key: {e}")))?;
        Ok(Self::base(Source::Static(vec![k]), vec![Algorithm::RS256]))
    }

    /// Keys published at a JWKS URL, refreshed every ten minutes and whenever an unknown key id appears.
    pub fn jwks(url: impl Into<String>) -> Self {
        Self::base(
            Source::Jwks(Arc::new(Jwks::new(url.into()))),
            ASYMMETRIC.to_vec(),
        )
    }

    /// Discovers an OpenID Connect provider from `{issuer}/.well-known/openid-configuration`: its keys, and the issuer to require.
    pub async fn oidc(issuer: &str) -> Result<Self, AuthError> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(10))
            .build()
            .map_err(|e| AuthError::unauthorized(e.to_string()))?;
        let url = format!(
            "{}/.well-known/openid-configuration",
            issuer.trim_end_matches('/')
        );
        let doc: Value = http
            .get(&url)
            .send()
            .await
            .and_then(|r| r.error_for_status())
            .map_err(|e| AuthError::unauthorized(format!("cannot read {url}: {e}")))?
            .json()
            .await
            .map_err(|e| AuthError::unauthorized(format!("{url} is not JSON: {e}")))?;
        // the document must name the issuer we asked about, or a lookalike could vouch for itself
        if doc["issuer"].as_str().map(|i| i.trim_end_matches('/'))
            != Some(issuer.trim_end_matches('/'))
        {
            return Err(AuthError::unauthorized(format!(
                "{url} names a different issuer ({})",
                doc["issuer"]
            )));
        }
        let jwks = doc["jwks_uri"]
            .as_str()
            .ok_or_else(|| AuthError::unauthorized("the discovery document has no jwks_uri"))?;
        let mut a = Self::jwks(jwks);
        a.issuer = Some(doc["issuer"].as_str().unwrap_or(issuer).to_string());
        Ok(a)
    }

    /// The issuer (`iss`) tokens must carry.
    pub fn issuer(mut self, issuer: impl Into<String>) -> Self {
        self.issuer = Some(issuer.into());
        self
    }

    /// The audience (`aud`) tokens must carry: normally your API's identifier or client id.
    pub fn audience(mut self, audience: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.audience = Some(audience.into_iter().map(Into::into).collect());
        self
    }

    /// Accept tokens for any audience. Almost never right for a provider shared with other applications.
    pub fn any_audience(mut self) -> Self {
        self.any_audience = true;
        self
    }

    /// Seconds of clock difference tolerated for `exp` and `nbf` (default 30).
    pub fn leeway(mut self, secs: u64) -> Self {
        self.leeway = secs;
        self
    }

    /// How the token's claims become a principal.
    pub fn mapping(mut self, m: ClaimMapping) -> Self {
        self.mapping = m;
        self
    }

    /// How often the key set is re-read at most when nothing is wrong (default ten minutes).
    pub fn key_ttl(mut self, ttl: Duration) -> Self {
        if let Source::Jwks(j) = &mut self.source {
            Arc::get_mut(j).expect("configure before sharing").ttl = ttl;
        }
        self
    }

    /// Verifies a token and returns its claims.
    pub async fn verify(&self, token: &str) -> Result<Value, AuthError> {
        if self.audience.is_none() && !self.any_audience {
            tracing::error!("JwtAuthenticator has no audience configured; refusing every token");
            return Err(AuthError::unauthorized(
                "the server is not fully configured: no token audience is set",
            ));
        }
        let header = decode_header(token)
            .map_err(|_| AuthError::unauthorized("that is not a valid token"))?;
        if !self.algorithms.contains(&header.alg) {
            return Err(AuthError::unauthorized(format!(
                "tokens signed with {:?} are not accepted",
                header.alg
            )));
        }
        let mut v = Validation::new(header.alg);
        // the header's algorithm was checked against the allowed list above; the library wants a single key family here
        v.algorithms = vec![header.alg];
        v.leeway = self.leeway;
        v.validate_nbf = true;
        v.set_required_spec_claims(&["exp", "sub"]);
        if let Some(i) = &self.issuer {
            v.set_issuer(&[i.as_str()]);
        }
        match &self.audience {
            Some(a) => v.set_audience(a),
            None => v.validate_aud = false,
        }
        let candidates: Vec<DecodingKey> = match &self.source {
            Source::Static(keys) => keys.clone(),
            Source::Jwks(j) => vec![j.key(header.kid.as_deref()).await?],
        };
        let mut last = None;
        for key in &candidates {
            match decode::<Value>(token, key, &v) {
                Ok(data) => return Ok(data.claims),
                Err(e) => last = Some(e),
            }
        }
        use jsonwebtoken::errors::ErrorKind as K;
        let why = match last.map(|e| e.into_kind()) {
            Some(K::ExpiredSignature) => "the token has expired",
            Some(K::ImmatureSignature) => "the token is not valid yet",
            Some(K::InvalidAudience) => "the token is for a different audience",
            Some(K::InvalidIssuer) => "the token was issued by someone else",
            Some(K::InvalidSignature) => "the token's signature is wrong",
            Some(K::MissingRequiredClaim(_)) => "the token lacks a required claim",
            _ => "the token is not valid",
        };
        Err(AuthError::unauthorized(why))
    }
}

#[async_trait]
impl Authenticator for JwtAuthenticator {
    async fn authenticate(&self, headers: &HeaderMap) -> Result<Principal, AuthError> {
        let claims = self.verify(bearer(headers)?).await?;
        self.mapping.principal(&claims)
    }
}
