//! Claims made by modules/auth.md.
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::HeaderMap;
use ruxiq_auth::*;
use ruxiq_serve::{ApiKeys, Authenticator};
use ruxiq_tools::Principal;
use jsonwebtoken::{Algorithm, EncodingKey, Header, encode};
use serde_json::{Value, json};

const SECRET: &[u8] = b"claims-secret-claims-secret-claims-secret";
fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() }
fn token(extra: Value) -> String {
    let mut c = json!({"sub": "alice", "aud": "ruxiq-api", "exp": now() + 600, "tid": "acme", "scope": "agents:bot:run profile", "roles": ["admin"], "department": "finance"});
    for (k, v) in extra.as_object().cloned().unwrap_or_default() {
        if v.is_null() { c.as_object_mut().unwrap().remove(&k); } else { c[k] = v; }
    }
    encode(&Header::new(Algorithm::HS256), &c, &EncodingKey::from_secret(SECRET)).unwrap()
}
fn h(token: &str) -> HeaderMap {
    let mut m = HeaderMap::new();
    m.insert("authorization", format!("Bearer {token}").parse().unwrap());
    m
}
fn mapping() -> ClaimMapping {
    ClaimMapping::new().tenant_claim("tid").role("admin", ["agents:*:approve"]).when("department", "finance", ["reports:read"])
}

#[tokio::test]
async fn the_audience_is_mandatory_and_fails_closed() {
    let no_aud = JwtAuthenticator::hs256(SECRET).mapping(mapping());
    let e = no_aud.authenticate(&h(&token(json!({})))).await.unwrap_err();
    assert!(e.message.contains("audience"), "{e}");
    assert!(no_aud.authenticate(&h(&token(json!({})))).await.is_err(), "until an audience is configured every token is refused");
    let ok = JwtAuthenticator::hs256(SECRET).audience(["ruxiq-api"]).mapping(mapping());
    assert!(ok.authenticate(&h(&token(json!({})))).await.is_ok());
    assert!(ok.authenticate(&h(&token(json!({"aud": "other-app"})))).await.is_err(), "a token for another audience");
    assert!(ok.authenticate(&h(&token(json!({"exp": now() - 3600})))).await.is_err(), "expired");
    assert!(JwtAuthenticator::hs256(SECRET).any_audience().mapping(mapping()).authenticate(&h(&token(json!({"aud": "other-app"})))).await.is_ok(), "any_audience opts out");
    let wrong_key = JwtAuthenticator::hs256(b"a-different-secret-a-different-secret!!").audience(["ruxiq-api"]);
    assert!(wrong_key.authenticate(&h(&token(json!({})))).await.is_err(), "bad signature");
    assert!(ok.authenticate(&HeaderMap::new()).await.is_err(), "no token");
}

#[tokio::test]
async fn claims_become_a_principal_with_union_of_scopes_roles_and_attributes() {
    let jwt = JwtAuthenticator::hs256(SECRET).audience(["ruxiq-api"]).mapping(mapping());
    let p = jwt.authenticate(&h(&token(json!({})))).await.unwrap();
    assert_eq!((p.subject.as_deref(), p.tenant.as_deref()), (Some("alice"), Some("acme")));
    for perm in ["agents:bot:run", "profile", "agents:*:approve", "reports:read"] {
        assert!(p.permissions.contains(perm), "{perm} missing from {:?}", p.permissions);
    }
    assert!(p.missing(&["agents:support:approve".to_string()]).is_none(), "a granted wildcard covers it");
    // tenant is required by default when a tenant claim is configured
    assert!(jwt.authenticate(&h(&token(json!({"tid": null})))).await.is_err());
    let lenient = JwtAuthenticator::hs256(SECRET).audience(["ruxiq-api"]).mapping(mapping().tenant_optional());
    assert!(lenient.authenticate(&h(&token(json!({"tid": null})))).await.is_ok());
    // scopes_are_not_permissions
    let m = ClaimMapping::new().tenant_claim("tid").scopes_are_not_permissions();
    let p = m.principal(&json!({"sub": "a", "tid": "t", "scope": "agents:bot:run"})).unwrap();
    assert!(p.permissions.is_empty());
    // unknown roles grant nothing
    let p = ClaimMapping::new().role("admin", ["x"]).principal(&json!({"sub": "a", "roles": ["intern"]})).unwrap();
    assert!(p.permissions.is_empty());
    // dotted claim paths and list claims
    assert_eq!(claim_list(&json!({"scope": "a b,c"}), "scope"), vec!["a", "b", "c"]);
    assert_eq!(claim_list(&json!({"realm_access": {"roles": ["x", "y"]}}), "realm_access.roles"), vec!["x", "y"]);
}

#[tokio::test]
async fn any_of_accepts_the_first_matching_mechanism() {
    let services = ApiKeys::new().key("svc-key", Principal::anonymous().subject("billing").tenant("acme"));
    let people = JwtAuthenticator::hs256(SECRET).audience(["ruxiq-api"]).mapping(mapping());
    let any = AnyOf::new(vec![std::sync::Arc::new(services), std::sync::Arc::new(people)]);
    assert_eq!(any.authenticate(&h("svc-key")).await.unwrap().subject.as_deref(), Some("billing"));
    assert_eq!(any.authenticate(&h(&token(json!({})))).await.unwrap().subject.as_deref(), Some("alice"));
    assert!(any.authenticate(&h("garbage")).await.is_err());
}

#[tokio::test]
async fn api_keys_accept_bearer_and_x_api_key() {
    let keys = ApiKeys::new().key("k1", Principal::anonymous().subject("a"));
    assert!(keys.authenticate(&h("k1")).await.is_ok());
    let mut m = HeaderMap::new();
    m.insert("x-api-key", "k1".parse().unwrap());
    assert!(keys.authenticate(&m).await.is_ok());
    assert!(keys.authenticate(&h("k2")).await.is_err());
}
