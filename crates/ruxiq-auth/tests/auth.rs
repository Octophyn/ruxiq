use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::HeaderMap;
use axum::routing::{get, post};
use axum::{Json, Router};
use jsonwebtoken::{Algorithm, EncodingKey, Header, encode};
use ruxiq_agent::Agent;
use ruxiq_auth::*;
use ruxiq_serve::{ApiKeys, AuthError, Authenticator, Server};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::Principal;
use serde_json::{Value, json};

const PRIVATE: &str = include_str!("keys/test_rsa_private.pem");
const PUBLIC: &str = include_str!("keys/test_rsa_public.pem");
const N: &str = include_str!("keys/jwk_n.txt");

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

fn claims(extra: Value) -> Value {
    let mut c = json!({"sub": "alice", "iss": "https://idp.example", "aud": "ruxiq-api", "exp": now() + 600, "iat": now(), "tid": "acme", "scope": "agents:bot:run profile"});
    for (k, v) in extra.as_object().cloned().unwrap_or_default() {
        if v.is_null() {
            c.as_object_mut().unwrap().remove(&k);
        } else {
            c[k] = v;
        }
    }
    c
}

fn hs(secret: &[u8], c: &Value) -> String {
    encode(
        &Header::new(Algorithm::HS256),
        c,
        &EncodingKey::from_secret(secret),
    )
    .unwrap()
}

fn rs(kid: &str, c: &Value) -> String {
    let mut h = Header::new(Algorithm::RS256);
    h.kid = Some(kid.into());
    encode(
        &h,
        c,
        &EncodingKey::from_rsa_pem(PRIVATE.as_bytes()).unwrap(),
    )
    .unwrap()
}

fn headers(token: &str) -> HeaderMap {
    let mut h = HeaderMap::new();
    h.insert("authorization", format!("Bearer {token}").parse().unwrap());
    h
}

async fn ok(a: &impl Authenticator, token: &str) -> Principal {
    a.authenticate(&headers(token)).await.unwrap()
}

async fn err(a: &impl Authenticator, token: &str) -> AuthError {
    a.authenticate(&headers(token)).await.unwrap_err()
}

fn shared() -> JwtAuthenticator {
    JwtAuthenticator::hs256(b"s3cret")
        .issuer("https://idp.example")
        .audience(["ruxiq-api"])
        .mapping(ClaimMapping::new().tenant_claim("tid"))
}

// ---- verification

#[tokio::test]
async fn a_valid_token_becomes_a_principal_with_tenant_and_permissions() {
    let p = ok(&shared(), &hs(b"s3cret", &claims(json!({})))).await;
    assert_eq!(
        (p.subject.as_deref(), p.tenant.as_deref()),
        (Some("alice"), Some("acme"))
    );
    assert!(p.permissions.contains("agents:bot:run") && p.permissions.contains("profile"));
    assert!(
        p.missing(&["agents:bot:run".to_string()]).is_none()
            && p.missing(&["admin".to_string()]).is_some()
    );
}

#[tokio::test]
async fn bad_tokens_are_refused_with_a_reason() {
    let a = shared();
    assert!(
        err(&a, &hs(b"s3cret", &claims(json!({"exp": now() - 3600}))))
            .await
            .message
            .contains("expired")
    );
    assert!(
        err(&a, &hs(b"wrong", &claims(json!({}))))
            .await
            .message
            .contains("signature")
    );
    assert!(
        err(&a, &hs(b"s3cret", &claims(json!({"aud": "someone-else"}))))
            .await
            .message
            .contains("audience")
    );
    assert!(
        err(
            &a,
            &hs(b"s3cret", &claims(json!({"iss": "https://evil.example"})))
        )
        .await
        .message
        .contains("issued by someone else")
    );
    assert!(
        err(&a, &hs(b"s3cret", &claims(json!({"nbf": now() + 3600}))))
            .await
            .message
            .contains("not valid yet")
    );
    assert!(
        err(&a, &hs(b"s3cret", &claims(json!({"exp": null}))))
            .await
            .message
            .contains("required claim"),
        "a token that never expires is refused"
    );
    assert!(
        err(&a, "not-a-jwt")
            .await
            .message
            .contains("not a valid token")
    );
    assert!(
        a.authenticate(&HeaderMap::new())
            .await
            .unwrap_err()
            .message
            .contains("missing credentials")
    );
    // a little clock drift is tolerated, a lot is not
    assert!(
        a.authenticate(&headers(&hs(
            b"s3cret",
            &claims(json!({"exp": now() - 10}))
        )))
        .await
        .is_ok()
    );
    // none of these is a "forbidden": the caller is simply not identified
    assert!(!err(&a, "x").await.forbidden);
}

#[tokio::test]
async fn an_unconfigured_audience_fails_closed() {
    let a = JwtAuthenticator::hs256(b"s3cret");
    let e = err(&a, &hs(b"s3cret", &claims(json!({})))).await;
    assert!(e.message.contains("not fully configured"), "{}", e.message);
    // opting out is explicit
    assert!(
        JwtAuthenticator::hs256(b"s3cret")
            .any_audience()
            .authenticate(&headers(&hs(b"s3cret", &claims(json!({})))))
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn algorithm_confusion_does_not_work() {
    // an attacker signs an HS256 token using the server's *public* key as the secret
    let a = JwtAuthenticator::rsa_pem(PUBLIC.as_bytes())
        .unwrap()
        .audience(["ruxiq-api"]);
    let forged = hs(PUBLIC.as_bytes(), &claims(json!({})));
    assert!(err(&a, &forged).await.message.contains("not accepted"));
    // the genuine token works
    assert_eq!(
        ok(&a, &rs("any", &claims(json!({}))))
            .await
            .subject
            .as_deref(),
        Some("alice")
    );
    // an unsigned token is never accepted
    let unsigned = format!(
        "{}.{}.",
        base64url(br#"{"alg":"none","typ":"JWT"}"#),
        base64url(claims(json!({})).to_string().as_bytes())
    );
    assert!(a.authenticate(&headers(&unsigned)).await.is_err());
    assert!(shared().authenticate(&headers(&unsigned)).await.is_err());
}

fn base64url(b: &[u8]) -> String {
    const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::new();
    for c in b.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..=c.len() {
            out.push(T[(n >> (18 - 6 * i) & 63) as usize] as char);
        }
    }
    out
}

// ---- claims to permissions

#[test]
fn claims_map_to_roles_attributes_and_nested_paths() {
    let m = ClaimMapping::new()
        .tenant_claim("https://example.com/tenant")
        .role_claims(["realm_access.roles"])
        .role("support", ["agents:bot:run", "runs:read"])
        .role("admin", ["*"])
        .when("department", "finance", ["reports:read"])
        .when("groups", "beta", ["agents:preview:run"])
        .scopes_are_not_permissions();
    let c = json!({
        "sub": "u1", "https://example.com/tenant": "globex", "scope": "openid email",
        "realm_access": {"roles": ["support", "unknown-role"]},
        "department": "finance", "groups": ["eng", "beta"]
    });
    let p = m.principal(&c).unwrap();
    assert_eq!(p.tenant.as_deref(), Some("globex"));
    let perms: Vec<_> = p.permissions.iter().cloned().collect();
    assert_eq!(
        perms,
        vec![
            "agents:bot:run",
            "agents:preview:run",
            "reports:read",
            "runs:read"
        ],
        "scopes granted nothing; roles and attributes did"
    );
    assert!(!p.permissions.contains("openid") && !p.permissions.contains("*"));
    let admin = m.principal(&json!({"sub": "a", "https://example.com/tenant": "t", "realm_access": {"roles": ["admin"]}})).unwrap();
    assert!(
        admin.missing(&["anything".to_string()]).is_none(),
        "`*` grants everything"
    );
}

#[test]
fn missing_subjects_and_tenants_are_refused() {
    let m = ClaimMapping::new().tenant_claim("tid");
    assert!(
        !m.principal(&json!({"scope": "x"})).unwrap_err().forbidden,
        "no sub: unidentified"
    );
    let e = m.principal(&json!({"sub": "u"})).unwrap_err();
    assert!(
        e.forbidden && e.message.contains("no tenant"),
        "a known user without a tenant is forbidden"
    );
    assert!(
        ClaimMapping::new()
            .tenant_claim("tid")
            .tenant_optional()
            .principal(&json!({"sub": "u"}))
            .unwrap()
            .tenant
            .is_none()
    );
    assert_eq!(
        claim_list(&json!({"scope": "a b,c"}), "scope"),
        vec!["a", "b", "c"]
    );
    assert_eq!(
        claim_list(&json!({"scp": ["x", "y"]}), "scp"),
        vec!["x", "y"]
    );
}

// ---- a provider that publishes keys

struct Idp {
    base: String,
    kid: Arc<std::sync::Mutex<String>>,
    jwks_hits: Arc<AtomicUsize>,
}

async fn idp(issuer_in_doc: Option<&'static str>) -> Idp {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let kid = Arc::new(std::sync::Mutex::new("k1".to_string()));
    let hits = Arc::new(AtomicUsize::new(0));
    let (b, k, h) = (base.clone(), kid.clone(), hits.clone());
    let app = Router::new()
        .route("/.well-known/openid-configuration", get({
            let b = b.clone();
            move || async move { Json(json!({"issuer": issuer_in_doc.map(String::from).unwrap_or(b.clone()), "jwks_uri": format!("{b}/jwks")})) }
        }))
        .route("/jwks", get(move || {
            let (k, h) = (k.clone(), h.clone());
            async move {
                h.fetch_add(1, Ordering::SeqCst);
                Json(json!({"keys": [{"kty": "RSA", "use": "sig", "alg": "RS256", "kid": *k.lock().unwrap(), "n": N, "e": "AQAB"}]}))
            }
        }));
    tokio::spawn(async move { axum::serve(listener, app).await });
    Idp {
        base,
        kid,
        jwks_hits: hits,
    }
}

#[tokio::test]
async fn oidc_discovery_finds_the_keys_and_the_issuer() {
    let idp = idp(None).await;
    let a = JwtAuthenticator::oidc(&idp.base)
        .await
        .unwrap()
        .audience(["ruxiq-api"]);
    let good = rs("k1", &claims(json!({"iss": idp.base})));
    assert_eq!(ok(&a, &good).await.subject.as_deref(), Some("alice"));
    // the issuer from discovery is enforced
    assert!(
        err(&a, &rs("k1", &claims(json!({"iss": "https://elsewhere"}))))
            .await
            .message
            .contains("someone else")
    );
    // a token with a key id the provider never published
    assert!(
        err(&a, &rs("ghost", &claims(json!({"iss": idp.base}))))
            .await
            .message
            .contains("unknown key")
    );
}

#[tokio::test]
async fn a_discovery_document_for_another_issuer_is_refused() {
    let idp = idp(Some("https://someone-else.example")).await;
    let e = JwtAuthenticator::oidc(&idp.base).await.err().unwrap();
    assert!(e.message.contains("different issuer"), "{}", e.message);
    assert!(JwtAuthenticator::oidc("http://127.0.0.1:1").await.is_err());
}

#[tokio::test]
async fn key_rotation_is_picked_up_without_hammering_the_provider() {
    let idp = idp(None).await;
    let a = JwtAuthenticator::oidc(&idp.base)
        .await
        .unwrap()
        .audience(["ruxiq-api"]);
    let c = claims(json!({"iss": idp.base}));
    ok(&a, &rs("k1", &c)).await;
    ok(&a, &rs("k1", &c)).await;
    assert_eq!(
        idp.jwks_hits.load(Ordering::SeqCst),
        1,
        "known keys are cached"
    );

    // the provider rotates to a new key id; the first token with it triggers one refresh
    *idp.kid.lock().unwrap() = "k2".into();
    assert_eq!(
        ok(&a, &rs("k2", &c)).await.subject.as_deref(),
        Some("alice")
    );
    assert_eq!(idp.jwks_hits.load(Ordering::SeqCst), 2);

    // a flood of tokens with made-up key ids does not become a flood of requests
    for i in 0..10 {
        assert!(
            a.authenticate(&headers(&rs(&format!("bogus{i}"), &c)))
                .await
                .is_err()
        );
    }
    assert!(
        idp.jwks_hits.load(Ordering::SeqCst) <= 3,
        "{} fetches",
        idp.jwks_hits.load(Ordering::SeqCst)
    );
}

// ---- opaque tokens

#[derive(Clone)]
struct Introspector {
    hits: Arc<AtomicUsize>,
}

async fn introspect(
    State(s): State<Introspector>,
    headers: HeaderMap,
    body: String,
) -> Json<Value> {
    s.hits.fetch_add(1, Ordering::SeqCst);
    let basic_ok = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("Basic "));
    let token = body
        .split('&')
        .find_map(|p| p.strip_prefix("token="))
        .unwrap_or("");
    Json(match (basic_ok, token) {
        (true, "good-token") => {
            json!({"active": true, "sub": "svc-7", "scope": "agents:bot:run", "client_id": "app", "exp": now() + 3600, "tid": "acme"})
        }
        (true, "short-lived") => json!({"active": true, "sub": "svc-8", "exp": now() + 1}),
        _ => json!({"active": false}),
    })
}

#[tokio::test]
async fn opaque_tokens_are_checked_with_the_provider_and_cached_briefly() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/introspect", listener.local_addr().unwrap());
    let state = Introspector {
        hits: Arc::new(AtomicUsize::new(0)),
    };
    let hits = state.hits.clone();
    tokio::spawn(async move {
        axum::serve(
            listener,
            Router::new()
                .route("/introspect", post(introspect))
                .with_state(state),
        )
        .await
    });
    let a = IntrospectionAuthenticator::new(url, "ruxiq", "client-secret")
        .mapping(ClaimMapping::new().tenant_claim("tid"));
    let p = ok(&a, "good-token").await;
    assert_eq!(
        (p.subject.as_deref(), p.tenant.as_deref()),
        (Some("svc-7"), Some("acme"))
    );
    ok(&a, "good-token").await;
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "the second check came from the cache"
    );
    assert!(
        err(&a, "revoked-token")
            .await
            .message
            .contains("not active")
    );
    // an inactive answer is never cached as good
    assert!(a.authenticate(&headers("revoked-token")).await.is_err());
    assert_eq!(hits.load(Ordering::SeqCst), 3);
    // tokens with odd characters are encoded properly
    assert!(a.authenticate(&headers("a+b/c=d&e")).await.is_err());
    assert!(
        IntrospectionAuthenticator::new("http://127.0.0.1:1/x", "a", "b")
            .authenticate(&headers("t"))
            .await
            .is_err()
    );
}

// ---- combining and serving

#[tokio::test]
async fn services_and_people_can_use_different_credentials() {
    let any = AnyOf::new(vec![
        Arc::new(ApiKeys::new().key("svc-key", Principal::superuser().subject("billing-service"))),
        Arc::new(shared()),
    ]);
    assert_eq!(
        ok(&any, "svc-key").await.subject.as_deref(),
        Some("billing-service")
    );
    assert_eq!(
        ok(&any, &hs(b"s3cret", &claims(json!({}))))
            .await
            .subject
            .as_deref(),
        Some("alice")
    );
    let e = err(&any, "neither").await;
    assert!(
        e.message.contains("unknown API key")
            && e.message.contains("not a valid token")
            && !e.forbidden,
        "{}",
        e.message
    );
    // a recognised caller who is not allowed hears that
    let strict = AnyOf::new(vec![
        Arc::new(
            JwtAuthenticator::hs256(b"s3cret")
                .audience(["ruxiq-api"])
                .mapping(ClaimMapping::new().tenant_claim("tid")),
        ),
        Arc::new(ApiKeys::new()),
    ]);
    let e = err(&strict, &hs(b"s3cret", &claims(json!({"tid": null})))).await;
    assert!(e.forbidden, "{}", e.message);
    assert!(
        AnyOf::new(vec![])
            .authenticate(&HeaderMap::new())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn the_server_enforces_tokens_and_per_agent_permissions() {
    let agent = Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("hello alice")])))
            .build()
            .unwrap(),
    );
    let auth = Arc::new(shared());
    let server = Server::new(auth)
        .agent("bot", agent)
        .require_permission("agents:{agent}:run");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(server.serve(listener));
    let call = |token: Option<String>| {
        let base = base.clone();
        async move {
            let mut r = reqwest::Client::new()
                .post(format!("{base}/v1/agents/bot/run"))
                .json(&json!({"input": "hi"}));
            if let Some(t) = token {
                r = r.bearer_auth(t);
            }
            r.send().await.unwrap()
        }
    };
    assert_eq!(call(None).await.status(), 401);
    assert_eq!(call(Some("garbage".into())).await.status(), 401);
    let allowed = call(Some(hs(b"s3cret", &claims(json!({}))))).await;
    assert_eq!(allowed.status(), 200);
    assert_eq!(
        allowed.json::<Value>().await.unwrap()["output"],
        "hello alice"
    );
    // valid token, wrong scope
    assert_eq!(
        call(Some(hs(b"s3cret", &claims(json!({"scope": "profile"})))))
            .await
            .status(),
        403
    );
    // valid token, no tenant: forbidden
    assert_eq!(
        call(Some(hs(b"s3cret", &claims(json!({"tid": null})))))
            .await
            .status(),
        403
    );
}

#[test]
fn empty_subjects_and_tenants_identify_nobody() {
    let m = ClaimMapping::new().tenant_claim("tid");
    assert!(
        !m.principal(&json!({"sub": "", "tid": "acme"}))
            .unwrap_err()
            .forbidden
    );
    assert!(
        !m.principal(&json!({"sub": "  ", "tid": "acme"}))
            .unwrap_err()
            .forbidden
    );
    let e = m.principal(&json!({"sub": "u", "tid": ""})).unwrap_err();
    assert!(e.forbidden && e.message.contains("no tenant"));
}

#[tokio::test]
async fn an_offline_provider_is_not_asked_on_every_request() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let down = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let hits = Arc::new(AtomicUsize::new(0));
    let (d, h) = (down.clone(), hits.clone());
    let app = Router::new().route(
        "/jwks",
        get(move || {
            let (d, h) = (d.clone(), h.clone());
            async move {
                h.fetch_add(1, Ordering::SeqCst);
                if d.load(Ordering::SeqCst) {
                    return Err(axum::http::StatusCode::SERVICE_UNAVAILABLE);
                }
                Ok(Json(
                    json!({"keys": [{"kty": "RSA", "use": "sig", "alg": "RS256", "kid": "k1", "n": N, "e": "AQAB"}]}),
                ))
            }
        }),
    );
    tokio::spawn(async move { axum::serve(listener, app).await });
    let a = JwtAuthenticator::jwks(format!("{base}/jwks"))
        .key_ttl(std::time::Duration::ZERO)
        .issuer("https://idp.example")
        .audience(["ruxiq-api"]);
    let token = rs("k1", &claims(json!({})));
    ok(&a, &token).await;
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    // the provider goes down: the keys we have keep working, and it is asked once, not per request
    down.store(true, Ordering::SeqCst);
    for _ in 0..20 {
        ok(&a, &token).await;
    }
    assert_eq!(
        hits.load(Ordering::SeqCst),
        2,
        "one failed refresh, then a pause"
    );
}
