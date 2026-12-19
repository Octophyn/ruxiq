# `ruxiq-auth` — OAuth 2.0 / OpenID Connect identity

Plugs real identity providers (Keycloak, Auth0, Entra ID, Okta, Google, …) into the Ruxiq HTTP, gRPC and A2A servers. A verified token becomes a
`Principal` — **who** the caller is, **which tenant** they belong to, and **what they may do** — and that principal flows into every tool call, memory
lookup, cache scope and audit record.

- Crate: `ruxiq-auth` · umbrella feature: `auth`
- Depends on: `ruxiq-serve` (the `Authenticator` trait), `ruxiq-tools` (`Principal`)

## Contents

1. [Pieces](#pieces)
2. [JWT access tokens](#jwt-access-tokens)
3. [Mapping claims to a `Principal`](#mapping-claims-to-a-principal)
4. [Opaque tokens: introspection](#opaque-tokens-introspection)
5. [Combining mechanisms](#combining-mechanisms)
6. [Wiring into servers](#wiring-into-servers)
7. [Security properties](#security-properties)
8. [Production notes](#production-notes)

## Pieces

| Type | Role |
|---|---|
| `JwtAuthenticator` | Verifies signed JWTs: signature, expiry, not-before, issuer, **audience (mandatory)**. Keys from an OIDC discovery document, a JWKS URL, an RSA public key, or a shared secret. |
| `IntrospectionAuthenticator` | Asks the provider whether an opaque token is active (RFC 7662). For non-JWT tokens or instant revocation. |
| `ClaimMapping` | Claims → `Principal` (subject, tenant, scopes, roles → permissions, attribute rules). |
| `AnyOf` | Accept the first of several authenticators that recognises the caller. |

All of them implement `ruxiq_serve::Authenticator`.

## JWT access tokens

```rust
use std::time::Duration;
use ruxiq_auth::{ClaimMapping, JwtAuthenticator};

// Discover keys and issuer from {issuer}/.well-known/openid-configuration.
let jwt = JwtAuthenticator::oidc("https://idp.example.com/realms/acme")
    .await?
    .audience(["ruxiq-api"])                 // REQUIRED: the audience your tokens are issued for
    .leeway(30)                              // seconds of clock skew tolerated on exp / nbf (default 30)
    .key_ttl(Duration::from_secs(600))       // how often keys are re-read when nothing is wrong (default 10 min)
    .mapping(
        ClaimMapping::new()
            .tenant_claim("org_id")
            .role("support_agent", ["agents:support:run"])
            .role("admin", ["agents:*:run", "agents:*:approve"]),
    );
```

Key sources:

| Constructor | For |
|---|---|
| `JwtAuthenticator::oidc(issuer).await?` | OpenID Connect providers: discovers the JWKS URL and the issuer. Preferred. |
| `JwtAuthenticator::jwks(url)` | Keys published at a JWKS URL (refreshed every ten minutes and whenever an unknown key id appears). If the provider is unreachable the keys already fetched keep working and it is asked again at most every 30 s, so an outage does not queue requests behind its timeouts. Add `.issuer(..)`. |
| `JwtAuthenticator::rsa_pem(pem)?` | A fixed RSA public key (RS256). |
| `JwtAuthenticator::hs256(secret)` | A shared secret between services **you control**. Both sides can mint tokens — never use it with third parties. |

What is checked on every request: the `Authorization: Bearer` header is present; the token's algorithm is on an explicit allow-list for the key type (never `none`; never a shared-secret
algorithm for provider-published keys — this blocks the classic algorithm-confusion attack); the signature verifies against the key with the token's `kid`; `exp` and `nbf` (with leeway); the issuer if configured; and the **audience**.

**Audience is mandatory and fails closed.** Until you call `.audience([...])` (or explicitly opt out with `.any_audience()`), every token is refused with an error saying the server is not fully configured. This avoids the common mistake of accepting any token the same identity provider
ever issued for another application. `any_audience()` is almost never right for a provider shared with other applications.

`jwt.verify(token).await` returns the raw claims (for tests or custom flows).

## Mapping claims to a `Principal`

`ClaimMapping` decides how verified claims become the `Principal` that tools and the server act on. Permissions are the union of three sources:

1. **Scopes** (claims `scope`, `scp` by default; space/comma separated or arrays) used **as permissions** as they are (`agents:support:run`), unless you call `.scopes_are_not_permissions()`.
2. **Roles** (claims `roles`, `groups` by default) expanded through `.role(name, [permissions])` — RBAC. Unlisted roles grant nothing.
3. **Attribute rules** — ABAC: `.when("department", "finance", ["reports:read"])` grants when the claim equals the value or (for list claims) contains it.

| Method | Meaning |
|---|---|
| `.subject_claim(name)` | Default `sub`. A missing or empty subject is refused (401); a required tenant claim that is missing or empty is refused (403). |
| `.tenant_claim(name)` | Claim naming the tenant (`tid` for Entra ID, a namespaced custom claim for Auth0, `org_id`…). Nested paths work (`realm_access.org`). |
| `.tenant_optional()` | Allow tokens without a tenant. **By default a token without the tenant claim is refused** when a tenant claim is configured — fail closed for multi-tenant systems. |
| `.scope_claims([..])`, `.role_claims([..])` | Which claims carry scopes and roles (Keycloak: `realm_access.roles`). |
| `.scopes_are_not_permissions()` | Scopes identify what the token was issued for but grant nothing. |
| `.role(role, perms)`, `.when(claim, equals, perms)` | RBAC and ABAC grants (repeatable; permissions add up). |

```rust
use ruxiq_auth::ClaimMapping;
use serde_json::json;

let mapping = ClaimMapping::new()
    .tenant_claim("tid")
    .role_claims(["realm_access.roles"])
    .role("agent-user", ["agents:support:run"])
    .when("department", "finance", ["agents:billing:run"]);

let principal = mapping.principal(&json!({
    "sub": "alice",
    "tid": "acme",
    "scope": "openid profile",
    "realm_access": { "roles": ["agent-user"] },
    "department": "finance"
}))?;
assert_eq!(principal.subject.as_deref(), Some("alice"));
assert_eq!(principal.tenant.as_deref(), Some("acme"));
assert!(principal.missing(&["agents:support:run".to_string()]).is_none());
assert!(principal.missing(&["agents:billing:run".to_string()]).is_none());
```

Permission matching: a granted `*` segment is a wildcard — `agents:*:run` covers `agents:support:run` (a middle `*` is exactly one segment), a trailing `*` covers the rest (`refunds:*` covers `refunds:write` and `refunds:admin:read`), and the lone `*` covers everything. Required permissions are always literal, and `*` inside a segment (`agent*`) is not a pattern. `ruxiq_tools::permission_matches(granted, required)` is the function the registry and servers use.

With the default mapping, permissions in scopes pass straight through, so register scopes at your identity provider using the same names Ruxiq checks (`agents:{agent}:run`).

## Opaque tokens: introspection

For providers that don't issue JWTs, or when you must be able to revoke a token immediately:

```rust
use std::time::Duration;
use ruxiq_auth::{ClaimMapping, IntrospectionAuthenticator};

let introspection = IntrospectionAuthenticator::new(
    "https://idp.example.com/oauth2/introspect",
    "ruxiq-resource-server",
    std::env::var("INTROSPECTION_SECRET")?,
)
.mapping(ClaimMapping::new().tenant_claim("tenant"))
.cache_ttl(Duration::from_secs(30));            // positive answers are reused this long (default 60 s)
```

The provider is called with the token and the resource server's client credentials; only `active: true` answers are accepted and the returned claims go through the same `ClaimMapping`. **A revoked token remains usable for up to `cache_ttl`** — shorten it if revocation latency matters, at the price of one provider call per token per interval.

## Combining mechanisms

`AnyOf::new(vec![…])` tries each authenticator in order and accepts the first that recognises the caller; if none do, the error lists why. A typical split: API keys for services, OIDC tokens for people.

```rust
use std::sync::Arc;
use ruxiq_auth::{AnyOf, JwtAuthenticator};
use ruxiq_serve::{ApiKeys, Authenticator};
use ruxiq_tools::Principal;

let services = ApiKeys::new().key("svc-key-from-secret-store", Principal::anonymous().subject("billing-service").tenant("acme").grant("agents:support:run"));
let people = JwtAuthenticator::hs256(b"dev-only-secret-of-32-bytes-or-more!").audience(["ruxiq-api"]);
let auth: Arc<dyn Authenticator> = Arc::new(AnyOf::new(vec![Arc::new(services), Arc::new(people)]));
```

## Wiring into servers

The same authenticator works for every front door:

```rust
use std::sync::Arc;
use ruxiq_auth::JwtAuthenticator;
use ruxiq_serve::{Authenticator, Server};

let auth: Arc<dyn Authenticator> = Arc::new(JwtAuthenticator::hs256(b"dev-only-secret-of-32-bytes-or-more!").audience(["ruxiq-api"]));

let http = Server::new(auth.clone()).require_permission("agents:{agent}:run");       // 401 bad/missing token, 403 missing permission
let grpc = ruxiq_grpc::GrpcServer::new(auth.clone()).require_permission("agents:{agent}:run");
// A2A servers take the same authenticator: ruxiq_a2a::A2aServer::new(auth)…
let _ = (http, grpc);
```

From the CLI: `ruxiq serve --oidc-issuer https://idp.example.com/realms/acme --audience ruxiq-api --tenant-claim org_id --require-permission 'agents:{agent}:run'`.

## Security properties

- **Algorithm allow-list**, `none` rejected, no HS/RS confusion for provider keys.
- **Audience mandatory**, fail closed; **issuer** checked when configured; expiry with bounded leeway.
- **Key rotation**: unknown `kid` triggers a bounded re-fetch of the JWKS (rate-limited, so an attacker spraying random `kid`s cannot make you hammer the provider).
- **Constant-time** API key comparison (in `ruxiq-serve`).
- **Tenant required** by default; permissions never inferred from unknown roles.
- **No token logging.** Tokens never appear in errors or logs; failures say *why* (expired, wrong audience, unknown key) without echoing the credential.

## Production notes

- **Use short-lived tokens** (minutes) so JWT revocation latency is bounded by expiry; use introspection where you need immediate revocation.
- **Give each API its own audience** and register it at the provider; do not reuse a client id shared with a front-end.
- **Model permissions at the provider** (scopes/roles) with the names Ruxiq checks, then keep `ClaimMapping` small. Avoid encoding business rules in ABAC rules that nobody reviews.
- **Tenant from the token, never from the request.** The tenant claim is what isolates memory, cache and RAG access; do not accept a tenant id from a header or body.
- **Pin issuer + audience in config** and test with expired, wrong-audience, wrong-issuer and unsigned tokens (the crate's tests do; add your provider's quirks).
- **Time sync**: servers need accurate clocks (NTP) or `exp`/`nbf` checks will misfire beyond the leeway.
- **Browsers**: use the authorization-code flow with PKCE at your front end and send the access token to the API; do not embed client secrets in the browser.
