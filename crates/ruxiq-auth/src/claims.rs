use std::collections::{BTreeMap, BTreeSet};

use ruxiq_serve::AuthError;
use ruxiq_tools::Principal;
use serde_json::Value;

/// Finds a claim by exact name, or by a `.`-separated path into nested objects (`realm_access.roles`).
pub fn claim<'a>(claims: &'a Value, name: &str) -> Option<&'a Value> {
    if let Some(v) = claims.get(name) {
        return Some(v);
    }
    let mut cur = claims;
    for part in name.split('.') {
        cur = cur.get(part)?;
    }
    Some(cur)
}

/// A claim as a list of strings: a JSON array, or a space/comma-separated string (the `scope` convention).
pub fn claim_list(claims: &Value, name: &str) -> Vec<String> {
    match claim(claims, name) {
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect(),
        Some(Value::String(s)) => s
            .split([' ', ','])
            .filter(|p| !p.is_empty())
            .map(String::from)
            .collect(),
        _ => vec![],
    }
}

/// Attribute-based access: when a claim has a value, grant permissions.
#[derive(Debug, Clone)]
pub struct AttributeRule {
    /// The claim to look at (a dotted path reaches into nested objects).
    pub claim: String,
    /// Matches if the claim equals this value, or (for a list claim) contains it.
    pub equals: Value,
    /// Permissions granted when the rule matches.
    pub grant: Vec<String>,
}

/// How a verified token's claims become a [`Principal`]: who they are, which tenant, and what they may do.
///
/// Permissions come from three places, all added together:
/// * scopes (`scope`, `scp` by default), used as permissions as they are (`agents:bot:run`), unless disabled;
/// * roles (`roles`, `groups`), expanded through `role_permissions` (RBAC);
/// * attribute rules on any claim (ABAC), for example "department = finance grants `reports:read`".
#[derive(Debug, Clone)]
pub struct ClaimMapping {
    /// The claim that names the caller (default `sub`).
    pub subject: String,
    /// The claim that names the tenant; none by default.
    pub tenant: Option<String>,
    /// Claims holding scopes, space-separated or as a list (default `scope`, `scp`).
    pub scopes: Vec<String>,
    /// Claims holding roles or groups (default `roles`, `groups`).
    pub roles: Vec<String>,
    /// Whether scopes count as permissions (default true).
    pub scopes_are_permissions: bool,
    /// Permissions each role grants.
    pub role_permissions: BTreeMap<String, Vec<String>>,
    /// Permissions granted by claim values.
    pub attribute_rules: Vec<AttributeRule>,
    /// Refuse tokens that carry no tenant (when a tenant claim is configured).
    pub require_tenant: bool,
}

impl Default for ClaimMapping {
    fn default() -> Self {
        Self {
            subject: "sub".into(),
            tenant: None,
            scopes: vec!["scope".into(), "scp".into()],
            roles: vec!["roles".into(), "groups".into()],
            scopes_are_permissions: true,
            role_permissions: BTreeMap::new(),
            attribute_rules: vec![],
            require_tenant: true,
        }
    }
}

impl ClaimMapping {
    /// The default mapping: subject from `sub`, scopes as permissions, roles from `roles` and `groups`.
    pub fn new() -> Self {
        Self::default()
    }

    /// The claim that names the tenant (for example `tid` for Entra ID or a namespaced custom claim).
    pub fn tenant_claim(mut self, name: impl Into<String>) -> Self {
        self.tenant = Some(name.into());
        self
    }

    /// The claim that names the caller.
    pub fn subject_claim(mut self, name: impl Into<String>) -> Self {
        self.subject = name.into();
        self
    }

    /// The claims that hold scopes.
    pub fn scope_claims(mut self, names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.scopes = names.into_iter().map(Into::into).collect();
        self
    }

    /// The claims that hold roles or groups.
    pub fn role_claims(mut self, names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.roles = names.into_iter().map(Into::into).collect();
        self
    }

    /// Scopes only identify what the token was issued for; they do not grant permissions themselves.
    pub fn scopes_are_not_permissions(mut self) -> Self {
        self.scopes_are_permissions = false;
        self
    }

    /// What a role allows. A role may appear several times; permissions add up.
    pub fn role(
        mut self,
        role: impl Into<String>,
        permissions: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.role_permissions
            .entry(role.into())
            .or_default()
            .extend(permissions.into_iter().map(Into::into));
        self
    }

    /// Grants `grant` when the claim `claim` equals `equals` (or, for a list claim, contains it).
    pub fn when(
        mut self,
        claim: impl Into<String>,
        equals: impl Into<Value>,
        grant: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.attribute_rules.push(AttributeRule {
            claim: claim.into(),
            equals: equals.into(),
            grant: grant.into_iter().map(Into::into).collect(),
        });
        self
    }

    /// Accepts tokens without a tenant claim (their principal has no tenant).
    pub fn tenant_optional(mut self) -> Self {
        self.require_tenant = false;
        self
    }

    /// The principal for a verified token's claims, or why the token is refused.
    pub fn principal(&self, claims: &Value) -> Result<Principal, AuthError> {
        // an empty subject identifies nobody: refused like a missing one
        let subject = claim(claims, &self.subject)
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                AuthError::unauthorized(format!("the token has no `{}` claim", self.subject))
            })?;
        let mut p = Principal::anonymous().subject(subject);
        if let Some(t) = &self.tenant {
            match claim(claims, t)
                .and_then(Value::as_str)
                .filter(|v| !v.trim().is_empty())
            {
                Some(v) => p = p.tenant(v),
                None if self.require_tenant => {
                    return Err(AuthError::forbidden(format!(
                        "the token has no `{t}` claim, so no tenant"
                    )));
                }
                None => {}
            }
        }
        let mut perms: BTreeSet<String> = BTreeSet::new();
        if self.scopes_are_permissions {
            for c in &self.scopes {
                perms.extend(claim_list(claims, c));
            }
        }
        for c in &self.roles {
            for r in claim_list(claims, c) {
                if let Some(ps) = self.role_permissions.get(&r) {
                    perms.extend(ps.iter().cloned());
                }
            }
        }
        for rule in &self.attribute_rules {
            let hit = match claim(claims, &rule.claim) {
                Some(Value::Array(a)) => a.contains(&rule.equals),
                Some(v) => *v == rule.equals,
                None => false,
            };
            if hit {
                perms.extend(rule.grant.iter().cloned());
            }
        }
        for perm in perms {
            p = p.grant(perm);
        }
        Ok(p)
    }
}
