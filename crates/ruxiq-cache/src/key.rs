use serde_json::Value;
use sha2::{Digest, Sha256};

/// Who a cached entry may be shared with. Entries under different scopes never mix.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Scope {
    /// Shared only within this tenant, when set.
    pub tenant: Option<String>,
    /// Shared only with this user, when set.
    pub user: Option<String>,
    /// A version label (model version, prompt version, data version). Change it to retire old entries.
    pub version: Option<String>,
}

impl Scope {
    /// Shared with everyone: only for answers that contain nothing private.
    pub fn global() -> Self {
        Self::default()
    }

    /// Limits sharing to the tenant `t`.
    pub fn tenant(mut self, t: impl Into<String>) -> Self {
        self.tenant = Some(t.into());
        self
    }

    /// Limits sharing to the user `u`.
    pub fn user(mut self, u: impl Into<String>) -> Self {
        self.user = Some(u.into());
        self
    }

    /// Sets the version label; entries under other labels are no longer found.
    pub fn version(mut self, v: impl Into<String>) -> Self {
        self.version = Some(v.into());
        self
    }

    /// `tenant/user/version`, with `-` for what is not set. Used as part of every key so entries can be
    /// invalidated by prefix.
    pub fn path(&self) -> String {
        format!(
            "{}/{}/{}",
            seg(&self.tenant),
            seg(&self.user),
            seg(&self.version)
        )
    }
}

fn seg(s: &Option<String>) -> String {
    match s {
        // slashes would let one scope's path look like another's prefix
        Some(v) => v.replace('/', "_"),
        None => "-".into(),
    }
}

/// JSON with object keys sorted, so equal values always produce equal text.
pub fn canonical(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<_> = m.keys().collect();
            keys.sort();
            let items: Vec<String> = keys
                .into_iter()
                .map(|k| format!("{}:{}", Value::String(k.clone()), canonical(&m[k])))
                .collect();
            format!("{{{}}}", items.join(","))
        }
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(canonical).collect::<Vec<_>>().join(",")
        ),
        other => other.to_string(),
    }
}

/// `layer/tenant/user/version/<hash of parts>`.
pub fn key(layer: &str, scope: &Scope, parts: &[&str]) -> String {
    let mut h = Sha256::new();
    for p in parts {
        h.update((p.len() as u64).to_le_bytes()); // length-prefixed: ("ab","c") differs from ("a","bc")
        h.update(p.as_bytes());
    }
    let digest: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    format!("{layer}/{}/{digest}", scope.path())
}
