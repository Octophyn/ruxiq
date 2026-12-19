use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use crate::error::{Result, SessionError};
use crate::session::{SessionKey, USER_PREFIX, now_ms};

/// Longest artifact name, prefix included.
pub const MAX_NAME_LEN: usize = 200;

/// Whose artifacts. A name starting with `user:` belongs to the user (every session of theirs sees it); any other name
/// belongs to the session.
pub type ArtifactScope = SessionKey;

/// The content of one artifact version.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Artifact {
    /// The media type, such as `image/png`.
    pub mime_type: String,
    /// The content.
    pub data: Vec<u8>,
}

impl Artifact {
    /// An artifact of type `mime_type` holding `data`.
    pub fn new(mime_type: impl Into<String>, data: impl Into<Vec<u8>>) -> Self {
        Self {
            mime_type: mime_type.into(),
            data: data.into(),
        }
    }

    /// UTF-8 text as `text/plain`.
    pub fn text(text: impl Into<String>) -> Self {
        Self::new("text/plain", text.into().into_bytes())
    }

    /// The content as text, if it is UTF-8.
    pub fn as_text(&self) -> Option<&str> {
        std::str::from_utf8(&self.data).ok()
    }

    /// Whether the type is one a model can read as text (`text/*`, JSON, XML, YAML, CSV, JavaScript).
    pub fn is_textual(&self) -> bool {
        is_textual(&self.mime_type)
    }
}

pub(crate) fn is_textual(mime: &str) -> bool {
    let m = mime
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    m.starts_with("text/")
        || m.ends_with("+json")
        || m.ends_with("+xml")
        || matches!(
            m.as_str(),
            "application/json"
                | "application/xml"
                | "application/yaml"
                | "application/x-yaml"
                | "application/javascript"
        )
}

/// One stored version.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ArtifactInfo {
    /// The artifact's name.
    pub name: String,
    /// Starts at 1.
    pub version: u64,
    /// The media type.
    pub mime_type: String,
    /// Size in bytes.
    pub size: u64,
    /// When this version was saved, in milliseconds since the Unix epoch.
    pub created_ms: u64,
}

impl ArtifactInfo {
    /// Describes one saved version; for store implementations.
    pub fn new(
        name: impl Into<String>,
        version: u64,
        mime_type: impl Into<String>,
        size: u64,
        created_ms: u64,
    ) -> Self {
        Self {
            name: name.into(),
            version,
            mime_type: mime_type.into(),
            size,
            created_ms,
        }
    }
}

/// Where artifacts live. Every save creates a new version; old versions stay until the name is deleted.
/// `ruxiq_testkit::conformance::artifact_store` checks the behaviour every store must have.
#[async_trait]
pub trait ArtifactStore: Send + Sync {
    /// Stores a new version (1 for a new name) and describes it.
    async fn save(
        &self,
        scope: &ArtifactScope,
        name: &str,
        artifact: &Artifact,
    ) -> Result<ArtifactInfo>;

    /// One version, or the latest for `None`.
    async fn load(
        &self,
        scope: &ArtifactScope,
        name: &str,
        version: Option<u64>,
    ) -> Result<Option<(ArtifactInfo, Artifact)>>;

    /// Every version of a name, oldest first.
    async fn versions(&self, scope: &ArtifactScope, name: &str) -> Result<Vec<ArtifactInfo>>;

    /// Names the session can see: its own and the user's (`user:…`), sorted.
    async fn list(&self, scope: &ArtifactScope) -> Result<Vec<String>>;

    /// Removes every version of a name.
    async fn delete(&self, scope: &ArtifactScope, name: &str) -> Result<bool>;
}

/// Checks an artifact name: up to [`MAX_NAME_LEN`] characters of letters, digits, `.`, `_`, `-` and spaces, not
/// starting with `.` or a space, optionally after `user:`.
pub fn validate_name(name: &str) -> Result<()> {
    let bare = name.strip_prefix(USER_PREFIX).unwrap_or(name);
    let ok = !bare.is_empty()
        && name.len() <= MAX_NAME_LEN
        && !bare.starts_with(['.', ' '])
        && bare
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '.' | '_' | '-' | ' '));
    if ok {
        Ok(())
    } else {
        Err(SessionError::Invalid(format!(
            "artifact name `{name}`: use up to {MAX_NAME_LEN} letters, digits, `.`, `_`, `-` or spaces, optionally after `user:`"
        )))
    }
}

/// Whether a name is user-wide rather than per-session.
pub fn is_user_artifact(name: &str) -> bool {
    name.starts_with(USER_PREFIX)
}

/// Where a name is filed: `(tenant, app, user, session)` with the session `None` for user-wide names.
pub(crate) fn location<'a>(
    scope: &'a ArtifactScope,
    name: &str,
) -> (&'a str, &'a str, &'a str, Option<&'a str>) {
    let session = (!is_user_artifact(name)).then_some(scope.id.as_str());
    (&scope.tenant, &scope.app, &scope.user, session)
}

#[derive(Serialize, Deserialize)]
struct Header {
    mime_type: String,
    created_ms: u64,
}

/// The stored form of one version: a one-line JSON header, then the bytes.
pub(crate) fn pack(artifact: &Artifact, created_ms: u64) -> Result<Vec<u8>> {
    let mut body = serde_json::to_vec(&Header {
        mime_type: artifact.mime_type.clone(),
        created_ms,
    })
    .map_err(crate::error::store)?;
    body.push(b'\n');
    body.extend_from_slice(&artifact.data);
    Ok(body)
}

pub(crate) fn unpack(mut bytes: Vec<u8>) -> Result<(Artifact, u64)> {
    let split = bytes
        .iter()
        .position(|b| *b == b'\n')
        .ok_or_else(|| SessionError::Store("corrupt artifact: no header".into()))?;
    let h: Header = serde_json::from_slice(&bytes[..split])
        .map_err(|e| SessionError::Store(format!("corrupt artifact header: {e}")))?;
    let data = bytes.split_off(split + 1);
    Ok((Artifact::new(h.mime_type, data), h.created_ms))
}

/// A path part: `x` followed by the text with everything but ASCII letters, digits, `-` and `_` written as `!XX`
/// (`!` is safe in file names everywhere and in object keys, and object stores leave it alone).
/// Never empty, never `.` or `..`, never contains a separator.
pub(crate) fn enc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 1);
    out.push('x');
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' {
            out.push(b as char);
        } else {
            out.push_str(&format!("!{b:02X}"));
        }
    }
    out
}

pub(crate) fn dec(s: &str) -> Option<String> {
    let s = s.strip_prefix('x')?;
    let mut bytes = Vec::with_capacity(s.len());
    let mut it = s.bytes();
    while let Some(b) = it.next() {
        if b == b'!' {
            let hex = [it.next()?, it.next()?];
            bytes.push(u8::from_str_radix(std::str::from_utf8(&hex).ok()?, 16).ok()?);
        } else {
            bytes.push(b);
        }
    }
    String::from_utf8(bytes).ok()
}

type Versions = Vec<(ArtifactInfo, Artifact)>;
/// (tenant, app, user, session or "" for user-wide, name)
type ItemKey = (String, String, String, String, String);

/// Artifacts in process memory, for tests and single-process apps.
#[derive(Default)]
pub struct InMemoryArtifacts {
    items: Mutex<BTreeMap<ItemKey, Versions>>,
}

impl InMemoryArtifacts {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }

    fn key(scope: &ArtifactScope, name: &str) -> ItemKey {
        let (t, a, u, s) = location(scope, name);
        (
            t.into(),
            a.into(),
            u.into(),
            s.unwrap_or("").into(),
            name.into(),
        )
    }
}

#[async_trait]
impl ArtifactStore for InMemoryArtifacts {
    async fn save(
        &self,
        scope: &ArtifactScope,
        name: &str,
        artifact: &Artifact,
    ) -> Result<ArtifactInfo> {
        validate_name(name)?;
        scope.validate()?;
        let mut g = self.items.lock().await;
        let versions = g.entry(Self::key(scope, name)).or_default();
        let info = ArtifactInfo::new(
            name,
            versions.last().map_or(1, |(i, _)| i.version + 1),
            &artifact.mime_type,
            artifact.data.len() as u64,
            now_ms(),
        );
        versions.push((info.clone(), artifact.clone()));
        Ok(info)
    }

    async fn load(
        &self,
        scope: &ArtifactScope,
        name: &str,
        version: Option<u64>,
    ) -> Result<Option<(ArtifactInfo, Artifact)>> {
        let g = self.items.lock().await;
        let Some(vs) = g.get(&Self::key(scope, name)) else {
            return Ok(None);
        };
        Ok(match version {
            None => vs.last().cloned(),
            Some(v) => vs.iter().find(|(i, _)| i.version == v).cloned(),
        })
    }

    async fn versions(&self, scope: &ArtifactScope, name: &str) -> Result<Vec<ArtifactInfo>> {
        let g = self.items.lock().await;
        Ok(g.get(&Self::key(scope, name))
            .map(|vs| vs.iter().map(|(i, _)| i.clone()).collect())
            .unwrap_or_default())
    }

    async fn list(&self, scope: &ArtifactScope) -> Result<Vec<String>> {
        let g = self.items.lock().await;
        let mut names: Vec<String> = g
            .keys()
            .filter(|(t, a, u, s, _)| {
                *t == scope.tenant
                    && *a == scope.app
                    && *u == scope.user
                    && (s.is_empty() || *s == scope.id)
            })
            .map(|k| k.4.clone())
            .collect();
        names.sort();
        names.dedup();
        Ok(names)
    }

    async fn delete(&self, scope: &ArtifactScope, name: &str) -> Result<bool> {
        Ok(self
            .items
            .lock()
            .await
            .remove(&Self::key(scope, name))
            .is_some())
    }
}

/// Wraps a store with limits on what may be saved: a size cap (8 MiB by default) and, optionally, allowed types.
pub struct LimitedArtifacts {
    inner: Arc<dyn ArtifactStore>,
    max_bytes: u64,
    allowed: Option<Vec<String>>,
}

impl LimitedArtifacts {
    /// Wraps `inner` with the default 8 MiB cap and no type restriction.
    pub fn new(inner: Arc<dyn ArtifactStore>) -> Self {
        Self {
            inner,
            max_bytes: 8 * 1024 * 1024,
            allowed: None,
        }
    }

    /// Refuses artifacts larger than `n` bytes.
    pub fn max_bytes(mut self, n: u64) -> Self {
        self.max_bytes = n;
        self
    }

    /// Accepts only these types. `image/*` accepts every image type; parameters such as `; charset=utf-8` are ignored.
    pub fn allow<I, S>(mut self, types: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed = Some(
            types
                .into_iter()
                .map(|t| t.into().to_ascii_lowercase())
                .collect(),
        );
        self
    }

    fn check(&self, a: &Artifact) -> Result<()> {
        if a.data.len() as u64 > self.max_bytes {
            return Err(SessionError::Rejected(format!(
                "the artifact is {} bytes; the limit is {}",
                a.data.len(),
                self.max_bytes
            )));
        }
        if let Some(allowed) = &self.allowed {
            let m = a
                .mime_type
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let ok = allowed.iter().any(|p| match p.strip_suffix("/*") {
                Some(top) => m.split('/').next() == Some(top) && m.contains('/'),
                None => *p == m,
            });
            if !ok {
                return Err(SessionError::Rejected(format!(
                    "type `{}` is not allowed",
                    a.mime_type
                )));
            }
        }
        Ok(())
    }
}

#[async_trait]
impl ArtifactStore for LimitedArtifacts {
    async fn save(
        &self,
        scope: &ArtifactScope,
        name: &str,
        artifact: &Artifact,
    ) -> Result<ArtifactInfo> {
        self.check(artifact)?;
        self.inner.save(scope, name, artifact).await
    }

    async fn load(
        &self,
        scope: &ArtifactScope,
        name: &str,
        version: Option<u64>,
    ) -> Result<Option<(ArtifactInfo, Artifact)>> {
        self.inner.load(scope, name, version).await
    }

    async fn versions(&self, scope: &ArtifactScope, name: &str) -> Result<Vec<ArtifactInfo>> {
        self.inner.versions(scope, name).await
    }

    async fn list(&self, scope: &ArtifactScope) -> Result<Vec<String>> {
        self.inner.list(scope).await
    }

    async fn delete(&self, scope: &ArtifactScope, name: &str) -> Result<bool> {
        self.inner.delete(scope, name).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        for ok in [
            "report.pdf",
            "user:avatar.png",
            "Q3 plan-v2_final.md",
            "données.txt",
        ] {
            assert!(validate_name(ok).is_ok(), "{ok}");
        }
        for bad in [
            "",
            "user:",
            "../x",
            "a/b",
            "a\\b",
            ".hidden",
            " x",
            "a\nb",
            "app:x",
            &"x".repeat(201),
        ] {
            assert!(validate_name(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn escaping_round_trips_and_stays_inside() {
        for s in ["", "..", "a/b", "user:x.png", "données", "%41", "!41"] {
            let e = enc(s);
            assert!(e.starts_with('x') && !e.contains(['/', '\\', '.']), "{e}");
            assert_eq!(dec(&e).as_deref(), Some(s));
        }
    }

    #[test]
    fn pack_round_trips() {
        let a = Artifact::new("image/png", vec![0, 10, 255, 10]);
        assert_eq!(unpack(pack(&a, 7).unwrap()).unwrap(), (a, 7));
    }

    #[tokio::test]
    async fn limits() {
        let s = LimitedArtifacts::new(Arc::new(InMemoryArtifacts::new()))
            .max_bytes(4)
            .allow(["text/*", "application/json"]);
        let k = SessionKey::new("app", "u", "s");
        assert!(s.save(&k, "a", &Artifact::text("1234")).await.is_ok());
        assert!(matches!(
            s.save(&k, "a", &Artifact::text("12345")).await,
            Err(SessionError::Rejected(_))
        ));
        assert!(
            s.save(
                &k,
                "a",
                &Artifact::new("application/json; charset=utf-8", "{}")
            )
            .await
            .is_ok()
        );
        assert!(matches!(
            s.save(&k, "a", &Artifact::new("image/png", "x")).await,
            Err(SessionError::Rejected(_))
        ));
    }
}
