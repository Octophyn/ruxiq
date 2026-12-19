use std::sync::Arc;

use async_trait::async_trait;
use futures_util::TryStreamExt;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutPayload};

use crate::artifact::{
    Artifact, ArtifactInfo, ArtifactScope, ArtifactStore, dec, enc, location, pack, unpack,
    validate_name,
};
use crate::error::{Result, store};
use crate::session::now_ms;

/// Artifacts in any [`object_store`](crate::object_store) backend: Amazon S3 and compatible services, Google Cloud
/// Storage, Azure Blob Storage, or memory for tests. The layout matches [`FsArtifacts`](crate::FsArtifacts):
/// `<prefix>/<tenant>/<app>/<user>/<session or "user">/<name>/<version>`, every part escaped.
///
/// Versions are claimed with a conditional create, so concurrent savers never overwrite each other. The backend must
/// support conditional puts (S3, GCS, Azure, MinIO and Cloudflare R2 all do).
pub struct ObjectStoreArtifacts {
    store: Arc<dyn ObjectStore>,
    prefix: String,
}

impl ObjectStoreArtifacts {
    /// Uses `store`, keeping every object under `prefix` (may be empty).
    pub fn new(store: Arc<dyn ObjectStore>, prefix: impl Into<String>) -> Self {
        Self {
            store,
            prefix: prefix.into().trim_matches('/').to_string(),
        }
    }

    /// An Amazon S3 (or S3-compatible) bucket; see [`S3Artifacts`].
    #[cfg(feature = "s3")]
    pub fn s3(bucket: impl Into<String>) -> S3Artifacts {
        S3Artifacts::new(bucket)
    }

    fn owner_path(&self, scope: &ArtifactScope, session: Option<&str>) -> Path {
        let mut parts: Vec<String> = self
            .prefix
            .split('/')
            .filter(|p| !p.is_empty())
            .map(String::from)
            .collect();
        parts.extend([enc(&scope.tenant), enc(&scope.app), enc(&scope.user)]);
        parts.push(match session {
            Some(s) => format!("s{}", enc(s)),
            None => "user".into(),
        });
        Path::from_iter(parts)
    }

    fn name_path(&self, scope: &ArtifactScope, name: &str) -> Path {
        let (_, _, _, session) = location(scope, name);
        self.owner_path(scope, session).join(enc(name))
    }

    async fn version_numbers(&self, dir: &Path) -> Result<Vec<u64>> {
        let listing = self
            .store
            .list_with_delimiter(Some(dir))
            .await
            .map_err(store)?;
        let mut out: Vec<u64> = listing
            .objects
            .iter()
            .filter_map(|o| o.location.filename()?.parse().ok())
            .collect();
        out.sort_unstable();
        Ok(out)
    }

    async fn read(
        &self,
        dir: &Path,
        name: &str,
        version: u64,
    ) -> Result<Option<(ArtifactInfo, Artifact)>> {
        let got = match self
            .store
            .get(&dir.clone().join(format!("{version:020}")))
            .await
        {
            Ok(g) => g,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(e) => return Err(store(e)),
        };
        let bytes = got.bytes().await.map_err(store)?;
        let (artifact, created_ms) = unpack(bytes.to_vec())?;
        let info = ArtifactInfo::new(
            name,
            version,
            &artifact.mime_type,
            artifact.data.len() as u64,
            created_ms,
        );
        Ok(Some((info, artifact)))
    }

    async fn names_in(&self, dir: &Path, out: &mut Vec<String>) -> Result<()> {
        let listing = self
            .store
            .list_with_delimiter(Some(dir))
            .await
            .map_err(store)?;
        out.extend(
            listing
                .common_prefixes
                .iter()
                .filter_map(|p| dec(p.filename()?)),
        );
        Ok(())
    }
}

#[async_trait]
impl ArtifactStore for ObjectStoreArtifacts {
    async fn save(
        &self,
        scope: &ArtifactScope,
        name: &str,
        artifact: &Artifact,
    ) -> Result<ArtifactInfo> {
        validate_name(name)?;
        scope.validate()?;
        let dir = self.name_path(scope, name);
        let created_ms = now_ms();
        let payload = PutPayload::from(pack(artifact, created_ms)?);
        let mut version = self
            .version_numbers(&dir)
            .await?
            .last()
            .copied()
            .unwrap_or(0)
            + 1;
        loop {
            let opts = PutOptions {
                mode: PutMode::Create,
                ..Default::default()
            };
            match self
                .store
                .put_opts(
                    &dir.clone().join(format!("{version:020}")),
                    payload.clone(),
                    opts,
                )
                .await
            {
                Ok(_) => break,
                Err(
                    object_store::Error::AlreadyExists { .. }
                    | object_store::Error::Precondition { .. },
                ) => version += 1,
                Err(e) => return Err(store(e)),
            }
        }
        Ok(ArtifactInfo::new(
            name,
            version,
            &artifact.mime_type,
            artifact.data.len() as u64,
            created_ms,
        ))
    }

    async fn load(
        &self,
        scope: &ArtifactScope,
        name: &str,
        version: Option<u64>,
    ) -> Result<Option<(ArtifactInfo, Artifact)>> {
        if validate_name(name).is_err() {
            return Ok(None);
        }
        let dir = self.name_path(scope, name);
        let version = match version {
            Some(v) => v,
            None => match self.version_numbers(&dir).await?.last() {
                Some(v) => *v,
                None => return Ok(None),
            },
        };
        self.read(&dir, name, version).await
    }

    async fn versions(&self, scope: &ArtifactScope, name: &str) -> Result<Vec<ArtifactInfo>> {
        if validate_name(name).is_err() {
            return Ok(vec![]);
        }
        let dir = self.name_path(scope, name);
        let mut out = vec![];
        for v in self.version_numbers(&dir).await? {
            if let Some((info, _)) = self.read(&dir, name, v).await? {
                out.push(info);
            }
        }
        Ok(out)
    }

    async fn list(&self, scope: &ArtifactScope) -> Result<Vec<String>> {
        let mut out = vec![];
        self.names_in(&self.owner_path(scope, Some(&scope.id)), &mut out)
            .await?;
        self.names_in(&self.owner_path(scope, None), &mut out)
            .await?;
        out.sort();
        out.dedup();
        Ok(out)
    }

    async fn delete(&self, scope: &ArtifactScope, name: &str) -> Result<bool> {
        if validate_name(name).is_err() {
            return Ok(false);
        }
        let dir = self.name_path(scope, name);
        let objects: Vec<_> = self
            .store
            .list(Some(&dir))
            .try_collect()
            .await
            .map_err(store)?;
        for o in &objects {
            match self.store.delete(&o.location).await {
                Ok(()) | Err(object_store::Error::NotFound { .. }) => {}
                Err(e) => return Err(store(e)),
            }
        }
        Ok(!objects.is_empty())
    }
}

/// Settings for artifacts in Amazon S3 or an S3-compatible service.
///
/// * Credentials come from the standard AWS sources: `AWS_ACCESS_KEY_ID` and friends, web identity (EKS), the ECS
///   container endpoint or the EC2 instance profile. Region and other `AWS_*` settings are read from the environment
///   too.
/// * Objects are always encrypted at rest: SSE-S3 by default, SSE-KMS with [`kms_key`](Self::kms_key).
/// * Plain `http://` endpoints are refused unless the host is loopback (a local MinIO for tests).
#[cfg(feature = "s3")]
#[must_use]
pub struct S3Artifacts {
    bucket: String,
    region: Option<String>,
    endpoint: Option<String>,
    kms_key: Option<String>,
    prefix: String,
}

#[cfg(feature = "s3")]
impl S3Artifacts {
    /// Artifacts in `bucket`; credentials and region come from the standard AWS environment variables.
    pub fn new(bucket: impl Into<String>) -> Self {
        Self {
            bucket: bucket.into(),
            region: None,
            endpoint: None,
            kms_key: None,
            prefix: String::new(),
        }
    }

    /// The bucket's region.
    pub fn region(mut self, region: impl Into<String>) -> Self {
        self.region = Some(region.into());
        self
    }

    /// A custom endpoint for S3-compatible services (MinIO, R2, …). Must be `https://` unless the host is loopback.
    pub fn endpoint(mut self, url: impl Into<String>) -> Self {
        self.endpoint = Some(url.into());
        self
    }

    /// Encrypt with this KMS key (SSE-KMS) instead of S3-managed keys.
    pub fn kms_key(mut self, key_id: impl Into<String>) -> Self {
        self.kms_key = Some(key_id.into());
        self
    }

    /// Keep everything under this key prefix.
    pub fn prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Builds the store; fails on a plain-`http` endpoint that is not loopback or on bad settings.
    pub fn build(self) -> Result<ObjectStoreArtifacts> {
        use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey};

        use crate::error::SessionError;

        let mut b = AmazonS3Builder::from_env().with_bucket_name(&self.bucket);
        if let Some(r) = &self.region {
            b = b.with_region(r);
        }
        if let Some(e) = &self.endpoint {
            let lower = e.to_ascii_lowercase();
            if lower.starts_with("http://") {
                if !is_loopback_url(&lower) {
                    return Err(SessionError::Invalid(format!(
                        "S3 endpoint `{e}` is plain HTTP; use https:// (plain HTTP is allowed only for loopback hosts)"
                    )));
                }
                b = b.with_allow_http(true);
            } else if !lower.starts_with("https://") {
                return Err(SessionError::Invalid(format!(
                    "S3 endpoint `{e}` must be an https:// URL"
                )));
            }
            b = b.with_endpoint(e);
        }
        b = match &self.kms_key {
            Some(k) => b.with_sse_kms_encryption(k),
            None => {
                let key: AmazonS3ConfigKey = "aws_server_side_encryption"
                    .parse()
                    .map_err(|e| SessionError::Invalid(format!("S3 settings: {e}")))?;
                b.with_config(key, "AES256")
            }
        };
        let s3 = b
            .build()
            .map_err(|e| SessionError::Invalid(format!("S3 settings: {e}")))?;
        Ok(ObjectStoreArtifacts::new(Arc::new(s3), self.prefix))
    }
}

#[cfg(feature = "s3")]
fn is_loopback_url(url: &str) -> bool {
    let rest = url.trim_start_matches("http://");
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let host = if let Some(v6) = host.strip_prefix('[') {
        v6.split(']').next().unwrap_or("")
    } else {
        host.split(':').next().unwrap_or("")
    };
    host == "localhost"
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "s3")]
    #[test]
    fn only_loopback_may_use_plain_http() {
        for ok in [
            "http://localhost:9000",
            "http://127.0.0.1:9000/x",
            "http://[::1]:9000",
        ] {
            assert!(is_loopback_url(ok), "{ok}");
        }
        for bad in [
            "http://minio:9000",
            "http://127.0.0.1.evil.com",
            "http://localhost@evil.com",
            "http://10.0.0.1",
        ] {
            assert!(!is_loopback_url(bad), "{bad}");
        }
        assert!(
            S3Artifacts::new("b")
                .region("us-east-1")
                .endpoint("http://minio:9000")
                .build()
                .is_err()
        );
        assert!(
            S3Artifacts::new("b")
                .region("us-east-1")
                .endpoint("ftp://x")
                .build()
                .is_err()
        );
        assert!(
            S3Artifacts::new("b")
                .region("us-east-1")
                .endpoint("http://127.0.0.1:9000")
                .build()
                .is_ok()
        );
    }

    #[tokio::test]
    async fn prefix_keeps_objects_apart() {
        let mem: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let a = ObjectStoreArtifacts::new(mem.clone(), "/one/");
        let b = ObjectStoreArtifacts::new(mem.clone(), "two");
        let k = ArtifactScope::new("app", "u", "s");
        a.save(&k, "x", &Artifact::text("a")).await.unwrap();
        assert!(b.load(&k, "x", None).await.unwrap().is_none());
        let all: Vec<_> = mem.list(None).try_collect().await.unwrap();
        assert!(
            all[0].location.as_ref().starts_with("one/"),
            "{}",
            all[0].location
        );
    }
}
