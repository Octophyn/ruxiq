use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use async_trait::async_trait;

use crate::artifact::{
    Artifact, ArtifactInfo, ArtifactScope, ArtifactStore, dec, enc, location, pack, unpack,
    validate_name,
};
use crate::error::{Result, store};
use crate::session::{new_id, now_ms};

/// Artifacts as files under a directory, one file per version:
/// `<root>/<tenant>/<app>/<user>/<session or "user">/<name>/<version>.artifact`.
///
/// Every path part is escaped, so names and ids can never step outside `root`. Versions are claimed atomically (written
/// aside, then linked into place), so concurrent savers never overwrite each other and readers never see half a file.
pub struct FsArtifacts {
    root: PathBuf,
}

const EXT: &str = "artifact";

impl FsArtifacts {
    /// Uses (and creates when first saving) `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    fn owner_dir(&self, scope: &ArtifactScope, session: Option<&str>) -> PathBuf {
        let mut p = self
            .root
            .join(enc(&scope.tenant))
            .join(enc(&scope.app))
            .join(enc(&scope.user));
        match session {
            Some(s) => p.push(format!("s{}", enc(s))),
            None => p.push("user"),
        }
        p
    }

    fn name_dir(&self, scope: &ArtifactScope, name: &str) -> PathBuf {
        let (_, _, _, session) = location(scope, name);
        self.owner_dir(scope, session).join(enc(name))
    }

    async fn version_numbers(dir: &Path) -> Result<Vec<u64>> {
        let mut out = vec![];
        let mut rd = match tokio::fs::read_dir(dir).await {
            Ok(rd) => rd,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(out),
            Err(e) => return Err(store(e)),
        };
        while let Some(entry) = rd.next_entry().await.map_err(store)? {
            let file = entry.file_name();
            let Some(n) = file
                .to_str()
                .and_then(|f| f.strip_suffix(&format!(".{EXT}")))
                .and_then(|v| v.parse::<u64>().ok())
            else {
                continue;
            };
            out.push(n);
        }
        out.sort_unstable();
        Ok(out)
    }

    async fn read_version(
        dir: &Path,
        name: &str,
        version: u64,
    ) -> Result<Option<(ArtifactInfo, Artifact)>> {
        let bytes = match tokio::fs::read(dir.join(format!("{version:020}.{EXT}"))).await {
            Ok(b) => b,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(store(e)),
        };
        let (artifact, created_ms) = unpack(bytes)?;
        let info = ArtifactInfo::new(
            name,
            version,
            &artifact.mime_type,
            artifact.data.len() as u64,
            created_ms,
        );
        Ok(Some((info, artifact)))
    }

    async fn names_in(dir: &Path, out: &mut Vec<String>) -> Result<()> {
        let mut rd = match tokio::fs::read_dir(dir).await {
            Ok(rd) => rd,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(store(e)),
        };
        while let Some(entry) = rd.next_entry().await.map_err(store)? {
            if let Some(name) = entry.file_name().to_str().and_then(dec)
                && !Self::version_numbers(&entry.path()).await?.is_empty()
            {
                out.push(name);
            }
        }
        Ok(())
    }
}

#[async_trait]
impl ArtifactStore for FsArtifacts {
    async fn save(
        &self,
        scope: &ArtifactScope,
        name: &str,
        artifact: &Artifact,
    ) -> Result<ArtifactInfo> {
        validate_name(name)?;
        scope.validate()?;
        let dir = self.name_dir(scope, name);
        tokio::fs::create_dir_all(&dir).await.map_err(store)?;
        let created_ms = now_ms();
        let body = pack(artifact, created_ms)?;
        let tmp = dir.join(format!(".{}.tmp", new_id("w")));
        tokio::fs::write(&tmp, &body).await.map_err(store)?;
        let mut version = Self::version_numbers(&dir)
            .await?
            .last()
            .copied()
            .unwrap_or(0)
            + 1;
        let result = loop {
            match tokio::fs::hard_link(&tmp, dir.join(format!("{version:020}.{EXT}"))).await {
                Ok(()) => break Ok(version),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => version += 1,
                Err(e) => break Err(store(e)),
            }
        };
        let _ = tokio::fs::remove_file(&tmp).await;
        let version = result?;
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
        let dir = self.name_dir(scope, name);
        let version = match version {
            Some(v) => v,
            None => match Self::version_numbers(&dir).await?.last() {
                Some(v) => *v,
                None => return Ok(None),
            },
        };
        Self::read_version(&dir, name, version).await
    }

    async fn versions(&self, scope: &ArtifactScope, name: &str) -> Result<Vec<ArtifactInfo>> {
        if validate_name(name).is_err() {
            return Ok(vec![]);
        }
        let dir = self.name_dir(scope, name);
        let mut out = vec![];
        for v in Self::version_numbers(&dir).await? {
            if let Some((info, _)) = Self::read_version(&dir, name, v).await? {
                out.push(info);
            }
        }
        Ok(out)
    }

    async fn list(&self, scope: &ArtifactScope) -> Result<Vec<String>> {
        let mut out = vec![];
        Self::names_in(&self.owner_dir(scope, Some(&scope.id)), &mut out).await?;
        Self::names_in(&self.owner_dir(scope, None), &mut out).await?;
        out.sort();
        out.dedup();
        Ok(out)
    }

    async fn delete(&self, scope: &ArtifactScope, name: &str) -> Result<bool> {
        if validate_name(name).is_err() {
            return Ok(false);
        }
        match tokio::fs::remove_dir_all(self.name_dir(scope, name)).await {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
            Err(e) => Err(store(e)),
        }
    }
}
