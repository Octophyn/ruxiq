use std::sync::Arc;

use async_stream::stream;
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use object_store::path::Path;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt};
use serde_json::json;

use super::fs::TEXT_EXTENSIONS;
use super::{Loader, SourceScope};
use crate::error::{RagError, Result};
use crate::model::{Document, Source, SourceKind};
use crate::parse::{ParserRegistry, TextParser, parse_blocking};

/// Loads documents from object storage: any [`object_store`] backend (S3 and S3-compatible services with
/// [`S3Loader`], GCS, Azure, a local directory, memory).
///
/// Every object under the prefix whose extension has a parser (markdown, CSV, JSON and, per feature, HTML, PDF,
/// DOCX) or is a plain-text format is loaded; others are skipped. Objects over the size limit (20 MiB by default)
/// and objects that cannot be parsed are reported as errors rather than loaded. Document URIs are
/// `<base>/<object key>`, stable across passes, so the loader can be synced
/// ([`KnowledgeBase::sync`](crate::KnowledgeBase::sync) removes documents whose objects were deleted).
pub struct ObjectStoreLoader {
    store: Arc<dyn ObjectStore>,
    base: String,
    prefix: Option<Path>,
    extensions: Option<Vec<String>>,
    max_object_bytes: u64,
    parsers: ParserRegistry,
}

impl ObjectStoreLoader {
    /// `base` names the store in document URIs (`s3://bucket`, `gs://bucket`, …).
    pub fn new(store: Arc<dyn ObjectStore>, base: impl Into<String>) -> Self {
        Self {
            store,
            base: base.into().trim_end_matches('/').to_string(),
            prefix: None,
            extensions: None,
            max_object_bytes: 20 * 1024 * 1024,
            parsers: ParserRegistry::with_defaults(),
        }
    }

    /// Only load objects under this key prefix (a "directory": `docs/` and `docs` are the same).
    pub fn prefix(mut self, prefix: impl AsRef<str>) -> Self {
        let p = prefix.as_ref().trim_matches('/');
        self.prefix = (!p.is_empty()).then(|| Path::from(p));
        self
    }

    /// Only load objects with these extensions (case-insensitive, without the dot). An empty list loads every
    /// object.
    pub fn extensions<I, S>(mut self, extensions: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extensions = Some(
            extensions
                .into_iter()
                .map(|e| e.into().trim_start_matches('.').to_lowercase())
                .collect(),
        );
        self
    }

    /// Skips objects larger than this (default 20 MiB).
    pub fn max_object_bytes(mut self, bytes: u64) -> Self {
        self.max_object_bytes = bytes;
        self
    }

    /// Replaces the parser registry (e.g. to add a custom format).
    pub fn parsers(mut self, parsers: ParserRegistry) -> Self {
        self.parsers = parsers;
        self
    }

    fn effective_extensions(&self) -> Vec<String> {
        match &self.extensions {
            Some(e) => e.clone(),
            None => {
                let mut all: Vec<String> = TEXT_EXTENSIONS.iter().map(|s| s.to_string()).collect();
                all.extend(self.parsers.extensions());
                all
            }
        }
    }

    fn uri(&self, key: &Path) -> String {
        format!("{}/{}", self.base, key)
    }

    async fn read(&self, meta: ObjectMeta) -> Result<Document> {
        let uri = self.uri(&meta.location);
        if meta.size > self.max_object_bytes {
            return Err(RagError::InvalidInput(format!(
                "{uri} is {} bytes, over the {} byte limit",
                meta.size, self.max_object_bytes
            )));
        }
        let failed = |e: object_store::Error| RagError::Io {
            path: uri.clone(),
            source: std::io::Error::other(e),
        };
        let bytes = self
            .store
            .get(&meta.location)
            .await
            .map_err(failed)?
            .bytes()
            .await
            .map_err(failed)?;
        let ext = meta.location.extension().unwrap_or_default().to_lowercase();
        let parser = self
            .parsers
            .for_extension(&ext)
            .unwrap_or_else(|| Arc::new(TextParser::plain()));
        let parsed = parse_blocking(parser, bytes.to_vec())
            .await
            .map_err(|e| RagError::Parse(format!("{uri}: {e}")))?;
        let mut doc = Document::new(Source::new(SourceKind::Bucket, uri.clone()), parsed.text)
            .mime(parsed.mime)
            .metadata("path", uri)
            .metadata("file_name", meta.location.filename().unwrap_or_default())
            .metadata("extension", ext)
            .metadata("modified", json!(meta.last_modified.timestamp()));
        if let Some(tag) = &meta.e_tag {
            doc = doc.metadata("etag", tag.as_str());
        }
        for (key, value) in parsed.metadata {
            doc.metadata.insert(key, value);
        }
        Ok(doc)
    }
}

impl Loader for ObjectStoreLoader {
    fn scope(&self) -> Option<SourceScope> {
        Some(SourceScope::prefix(
            SourceKind::Bucket,
            match &self.prefix {
                // trailing slash so `docs` does not claim `docs2/x`
                Some(p) => format!("{}/{p}/", self.base),
                None => format!("{}/", self.base),
            },
        ))
    }

    fn load(&self) -> BoxStream<'_, Result<Document>> {
        Box::pin(stream! {
            let extensions = self.effective_extensions();
            let mut objects: Vec<ObjectMeta> = vec![];
            let mut listing = self.store.list(self.prefix.as_ref());
            while let Some(item) = listing.next().await {
                match item {
                    Ok(meta) => {
                        let ext = meta.location.extension().unwrap_or_default().to_lowercase();
                        let hidden = meta.location.parts().any(|p| p.as_ref().starts_with('.'));
                        if !hidden && (extensions.is_empty() || extensions.contains(&ext)) {
                            objects.push(meta);
                        }
                    }
                    Err(e) => {
                        // a partial listing must not look complete, or a sync would delete what it missed
                        yield Err(RagError::Io {
                            path: format!("listing {}", self.base),
                            source: std::io::Error::other(e),
                        });
                        return;
                    }
                }
            }
            objects.sort_by(|a, b| a.location.cmp(&b.location));
            for meta in objects {
                yield self.read(meta).await;
            }
        })
    }
}

/// An [`ObjectStoreLoader`] for an S3 bucket or an S3-compatible service (MinIO, Cloudflare R2, …).
///
/// Credentials come from the standard AWS chain (environment variables, profile, instance or task role), never
/// from code. Plain `http://` endpoints are refused unless the host is loopback (a local MinIO for tests).
#[cfg(feature = "s3")]
#[must_use]
pub struct S3Loader {
    bucket: String,
    region: Option<String>,
    endpoint: Option<String>,
    prefix: String,
}

#[cfg(feature = "s3")]
impl S3Loader {
    /// Objects in `bucket`; credentials and region come from the standard AWS environment variables.
    pub fn new(bucket: impl Into<String>) -> Self {
        Self {
            bucket: bucket.into(),
            region: None,
            endpoint: None,
            prefix: String::new(),
        }
    }

    /// The bucket's region.
    pub fn region(mut self, region: impl Into<String>) -> Self {
        self.region = Some(region.into());
        self
    }

    /// A custom endpoint for S3-compatible services. Must be `https://` unless the host is loopback.
    pub fn endpoint(mut self, url: impl Into<String>) -> Self {
        self.endpoint = Some(url.into());
        self
    }

    /// Only load objects under this key prefix.
    pub fn prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Builds the loader; fails on a plain-`http` endpoint that is not loopback or on bad settings.
    pub fn build(self) -> Result<ObjectStoreLoader> {
        use object_store::aws::AmazonS3Builder;

        let mut b = AmazonS3Builder::from_env().with_bucket_name(&self.bucket);
        if let Some(r) = &self.region {
            b = b.with_region(r);
        }
        if let Some(e) = &self.endpoint {
            let lower = e.to_ascii_lowercase();
            if lower.starts_with("http://") {
                if !is_loopback_url(&lower) {
                    return Err(RagError::Config(format!(
                        "S3 endpoint `{e}` is plain HTTP; use https:// (plain HTTP is allowed only for loopback hosts)"
                    )));
                }
                b = b.with_allow_http(true);
            } else if !lower.starts_with("https://") {
                return Err(RagError::Config(format!(
                    "S3 endpoint `{e}` must be an https:// URL"
                )));
            }
            b = b.with_endpoint(e);
        }
        let s3 = b
            .build()
            .map_err(|e| RagError::Config(format!("S3 settings: {e}")))?;
        Ok(
            ObjectStoreLoader::new(Arc::new(s3), format!("s3://{}", self.bucket))
                .prefix(&self.prefix),
        )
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
    use object_store::PutPayload;
    use object_store::memory::InMemory;

    use super::*;

    async fn store() -> Arc<dyn ObjectStore> {
        let s = InMemory::new();
        for (key, body) in [
            ("docs/a.md", "# Alpha\n\nFirst."),
            ("docs/sub/b.txt", "Second."),
            ("docs/.hidden/c.txt", "Hidden."),
            ("docs/image.png", "\u{89}PNG"),
            ("docs2/d.txt", "Elsewhere."),
        ] {
            s.put(&Path::from(key), PutPayload::from(body.as_bytes().to_vec()))
                .await
                .unwrap();
        }
        Arc::new(s)
    }

    #[tokio::test]
    async fn loads_supported_objects_under_the_prefix() {
        let loader = ObjectStoreLoader::new(store().await, "mem://kb").prefix("docs/");
        let docs: Vec<Document> = loader.load().map(|d| d.unwrap()).collect().await;
        let uris: Vec<&str> = docs.iter().map(|d| d.source.uri.as_str()).collect();
        assert_eq!(uris, ["mem://kb/docs/a.md", "mem://kb/docs/sub/b.txt"]);
        assert_eq!(docs[0].mime, "text/markdown");
        assert_eq!(docs[1].metadata["file_name"], json!("b.txt"));
        let scope = loader.scope().unwrap();
        assert!(scope.contains(&docs[0].source));
        assert!(!scope.contains(&Source::new(SourceKind::Bucket, "mem://kb/docs2/d.txt")));
    }

    #[tokio::test]
    async fn oversized_objects_are_errors_not_documents() {
        let loader = ObjectStoreLoader::new(store().await, "mem://kb")
            .prefix("docs")
            .max_object_bytes(10);
        let results: Vec<Result<Document>> = loader.load().collect().await;
        assert!(results.iter().any(|r| r.is_err()));
        assert!(
            results.iter().any(|r| r.is_ok()),
            "short objects still load"
        );
    }

    #[cfg(feature = "s3")]
    #[test]
    fn plain_http_endpoints_must_be_loopback() {
        assert!(
            S3Loader::new("b")
                .endpoint("http://example.com")
                .build()
                .is_err()
        );
        assert!(
            S3Loader::new("b")
                .endpoint("ftp://example.com")
                .build()
                .is_err()
        );
        assert!(
            S3Loader::new("b")
                .region("us-east-1")
                .endpoint("http://127.0.0.1:9000")
                .build()
                .is_ok()
        );
    }
}
