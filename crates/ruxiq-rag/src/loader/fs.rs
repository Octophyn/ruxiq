use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use async_stream::stream;
use futures_util::stream::BoxStream;
use serde_json::json;
use walkdir::WalkDir;

use std::sync::Arc;

use super::{Loader, SourceScope};
use crate::error::{RagError, Result};
use crate::model::{Document, Source, SourceKind};
use crate::parse::{ParserRegistry, TextParser, parse_blocking};

/// Plain-text formats loaded as-is, in addition to whatever the parser registry handles.
pub(crate) const TEXT_EXTENSIONS: &[&str] = &[
    "txt", "rst", "rs", "py", "js", "ts", "tsx", "go", "java", "c", "h", "cpp", "toml", "yaml",
    "yml",
];
const SKIPPED_DIRS: &[&str] = &["target", "node_modules"];

/// Recursively loads files from a directory (or a single file).
///
/// Formats with a parser in the registry (markdown, CSV, JSON and, per
/// feature, HTML, PDF, DOCX) are parsed; other listed extensions are read as
/// UTF-8 text. Hidden entries and `target`/`node_modules` are skipped,
/// symlinks are not followed, and files that are too large or cannot be
/// parsed are reported as errors rather than loaded.
pub struct FileSystemLoader {
    root: PathBuf,
    extensions: Option<Vec<String>>,
    max_file_bytes: u64,
    parsers: ParserRegistry,
}

impl FileSystemLoader {
    /// Loads files under `root`, skipping files over 20 MiB.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            extensions: None,
            max_file_bytes: 20 * 1024 * 1024,
            parsers: ParserRegistry::with_defaults(),
        }
    }

    /// Replaces the parser registry (e.g. to add a custom format).
    pub fn parsers(mut self, parsers: ParserRegistry) -> Self {
        self.parsers = parsers;
        self
    }

    /// The extensions loaded when none were set explicitly.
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

    /// Only load files with these extensions (case-insensitive, without the dot).
    /// An empty list loads every file.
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

    /// Skips files larger than this.
    pub fn max_file_bytes(mut self, bytes: u64) -> Self {
        self.max_file_bytes = bytes;
        self
    }

    async fn read(&self, path: &Path) -> Result<Document> {
        let io = |source| RagError::Io {
            path: path.display().to_string(),
            source,
        };
        let meta = tokio::fs::metadata(path).await.map_err(io)?;
        if meta.len() > self.max_file_bytes {
            return Err(RagError::InvalidInput(format!(
                "{} is {} bytes, over the {} byte limit",
                path.display(),
                meta.len(),
                self.max_file_bytes
            )));
        }
        let bytes = tokio::fs::read(path).await.map_err(io)?;
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_lowercase();
        let parser = self
            .parsers
            .for_extension(&ext)
            .unwrap_or_else(|| Arc::new(TextParser::plain()));
        let parsed = parse_blocking(parser, bytes)
            .await
            .map_err(|e| RagError::Parse(format!("{}: {e}", path.display())))?;

        let abs = tokio::fs::canonicalize(path).await.map_err(io)?;
        let mut doc = Document::new(
            Source::new(SourceKind::File, abs.display().to_string()),
            parsed.text,
        )
        .mime(parsed.mime)
        .metadata("path", abs.display().to_string())
        .metadata(
            "file_name",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default(),
        )
        .metadata("extension", ext);
        if let Some(secs) = meta
            .modified()
            .ok()
            .and_then(|m| m.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
        {
            doc = doc.metadata("modified", json!(secs));
        }
        for (key, value) in parsed.metadata {
            doc.metadata.insert(key, value);
        }
        Ok(doc)
    }
}

fn wanted(extensions: &[String], path: &Path) -> bool {
    extensions.is_empty()
        || path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| extensions.contains(&e.to_lowercase()))
}

fn list(root: &Path, extensions: &[String]) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = WalkDir::new(root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| {
            // never filter the root itself, even if it is a hidden or `target` dir
            e.depth() == 0 || {
                let name = e.file_name().to_string_lossy();
                !name.starts_with('.')
                    && !(e.file_type().is_dir() && SKIPPED_DIRS.contains(&name.as_ref()))
            }
        })
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file() && wanted(extensions, e.path()))
        .map(|e| e.into_path())
        .collect();
    paths.sort();
    paths
}

impl Loader for FileSystemLoader {
    fn scope(&self) -> Option<SourceScope> {
        let root = std::fs::canonicalize(&self.root).ok()?;
        Some(if root.is_dir() {
            // trailing separator so `/data/docs` does not claim `/data/docs2/x`
            SourceScope::prefix(
                SourceKind::File,
                format!("{}{}", root.display(), std::path::MAIN_SEPARATOR),
            )
        } else {
            SourceScope::exact(SourceKind::File, root.display().to_string())
        })
    }

    fn load(&self) -> BoxStream<'_, Result<Document>> {
        Box::pin(stream! {
            // directory walking is blocking I/O; keep it off the async workers
            let (root, extensions) = (self.root.clone(), self.effective_extensions());
            let paths = match tokio::task::spawn_blocking(move || list(&root, &extensions)).await {
                Ok(paths) => paths,
                Err(e) => {
                    yield Err(RagError::Io {
                        path: self.root.display().to_string(),
                        source: std::io::Error::other(e),
                    });
                    return;
                }
            };
            for path in paths {
                yield self.read(&path).await;
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;

    async fn load_all(loader: &FileSystemLoader) -> Vec<Result<Document>> {
        loader.load().collect().await
    }

    #[tokio::test]
    async fn loads_text_files_recursively_with_metadata() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        std::fs::write(dir.path().join("a.md"), "# A").unwrap();
        std::fs::write(dir.path().join("sub/b.txt"), "bee").unwrap();
        std::fs::write(dir.path().join("image.png"), [0u8, 1, 2]).unwrap();

        let docs: Vec<_> = load_all(&FileSystemLoader::new(dir.path()))
            .await
            .into_iter()
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(docs.len(), 2);
        let md = docs
            .iter()
            .find(|d| d.metadata["file_name"] == "a.md")
            .unwrap();
        assert_eq!(md.mime, "text/markdown");
        assert_eq!(md.metadata["extension"], "md");
        assert_eq!(md.source.kind, SourceKind::File);
        let txt = docs
            .iter()
            .find(|d| d.metadata["file_name"] == "b.txt")
            .unwrap();
        assert_eq!(txt.mime, "text/plain");
    }

    #[tokio::test]
    async fn skips_hidden_and_build_directories() {
        let dir = tempfile::tempdir().unwrap();
        for d in [".git", "target", "node_modules", "src"] {
            std::fs::create_dir(dir.path().join(d)).unwrap();
            std::fs::write(dir.path().join(d).join("f.txt"), "x").unwrap();
        }
        std::fs::write(dir.path().join(".hidden.txt"), "x").unwrap();
        let docs = load_all(&FileSystemLoader::new(dir.path())).await;
        assert_eq!(docs.len(), 1);
        assert!(docs[0].as_ref().unwrap().source.uri.ends_with("src/f.txt"));
    }

    #[tokio::test]
    async fn reports_bad_files_without_stopping() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("bad.txt"), [0xff, 0xfe, 0xfd]).unwrap();
        std::fs::write(dir.path().join("big.txt"), "x".repeat(100)).unwrap();
        std::fs::write(dir.path().join("good.txt"), "ok").unwrap();
        let results = load_all(&FileSystemLoader::new(dir.path()).max_file_bytes(50)).await;
        assert_eq!(results.len(), 3);
        assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
        assert!(results.iter().any(|r| matches!(r, Err(RagError::Parse(_)))));
        assert!(
            results
                .iter()
                .any(|r| matches!(r, Err(RagError::InvalidInput(_))))
        );
    }

    #[tokio::test]
    async fn custom_extensions_and_single_file_root() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.log"), "log").unwrap();
        std::fs::write(dir.path().join("b.txt"), "txt").unwrap();
        let only_logs = load_all(&FileSystemLoader::new(dir.path()).extensions([".LOG"])).await;
        assert_eq!(only_logs.len(), 1);
        let single = load_all(&FileSystemLoader::new(dir.path().join("b.txt"))).await;
        assert_eq!(single.len(), 1);
    }
}
