use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;

use async_stream::stream;
use futures_util::stream::BoxStream;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

use super::{Loader, SourceScope};
use crate::error::{RagError, Result};
use crate::model::{Document, Source, SourceKind};
use crate::parse::{ParserRegistry, TextParser, parse_blocking};

const TEXT_EXTENSIONS: &[&str] = &[
    "txt", "rst", "rs", "py", "js", "ts", "tsx", "go", "java", "c", "h", "cpp", "toml", "yaml",
    "yml",
];

fn git_err(what: &str, detail: impl std::fmt::Display) -> RagError {
    RagError::Store(format!("git {what}: {detail}"))
}

/// Remote repositories are given as URLs; anything else is a local path.
fn is_remote(repo: &str) -> bool {
    repo.contains("://") || (repo.contains('@') && repo.contains(':') && !Path::new(repo).exists())
}

/// Removes embedded credentials (`https://user:token@host/...`) so they never
/// end up in document uris or metadata.
fn strip_credentials(url: &str) -> String {
    match url.split_once("://") {
        Some((scheme, rest)) => {
            let (authority, path) = rest.split_once('/').map_or((rest, ""), |(a, p)| (a, p));
            let host = authority.rsplit('@').next().unwrap_or(authority);
            if path.is_empty() {
                format!("{scheme}://{host}")
            } else {
                format!("{scheme}://{host}/{path}")
            }
        }
        None => url.to_owned(),
    }
}

fn check_remote_url(url: &str) -> Result<()> {
    let allowed = ["https://", "http://", "ssh://", "git://"];
    if url.starts_with('-')
        || !(allowed.iter().any(|p| url.starts_with(p))
            || (url.contains('@') && url.contains(':') && !url.contains("://")))
    {
        return Err(RagError::Config(format!(
            "unsupported repository url `{}`: use https, http, ssh or git",
            strip_credentials(url)
        )));
    }
    Ok(())
}

struct Blob {
    path: String,
    oid: String,
}

/// Indexes the files of a git repository as of one commit.
///
/// Only tracked files are read, so `.gitignore`d and untracked files never
/// appear. Documents carry the commit and blob ids; their uri omits the
/// commit, so re-ingesting a newer revision updates documents in place and
/// only changed files cost embeddings. Remote URLs are shallow-cloned into a
/// temporary directory that is removed afterwards.
///
/// Requires the `git` executable.
pub struct GitLoader {
    repo: String,
    rev: Option<String>,
    subdir: Option<String>,
    extensions: Option<Vec<String>>,
    max_file_bytes: u64,
    parsers: ParserRegistry,
}

impl GitLoader {
    /// `repo` is a local path or a remote url (`https://`, `http://`, `ssh://`, `git://`, scp-style).
    pub fn new(repo: impl Into<String>) -> Self {
        Self {
            repo: repo.into(),
            rev: None,
            subdir: None,
            extensions: None,
            max_file_bytes: 5 * 1024 * 1024,
            parsers: ParserRegistry::with_defaults(),
        }
    }

    /// Branch, tag or commit to read (default `HEAD`). For remote repositories
    /// it must be a branch or tag name.
    pub fn rev(mut self, rev: impl Into<String>) -> Self {
        self.rev = Some(rev.into());
        self
    }

    /// Only index files below this directory of the repository.
    pub fn subdir(mut self, subdir: impl Into<String>) -> Self {
        self.subdir = Some(subdir.into().trim_matches('/').to_owned());
        self
    }

    /// Only files with these extensions.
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

    /// Skips files larger than this (default 5 MiB).
    pub fn max_file_bytes(mut self, bytes: u64) -> Self {
        self.max_file_bytes = bytes;
        self
    }

    /// Replaces the parser registry.
    pub fn parsers(mut self, parsers: ParserRegistry) -> Self {
        self.parsers = parsers;
        self
    }

    fn label(&self) -> String {
        if is_remote(&self.repo) {
            strip_credentials(&self.repo)
        } else {
            std::fs::canonicalize(&self.repo)
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| self.repo.clone())
        }
    }

    fn wants(&self, path: &str) -> bool {
        if let Some(dir) = &self.subdir
            && !dir.is_empty()
            && !(path == dir || path.starts_with(&format!("{dir}/")))
        {
            return false;
        }
        let ext = Path::new(path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_lowercase();
        match &self.extensions {
            Some(list) => list.contains(&ext),
            None => {
                TEXT_EXTENSIONS.contains(&ext.as_str())
                    || self.parsers.for_extension(&ext).is_some()
            }
        }
    }
}

async fn git(dir: &Path, args: &[&str]) -> Result<Vec<u8>> {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .env("GIT_TERMINAL_PROMPT", "0")
        .output()
        .await
        .map_err(|e| git_err("could not run git (is it installed?)", e))?;
    if !out.status.success() {
        return Err(git_err(
            args.first().copied().unwrap_or("command"),
            String::from_utf8_lossy(&out.stderr).trim(),
        ));
    }
    Ok(out.stdout)
}

/// Parses `git ls-tree -r -z --long` output, keeping regular blobs within the size limit.
fn parse_tree(raw: &[u8], max_bytes: u64) -> Vec<(Blob, u64)> {
    String::from_utf8_lossy(raw)
        .split('\0')
        .filter_map(|entry| {
            let (meta, path) = entry.split_once('\t')?;
            let mut f = meta.split_whitespace();
            let (mode, kind, oid, size) = (f.next()?, f.next()?, f.next()?, f.next()?);
            // skip submodules and symlinks, which are not file content
            if kind != "blob" || mode == "120000" {
                return None;
            }
            let size: u64 = size.parse().ok()?;
            (size <= max_bytes).then(|| {
                (
                    Blob {
                        path: path.to_owned(),
                        oid: oid.to_owned(),
                    },
                    size,
                )
            })
        })
        .collect()
}

impl Loader for GitLoader {
    fn scope(&self) -> Option<SourceScope> {
        Some(SourceScope::prefix(
            SourceKind::Git,
            format!("git+{}#", self.label()),
        ))
    }

    fn load(&self) -> BoxStream<'_, Result<Document>> {
        Box::pin(stream! {
            // keep the temp dir alive for the whole stream; it is deleted on drop
            let mut _clone_guard = None;
            let repo_dir: PathBuf = if is_remote(&self.repo) {
                if let Err(e) = check_remote_url(&self.repo) {
                    yield Err(e);
                    return;
                }
                let tmp = match tempfile::tempdir() {
                    Ok(t) => t,
                    Err(e) => {
                        yield Err(RagError::Io { path: "<tempdir>".into(), source: e });
                        return;
                    }
                };
                let mut cmd = Command::new("git");
                cmd.args(["-c", "protocol.ext.allow=never", "clone", "--quiet", "--depth", "1", "--no-checkout"]);
                if let Some(rev) = &self.rev {
                    cmd.args(["--branch", rev]);
                }
                let cloned = cmd
                    .arg("--")
                    .arg(&self.repo)
                    .arg(tmp.path())
                    .env("GIT_TERMINAL_PROMPT", "0")
                    .env("GIT_ALLOW_PROTOCOL", "https:http:ssh:git")
                    .output()
                    .await;
                match cloned {
                    Ok(o) if o.status.success() => {}
                    Ok(o) => {
                        yield Err(git_err("clone", String::from_utf8_lossy(&o.stderr).trim()));
                        return;
                    }
                    Err(e) => {
                        yield Err(git_err("could not run git (is it installed?)", e));
                        return;
                    }
                }
                let path = tmp.path().to_path_buf();
                _clone_guard = Some(tmp);
                path
            } else {
                PathBuf::from(&self.repo)
            };

            let rev = if is_remote(&self.repo) { "HEAD" } else { self.rev.as_deref().unwrap_or("HEAD") };
            if rev.starts_with('-') {
                yield Err(RagError::Config(format!("invalid revision `{rev}`")));
                return;
            }
            let commit = match git(&repo_dir, &["rev-parse", "--verify", &format!("{rev}^{{commit}}")]).await {
                Ok(out) => String::from_utf8_lossy(&out).trim().to_owned(),
                Err(e) => { yield Err(e); return; }
            };
            // unusable commit dates only cost the optional `committed_at` field
            let committed_at: Option<i64> = git(&repo_dir, &["show", "-s", "--format=%ct", &commit])
                .await
                .ok()
                .and_then(|out| String::from_utf8_lossy(&out).trim().parse().ok());
            let tree = match git(&repo_dir, &["ls-tree", "-r", "-z", "--long", &commit]).await {
                Ok(t) => t,
                Err(e) => { yield Err(e); return; }
            };
            let blobs: Vec<Blob> = parse_tree(&tree, self.max_file_bytes)
                .into_iter()
                .map(|(b, _)| b)
                .filter(|b| self.wants(&b.path))
                .collect();
            if blobs.is_empty() {
                return;
            }

            // one long-lived `cat-file --batch` process instead of a spawn per file
            let mut child = match Command::new("git")
                .arg("-C").arg(&repo_dir)
                .args(["cat-file", "--batch"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()
            {
                Ok(c) => c,
                Err(e) => { yield Err(git_err("could not run git (is it installed?)", e)); return; }
            };
            let (Some(mut stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
                yield Err(git_err("cat-file", "could not attach to process pipes"));
                return;
            };
            let mut stdout = BufReader::new(stdout);

            let label = self.label();
            for blob in blobs {
                let fetched: Result<Vec<u8>> = async {
                    stdin.write_all(format!("{}\n", blob.oid).as_bytes()).await
                        .map_err(|e| git_err("cat-file", e))?;
                    stdin.flush().await.map_err(|e| git_err("cat-file", e))?;
                    let mut header = String::new();
                    stdout.read_line(&mut header).await.map_err(|e| git_err("cat-file", e))?;
                    let size: usize = match header.split_whitespace().collect::<Vec<_>>().as_slice() {
                        [_, "blob", size] => size.parse().map_err(|_| git_err("cat-file", "bad size"))?,
                        _ => return Err(git_err("cat-file", format!("unexpected reply `{}`", header.trim()))),
                    };
                    let mut content = vec![0u8; size];
                    stdout.read_exact(&mut content).await.map_err(|e| git_err("cat-file", e))?;
                    let mut newline = [0u8; 1];
                    stdout.read_exact(&mut newline).await.map_err(|e| git_err("cat-file", e))?;
                    Ok(content)
                }.await;

                let bytes = match fetched {
                    Ok(b) => b,
                    Err(e) => { yield Err(e); return; } // the pipe is out of sync; stop rather than misattribute content
                };
                let ext = Path::new(&blob.path).extension().and_then(|e| e.to_str()).unwrap_or_default().to_lowercase();
                let parser = self.parsers.for_extension(&ext).unwrap_or_else(|| Arc::new(TextParser::plain()));
                match parse_blocking(parser, bytes).await {
                    Ok(parsed) => {
                        let mut doc = Document::new(
                            Source::new(SourceKind::Git, format!("git+{label}#{}", blob.path)),
                            parsed.text,
                        )
                        .mime(parsed.mime)
                        .metadata("repo", label.clone())
                        .metadata("path", blob.path.clone())
                        .metadata("file_name", blob.path.rsplit('/').next().unwrap_or_default())
                        .metadata("extension", ext)
                        .metadata("commit", commit.clone())
                        .metadata("blob", blob.oid.clone());
                        if let Some(t) = committed_at {
                            doc = doc.metadata("committed_at", t);
                        }
                        for (k, v) in parsed.metadata {
                            doc.metadata.insert(k, v);
                        }
                        yield Ok(doc);
                    }
                    Err(e) => yield Err(RagError::Parse(format!("{}: {e}", blob.path))),
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn credentials_are_stripped_from_urls() {
        assert_eq!(
            strip_credentials("https://user:tok@github.com/o/r.git"),
            "https://github.com/o/r.git"
        );
        assert_eq!(
            strip_credentials("https://github.com/o/r"),
            "https://github.com/o/r"
        );
        assert_eq!(strip_credentials("ssh://git@host"), "ssh://host");
        assert_eq!(strip_credentials("/local/path"), "/local/path");
    }

    #[test]
    fn dangerous_remote_urls_are_rejected() {
        for bad in [
            "--upload-pack=evil",
            "ext::sh -c id",
            "file:///etc",
            "ftp://x/y",
            "-oProxyCommand=x",
        ] {
            assert!(check_remote_url(bad).is_err(), "{bad}");
        }
        for good in [
            "https://github.com/o/r.git",
            "ssh://git@host/o/r",
            "git://host/r",
            "git@github.com:o/r.git",
        ] {
            assert!(check_remote_url(good).is_ok(), "{good}");
        }
    }

    #[test]
    fn tree_parsing_keeps_only_reasonable_blobs() {
        let raw = b"100644 blob aaaa      12\tsrc/a.rs\0\
                    120000 blob bbbb       5\tlink\0\
                    160000 commit cccc     -\tsubmodule\0\
                    100644 blob dddd 99999999\thuge.txt\0\
                    100755 blob eeee       3\tscripts/run.py\0";
        let blobs = parse_tree(raw, 1000);
        let paths: Vec<_> = blobs.iter().map(|(b, _)| b.path.as_str()).collect();
        assert_eq!(paths, ["src/a.rs", "scripts/run.py"]);
    }

    #[test]
    fn subdir_and_extension_filters() {
        let l = GitLoader::new(".").subdir("/docs/");
        assert!(l.wants("docs/guide.md") && l.wants("docs/a/b.txt"));
        assert!(!l.wants("docs2/guide.md") && !l.wants("src/lib.rs"));
        assert!(!l.wants("docs/image.png"));
        let only_rs = GitLoader::new(".").extensions([".RS"]);
        assert!(only_rs.wants("a/b.rs") && !only_rs.wants("a/b.md"));
    }
}
