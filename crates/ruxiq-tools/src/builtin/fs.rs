use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use schemars::JsonSchema;
use serde::Deserialize;

use super::clip;
use crate::{FnTool, Risk, Tool, ToolError};

const MAX_READ: u64 = 1024 * 1024;

#[derive(Deserialize, JsonSchema)]
struct PathArgs {
    /// Path relative to the working directory.
    path: String,
}

#[derive(Deserialize, JsonSchema)]
struct WriteArgs {
    /// Path relative to the working directory.
    path: String,
    content: String,
    /// Add to the end instead of replacing the file.
    #[serde(default)]
    append: bool,
}

/// Resolves `rel` inside `root`, refusing absolute paths, `..` and symlinks that lead out.
async fn resolve(root: &Path, rel: &str) -> Result<PathBuf, ToolError> {
    let rel = Path::new(rel);
    if rel.is_absolute()
        || rel
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::Prefix(_)))
    {
        return Err(ToolError::InvalidInput(
            "the path must be relative and stay inside the working directory".into(),
        ));
    }
    let joined = root.join(rel);
    // canonicalise the deepest existing ancestor to catch symlink escapes. Existence is checked without following
    // links: a dangling symlink counts as existing, so canonicalising it fails instead of the check passing on its
    // parent and the write then following the link out of the root.
    let mut existing = joined.as_path();
    while tokio::fs::symlink_metadata(existing).await.is_err() {
        match existing.parent() {
            Some(p) => existing = p,
            None => break,
        }
    }
    let real = tokio::fs::canonicalize(existing)
        .await
        .map_err(|e| ToolError::failed(e.to_string()))?;
    if !real.starts_with(root) {
        return Err(ToolError::InvalidInput(
            "the path leaves the working directory".into(),
        ));
    }
    Ok(joined)
}

fn io(e: std::io::Error) -> ToolError {
    match e.kind() {
        std::io::ErrorKind::NotFound => ToolError::failed("no such file or directory"),
        _ => ToolError::failed(e.to_string()),
    }
}

/// `read_file` and `list_dir`, confined to `root`.
pub fn read_only_file_tools(root: impl AsRef<Path>) -> std::io::Result<Vec<Arc<dyn Tool>>> {
    let root = std::fs::canonicalize(root)?;

    let r = root.clone();
    let read = FnTool::new(
        "read_file",
        "Reads a text file and returns its contents.",
        move |a: PathArgs| {
            let root = r.clone();
            async move {
                let path = resolve(&root, &a.path).await?;
                let meta = tokio::fs::metadata(&path).await.map_err(io)?;
                if !meta.is_file() {
                    return Err(ToolError::failed("not a file"));
                }
                if meta.len() > MAX_READ {
                    return Err(ToolError::failed(format!(
                        "the file is {} bytes; the limit is {MAX_READ}",
                        meta.len()
                    )));
                }
                // bounded even if the file grows after the size check
                use tokio::io::AsyncReadExt;
                let mut bytes = Vec::with_capacity(meta.len() as usize);
                tokio::fs::File::open(&path)
                    .await
                    .map_err(io)?
                    .take(MAX_READ)
                    .read_to_end(&mut bytes)
                    .await
                    .map_err(io)?;
                Ok(String::from_utf8_lossy(&bytes).into_owned())
            }
        },
    )
    .tag("file")
    .read_only()
    .idempotent();

    let r = root;
    let list = FnTool::new(
        "list_dir",
        "Lists the entries of a directory; directories end with a slash.",
        move |a: PathArgs| {
            let root = r.clone();
            async move {
                let path = resolve(&root, &a.path).await?;
                let mut rd = tokio::fs::read_dir(&path).await.map_err(io)?;
                let mut names = vec![];
                while let Some(e) = rd.next_entry().await.map_err(io)? {
                    let mut n = e.file_name().to_string_lossy().into_owned();
                    if e.file_type().await.map(|t| t.is_dir()).unwrap_or(false) {
                        n.push('/');
                    }
                    names.push(n);
                }
                names.sort();
                let (text, _) = clip(&names.join("\n"), 16 * 1024);
                Ok(if text.is_empty() {
                    "(empty)".into()
                } else {
                    text
                })
            }
        },
    )
    .tag("file")
    .read_only()
    .idempotent();

    Ok(vec![Arc::new(read), Arc::new(list)])
}

/// `read_file`, `list_dir` and `write_file`, confined to `root`. Writing is `Sensitive`.
pub fn file_tools(root: impl AsRef<Path>) -> std::io::Result<Vec<Arc<dyn Tool>>> {
    let mut tools = read_only_file_tools(&root)?;
    let root = std::fs::canonicalize(root)?;
    let write = FnTool::new(
        "write_file",
        "Writes text to a file, creating it and its parent directories if needed.",
        move |a: WriteArgs| {
            let root = root.clone();
            async move {
                let path = resolve(&root, &a.path).await?;
                if let Some(parent) = path.parent() {
                    tokio::fs::create_dir_all(parent).await.map_err(io)?;
                }
                // re-check now that the directories exist
                let path = resolve(&root, &a.path).await?;
                if a.append {
                    use tokio::io::AsyncWriteExt;
                    let mut f = tokio::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&path)
                        .await
                        .map_err(io)?;
                    f.write_all(a.content.as_bytes()).await.map_err(io)?;
                } else {
                    tokio::fs::write(&path, a.content.as_bytes())
                        .await
                        .map_err(io)?;
                }
                Ok(format!("wrote {} bytes to {}", a.content.len(), a.path))
            }
        },
    )
    .tag("file")
    .risk(Risk::Sensitive);
    tools.push(Arc::new(write));
    Ok(tools)
}
