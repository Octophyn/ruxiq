//! Remembers which documents an ingestion run has finished, so an interrupted
//! run can be repeated without redoing their expensive work.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::error::{RagError, Result};

/// Records finished documents as (id, content hash) pairs.
#[async_trait]
pub trait IngestCheckpoint: Send + Sync {
    /// Whether this exact content of the document was ingested to completion.
    async fn is_done(&self, doc_id: &str, content_hash: &str) -> Result<bool>;

    /// Records that this content of the document was ingested.
    async fn mark_done(&self, doc_id: &str, content_hash: &str) -> Result<()>;

    /// Forgets a document (it was removed or must be redone).
    async fn forget(&self, doc_id: &str) -> Result<()>;
}

/// Keeps the checkpoint in memory; for tests.
#[derive(Default)]
pub struct MemoryCheckpoint {
    done: Mutex<HashMap<String, String>>,
}

impl MemoryCheckpoint {
    /// An empty checkpoint.
    pub fn new() -> Self {
        Self::default()
    }

    /// Documents recorded.
    pub fn len(&self) -> usize {
        self.done.lock().map(|d| d.len()).unwrap_or(0)
    }

    /// Whether nothing is recorded.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[async_trait]
impl IngestCheckpoint for MemoryCheckpoint {
    async fn is_done(&self, doc_id: &str, content_hash: &str) -> Result<bool> {
        let done = self
            .done
            .lock()
            .map_err(|_| RagError::Store("checkpoint lock poisoned".into()))?;
        Ok(done.get(doc_id).is_some_and(|h| h == content_hash))
    }

    async fn mark_done(&self, doc_id: &str, content_hash: &str) -> Result<()> {
        self.done
            .lock()
            .map_err(|_| RagError::Store("checkpoint lock poisoned".into()))?
            .insert(doc_id.to_owned(), content_hash.to_owned());
        Ok(())
    }

    async fn forget(&self, doc_id: &str) -> Result<()> {
        self.done
            .lock()
            .map_err(|_| RagError::Store("checkpoint lock poisoned".into()))?
            .remove(doc_id);
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Line {
    id: String,
    /// Content hash; absent on a "forget" line.
    hash: Option<String>,
}

struct FileInner {
    file: File,
    done: HashMap<String, String>,
}

/// Append-only checkpoint in a JSON Lines file. Every `mark_done` is written
/// before it returns, so a crash loses at most the document in progress; a
/// torn final line is ignored on load.
pub struct FileCheckpoint {
    inner: Arc<Mutex<FileInner>>,
}

impl FileCheckpoint {
    /// Opens the file at `path`, creating it if needed.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let io = |source| RagError::Io {
            path: path.display().to_string(),
            source,
        };
        let mut done = HashMap::new();
        if path.exists() {
            for line in BufReader::new(File::open(path).map_err(io)?).lines() {
                let Ok(line) = line else { break };
                // a line cut short by a crash is simply not a record
                let Ok(rec) = serde_json::from_str::<Line>(&line) else {
                    continue;
                };
                match rec.hash {
                    Some(h) => done.insert(rec.id, h),
                    None => done.remove(&rec.id),
                };
            }
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(io)?;
        // a crash can leave the last record without its newline; end that line now,
        // or the next record would be glued onto it and lost
        let unterminated = std::fs::read(path)
            .map_err(io)?
            .last()
            .is_some_and(|b| *b != b'\n');
        if unterminated {
            file.write_all(b"\n")
                .and_then(|_| file.flush())
                .map_err(io)?;
        }
        Ok(Self {
            inner: Arc::new(Mutex::new(FileInner { file, done })),
        })
    }

    /// Documents recorded.
    pub fn len(&self) -> usize {
        self.inner.lock().map(|i| i.done.len()).unwrap_or(0)
    }

    /// Whether nothing is recorded.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    async fn append(
        &self,
        line: Line,
        apply: impl FnOnce(&mut HashMap<String, String>) + Send + 'static,
    ) -> Result<()> {
        let inner = self.inner.clone();
        tokio::task::spawn_blocking(move || {
            let mut g = inner
                .lock()
                .map_err(|_| RagError::Store("checkpoint lock poisoned".into()))?;
            let mut text =
                serde_json::to_string(&line).map_err(|e| RagError::Store(e.to_string()))?;
            text.push('\n');
            g.file
                .write_all(text.as_bytes())
                .and_then(|_| g.file.flush())
                .map_err(|e| RagError::Store(format!("writing checkpoint: {e}")))?;
            apply(&mut g.done);
            Ok(())
        })
        .await
        .map_err(|e| RagError::Store(format!("checkpoint task failed: {e}")))?
    }
}

#[async_trait]
impl IngestCheckpoint for FileCheckpoint {
    async fn is_done(&self, doc_id: &str, content_hash: &str) -> Result<bool> {
        let g = self
            .inner
            .lock()
            .map_err(|_| RagError::Store("checkpoint lock poisoned".into()))?;
        Ok(g.done.get(doc_id).is_some_and(|h| h == content_hash))
    }

    async fn mark_done(&self, doc_id: &str, content_hash: &str) -> Result<()> {
        let (id, hash) = (doc_id.to_owned(), content_hash.to_owned());
        let line = Line {
            id: id.clone(),
            hash: Some(hash.clone()),
        };
        self.append(line, move |done| {
            done.insert(id, hash);
        })
        .await
    }

    async fn forget(&self, doc_id: &str) -> Result<()> {
        let id = doc_id.to_owned();
        self.append(
            Line {
                id: id.clone(),
                hash: None,
            },
            move |done| {
                done.remove(&id);
            },
        )
        .await
    }
}
