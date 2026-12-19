use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use async_trait::async_trait;

use crate::error::{Result, WorkflowError};
use crate::state::WorkflowState;

/// Where workflow states are saved so a run can be resumed after a restart.
///
/// Implementors must guarantee that `save` replaces any earlier state of the same run, `load` returns exactly the
/// state last saved (or `None` for an unknown run), and `list` returns every saved run id, sorted. Calls may come
/// concurrently from several runs. No method has a default.
///
/// Check an implementation with `ruxiq_testkit::conformance::state_store`.
#[async_trait]
pub trait StateStore: Send + Sync {
    /// Saves the run, replacing any earlier save.
    async fn save(&self, state: &WorkflowState) -> Result<()>;
    /// Loads the run `run_id`.
    async fn load(&self, run_id: &str) -> Result<Option<WorkflowState>>;
    /// Ids of every saved run.
    async fn list(&self) -> Result<Vec<String>>;
}

fn err(e: impl std::fmt::Display) -> WorkflowError {
    WorkflowError::Store(e.to_string())
}

/// Keeps runs in memory; for tests.
#[derive(Default)]
pub struct InMemoryStateStore(Mutex<HashMap<String, WorkflowState>>);

impl InMemoryStateStore {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl StateStore for InMemoryStateStore {
    async fn save(&self, s: &WorkflowState) -> Result<()> {
        self.0
            .lock()
            .map_err(err)?
            .insert(s.run_id.clone(), s.clone());
        Ok(())
    }
    async fn load(&self, id: &str) -> Result<Option<WorkflowState>> {
        Ok(self.0.lock().map_err(err)?.get(id).cloned())
    }
    async fn list(&self) -> Result<Vec<String>> {
        let mut v: Vec<_> = self.0.lock().map_err(err)?.keys().cloned().collect();
        v.sort();
        Ok(v)
    }
}

/// One JSON file per run, replaced atomically.
pub struct FileStateStore {
    dir: PathBuf,
}

impl FileStateStore {
    /// Stores runs in `dir`, creating it if needed.
    pub async fn open(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        tokio::fs::create_dir_all(&dir).await.map_err(err)?;
        Ok(Self { dir })
    }

    fn path(&self, id: &str) -> Result<PathBuf> {
        if id.is_empty()
            || !id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(WorkflowError::Store(format!(
                "`{id}` is not a valid run id"
            )));
        }
        Ok(self.dir.join(format!("{id}.json")))
    }
}

#[async_trait]
impl StateStore for FileStateStore {
    async fn save(&self, s: &WorkflowState) -> Result<()> {
        let path = self.path(&s.run_id)?;
        let tmp = path.with_extension("json.tmp");
        let bytes = serde_json::to_vec(s).map_err(err)?;
        // durable before visible: the data reaches the disk, then the rename, then the directory entry,
        // so a crash or power cut leaves either the old state or the new one, never an empty file
        tokio::task::spawn_blocking(move || -> std::io::Result<()> {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
            std::fs::rename(&tmp, &path)?;
            if let Some(dir) = path.parent() {
                std::fs::File::open(dir)?.sync_all()?;
            }
            Ok(())
        })
        .await
        .map_err(err)?
        .map_err(err)
    }
    async fn load(&self, id: &str) -> Result<Option<WorkflowState>> {
        match tokio::fs::read(self.path(id)?).await {
            Ok(b) => serde_json::from_slice(&b).map(Some).map_err(err),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(err(e)),
        }
    }
    async fn list(&self) -> Result<Vec<String>> {
        let mut rd = tokio::fs::read_dir(&self.dir).await.map_err(err)?;
        let mut ids = vec![];
        while let Some(e) = rd.next_entry().await.map_err(err)? {
            if let Some(n) = e.file_name().to_str().and_then(|n| n.strip_suffix(".json")) {
                ids.push(n.to_string());
            }
        }
        ids.sort();
        Ok(ids)
    }
}
