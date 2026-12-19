//! Saving runs so they outlive the process.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use async_trait::async_trait;

use crate::error::{AgentError, Result};
use crate::state::RunState;

/// Where run states are kept. Saving the same run again replaces it.
///
/// Implementors must guarantee:
/// - `load` returns exactly the state last `save`d (every field, including `owner` and any text), or `None` for an
///   unknown id.
/// - `delete` returns `true` only when something was removed; `list` returns every saved run id, sorted.
/// - Calls may come concurrently from many runs (and, for shared stores, many processes).
///
/// `request_cancel` and `take_cancel_request` default to declining cross-process cancellation (`Ok(false)`).
/// Override both or neither: requests are per run, repeated requests count once, and taking one clears it.
///
/// Check an implementation with `ruxiq_testkit::conformance::run_store`.
#[async_trait]
pub trait RunStore: Send + Sync {
    /// Saves the run, replacing any earlier save.
    async fn save(&self, state: &RunState) -> Result<()>;
    /// Loads the run `run_id`.
    async fn load(&self, run_id: &str) -> Result<Option<RunState>>;
    /// Deletes it; `false` if it did not exist.
    async fn delete(&self, run_id: &str) -> Result<bool>;
    /// Ids of every saved run.
    async fn list(&self) -> Result<Vec<String>>;

    /// Asks whichever process is running `run_id` to cancel it, even if that is not this one. Returns `false` when the store
    /// cannot carry the request (the default), in which case a cancel only works in the process that runs the run.
    ///
    /// The running agent polls [`take_cancel_request`](Self::take_cancel_request) while it works, so the run stops within about
    /// half a second.
    async fn request_cancel(&self, _run_id: &str) -> Result<bool> {
        Ok(false)
    }

    /// Whether a cancel was requested for `run_id`; reading it clears the request.
    async fn take_cancel_request(&self, _run_id: &str) -> Result<bool> {
        Ok(false)
    }
}

fn store_err(e: impl std::fmt::Display) -> AgentError {
    AgentError::Store(e.to_string())
}

/// Keeps runs in memory; for tests.
#[derive(Default)]
pub struct InMemoryRunStore(
    Mutex<HashMap<String, RunState>>,
    Mutex<std::collections::HashSet<String>>,
);

impl InMemoryRunStore {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl RunStore for InMemoryRunStore {
    async fn save(&self, state: &RunState) -> Result<()> {
        self.0
            .lock()
            .map_err(store_err)?
            .insert(state.run_id.clone(), state.clone());
        Ok(())
    }
    async fn load(&self, run_id: &str) -> Result<Option<RunState>> {
        Ok(self.0.lock().map_err(store_err)?.get(run_id).cloned())
    }
    async fn delete(&self, run_id: &str) -> Result<bool> {
        Ok(self.0.lock().map_err(store_err)?.remove(run_id).is_some())
    }
    async fn list(&self) -> Result<Vec<String>> {
        let mut ids: Vec<_> = self.0.lock().map_err(store_err)?.keys().cloned().collect();
        ids.sort();
        Ok(ids)
    }
    async fn request_cancel(&self, run_id: &str) -> Result<bool> {
        self.1.lock().map_err(store_err)?.insert(run_id.to_string());
        Ok(true)
    }
    async fn take_cancel_request(&self, run_id: &str) -> Result<bool> {
        Ok(self.1.lock().map_err(store_err)?.remove(run_id))
    }
}

/// One JSON file per run in a directory. Writes go to a temporary file first and are
/// renamed into place, so a crash never leaves a half-written run.
pub struct FileRunStore {
    dir: PathBuf,
}

impl FileRunStore {
    /// Stores runs in `dir`, creating it if needed.
    pub async fn open(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        tokio::fs::create_dir_all(&dir).await.map_err(store_err)?;
        Ok(Self { dir })
    }

    fn path(&self, run_id: &str) -> Result<PathBuf> {
        if run_id.is_empty()
            || !run_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(AgentError::Store(format!(
                "`{run_id}` is not a valid run id"
            )));
        }
        Ok(self.dir.join(format!("{run_id}.json")))
    }
}

#[async_trait]
impl RunStore for FileRunStore {
    async fn save(&self, state: &RunState) -> Result<()> {
        let path = self.path(&state.run_id)?;
        let tmp = path.with_extension("json.tmp");
        let json = serde_json::to_vec(state).map_err(store_err)?;
        tokio::fs::write(&tmp, json).await.map_err(store_err)?;
        tokio::fs::rename(&tmp, &path).await.map_err(store_err)
    }

    async fn load(&self, run_id: &str) -> Result<Option<RunState>> {
        match tokio::fs::read(self.path(run_id)?).await {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|e| AgentError::Store(format!("corrupt run `{run_id}`: {e}"))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(store_err(e)),
        }
    }

    async fn delete(&self, run_id: &str) -> Result<bool> {
        match tokio::fs::remove_file(self.path(run_id)?).await {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(store_err(e)),
        }
    }

    async fn list(&self) -> Result<Vec<String>> {
        let mut rd = tokio::fs::read_dir(&self.dir).await.map_err(store_err)?;
        let mut ids = vec![];
        while let Some(e) = rd.next_entry().await.map_err(store_err)? {
            if let Some(name) = e.file_name().to_str().and_then(|n| n.strip_suffix(".json")) {
                ids.push(name.to_string());
            }
        }
        ids.sort();
        Ok(ids)
    }

    async fn request_cancel(&self, run_id: &str) -> Result<bool> {
        let marker = self.path(run_id)?.with_extension("cancel");
        tokio::fs::write(marker, b"").await.map_err(store_err)?;
        Ok(true)
    }

    async fn take_cancel_request(&self, run_id: &str) -> Result<bool> {
        match tokio::fs::remove_file(self.path(run_id)?.with_extension("cancel")).await {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(store_err(e)),
        }
    }
}
