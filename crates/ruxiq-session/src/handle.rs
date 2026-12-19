use std::sync::{Arc, Mutex, MutexGuard};

use serde_json::{Map, Value};

use crate::artifact::{Artifact, ArtifactInfo, ArtifactStore};
use crate::error::{Result, SessionError};
use crate::session::SessionKey;

/// The session a turn runs in, handed to tools and hooks through
/// [`Extensions`](ruxiq_tools::Extensions): `ctx.extension::<SessionHandle>()`.
///
/// Reads see the state as of the start of the turn plus this turn's own changes. Changes are saved, together with the
/// turn, when it ends: `app:` keys for the whole app, `user:` keys for the user, `temp:` keys not at all.
#[derive(Clone)]
pub struct SessionHandle {
    inner: Arc<Inner>,
}

struct Inner {
    key: SessionKey,
    state: Mutex<Map<String, Value>>,
    delta: Mutex<Map<String, Value>>,
    artifacts: Option<Arc<dyn ArtifactStore>>,
    saved: Mutex<Vec<ArtifactInfo>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl std::fmt::Debug for SessionHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionHandle")
            .field("key", &self.inner.key)
            .finish_non_exhaustive()
    }
}

impl SessionHandle {
    /// A handle over `state`. The runner makes one per turn; make your own to drive tools outside a runner.
    pub fn new(
        key: SessionKey,
        state: Map<String, Value>,
        artifacts: Option<Arc<dyn ArtifactStore>>,
    ) -> Self {
        Self {
            inner: Arc::new(Inner {
                key,
                state: Mutex::new(state),
                delta: Mutex::new(Map::new()),
                artifacts,
                saved: Mutex::new(vec![]),
            }),
        }
    }

    /// The session this turn belongs to.
    pub fn key(&self) -> &SessionKey {
        &self.inner.key
    }

    /// A state value as this turn sees it, including changes made during the turn.
    pub fn get(&self, key: &str) -> Option<Value> {
        lock(&self.inner.state).get(key).cloned()
    }

    /// The whole state as this turn sees it.
    pub fn state(&self) -> Map<String, Value> {
        lock(&self.inner.state).clone()
    }

    /// Sets a key; `null` removes it.
    pub fn set(&self, key: impl Into<String>, value: impl Into<Value>) {
        let (key, value) = (key.into(), value.into());
        {
            let mut s = lock(&self.inner.state);
            if value.is_null() {
                s.remove(&key);
            } else {
                s.insert(key.clone(), value.clone());
            }
        }
        lock(&self.inner.delta).insert(key, value);
    }

    /// Removes a key.
    pub fn remove(&self, key: impl Into<String>) {
        self.set(key, Value::Null);
    }

    /// This turn's changes, as a delta.
    pub fn delta(&self) -> Map<String, Value> {
        lock(&self.inner.delta).clone()
    }

    fn store(&self) -> Result<&Arc<dyn ArtifactStore>> {
        self.inner
            .artifacts
            .as_ref()
            .ok_or_else(|| SessionError::Invalid("no artifact store is configured".into()))
    }

    /// Saves a new version of the artifact `name`; fails if the runner has no artifact store.
    pub async fn save_artifact(&self, name: &str, artifact: &Artifact) -> Result<ArtifactInfo> {
        let info = self.store()?.save(&self.inner.key, name, artifact).await?;
        lock(&self.inner.saved).push(info.clone());
        Ok(info)
    }

    /// Loads `version` of the artifact `name`, or its latest version when `None`.
    pub async fn load_artifact(
        &self,
        name: &str,
        version: Option<u64>,
    ) -> Result<Option<(ArtifactInfo, Artifact)>> {
        self.store()?.load(&self.inner.key, name, version).await
    }

    /// Names of the session's artifacts.
    pub async fn list_artifacts(&self) -> Result<Vec<String>> {
        self.store()?.list(&self.inner.key).await
    }

    /// Artifact versions saved through this handle.
    pub fn saved_artifacts(&self) -> Vec<ArtifactInfo> {
        lock(&self.inner.saved).clone()
    }
}
