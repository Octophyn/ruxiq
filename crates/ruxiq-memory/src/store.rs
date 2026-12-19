use std::collections::HashMap;
use std::sync::RwLock;

use async_trait::async_trait;

use crate::error::{MemoryError, Result};
use crate::model::{Memory, Scope};

/// Where memories live. Implement it for a database; [`InMemoryStore`] is provided.
///
/// Tenant isolation is enforced by the manager, but a store should still
/// only ever return one tenant's data from [`list`](Self::list).
///
/// Implementors must guarantee:
/// - Memories are keyed by (tenant, id): the same id in another tenant is another memory, and `get`/`remove`
///   never touch a different tenant's data.
/// - `put` replaces any memory with the same key; `get` returns every field exactly as put, `None` when absent.
/// - `remove` returns `true` only when something was removed.
/// - `list` returns every memory of the tenant, active or not (the manager filters), and nothing of others.
///
/// Only [`list_scopes`](Self::list_scopes) has a default (it filters [`list`](Self::list)); override it with an
/// indexed query, since the manager uses it on every `remember` and `recall`. Check an implementation with
/// `ruxiq_testkit::conformance::memory_store`.
#[async_trait]
pub trait MemoryStore: Send + Sync {
    /// Saves a memory, replacing one with the same id.
    async fn put(&self, memory: Memory) -> Result<()>;
    /// Loads the memory `id` of `tenant`.
    async fn get(&self, tenant: &str, id: &str) -> Result<Option<Memory>>;
    /// Deletes it; `false` if it did not exist.
    async fn remove(&self, tenant: &str, id: &str) -> Result<bool>;
    /// Every memory of the tenant, active or not.
    async fn list(&self, tenant: &str) -> Result<Vec<Memory>>;
    /// The tenant's memories in any of `scopes`, active or not.
    async fn list_scopes(&self, tenant: &str, scopes: &[Scope]) -> Result<Vec<Memory>> {
        Ok(self
            .list(tenant)
            .await?
            .into_iter()
            .filter(|m| scopes.contains(&m.scope))
            .collect())
    }
}

/// Keeps memories in memory; for tests and small deployments.
#[derive(Default)]
pub struct InMemoryStore {
    // tenant -> id -> memory
    data: RwLock<HashMap<String, HashMap<String, Memory>>>,
}

impl InMemoryStore {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Everything, for saving to disk.
    pub fn snapshot(&self) -> Vec<Memory> {
        self.data
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .flat_map(|t| t.values().cloned())
            .collect()
    }

    /// Adds memories, for example from a [`snapshot`](Self::snapshot).
    pub fn restore(&self, memories: Vec<Memory>) {
        let mut data = self.data.write().unwrap_or_else(|e| e.into_inner());
        for m in memories {
            data.entry(m.tenant.clone())
                .or_default()
                .insert(m.id.clone(), m);
        }
    }
}

fn poisoned<T>(_: T) -> MemoryError {
    MemoryError::Store("lock poisoned".into())
}

#[async_trait]
impl MemoryStore for InMemoryStore {
    async fn put(&self, memory: Memory) -> Result<()> {
        let mut d = self.data.write().map_err(poisoned)?;
        d.entry(memory.tenant.clone())
            .or_default()
            .insert(memory.id.clone(), memory);
        Ok(())
    }
    async fn get(&self, tenant: &str, id: &str) -> Result<Option<Memory>> {
        Ok(self
            .data
            .read()
            .map_err(poisoned)?
            .get(tenant)
            .and_then(|t| t.get(id))
            .cloned())
    }
    async fn remove(&self, tenant: &str, id: &str) -> Result<bool> {
        Ok(self
            .data
            .write()
            .map_err(poisoned)?
            .get_mut(tenant)
            .and_then(|t| t.remove(id))
            .is_some())
    }
    async fn list(&self, tenant: &str) -> Result<Vec<Memory>> {
        Ok(self
            .data
            .read()
            .map_err(poisoned)?
            .get(tenant)
            .map(|t| t.values().cloned().collect())
            .unwrap_or_default())
    }
}
