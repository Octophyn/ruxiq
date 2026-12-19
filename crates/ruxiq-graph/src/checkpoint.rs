//! Where threads are kept between steps, runs and processes.

use std::collections::{BTreeMap, BTreeSet};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use ruxiq_tools::Principal;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{GraphError, Result};
use crate::graph::Next;

pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or_default()
}

/// An id no other process produces either: time, a counter and 64 random bits.
pub(crate) fn new_id(prefix: &str) -> String {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let mut h = RandomState::new().build_hasher();
    h.write_u64(n);
    format!("{prefix}_{:x}_{n:x}_{:x}", now_ms(), h.finish())
}

/// Which conversation: a thread id within one graph, for one owner.
///
/// The owner (tenant and subject of the caller's [`Principal`]) is part of the key, so a caller can only ever reach
/// its own threads, and two callers may use the same thread id without noticing each other.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ThreadKey {
    /// The graph's name.
    pub graph: String,
    /// The owner's tenant.
    pub tenant: Option<String>,
    /// The owner.
    pub subject: Option<String>,
    /// The thread id.
    pub thread: String,
}

impl ThreadKey {
    /// A thread without an owner.
    pub fn new(graph: impl Into<String>, thread: impl Into<String>) -> Self {
        Self {
            graph: graph.into(),
            tenant: None,
            subject: None,
            thread: thread.into(),
        }
    }

    /// Owned by `principal`'s tenant and subject.
    pub fn owned_by(mut self, principal: &Principal) -> Self {
        self.tenant = principal.tenant.clone();
        self.subject = principal.subject.clone();
        self
    }

    /// Everything but the thread as one unambiguous string, for stores that want a single column:
    /// `["graph","tenant",null]`.
    pub fn scope(&self) -> String {
        serde_json::json!([self.graph, self.tenant, self.subject]).to_string()
    }
}

/// A question a node asked with [`NodeCtx::interrupt`](crate::NodeCtx::interrupt). The run waits until it is answered.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Interrupt {
    /// Answer this id with [`Graph::resume_many`](crate::Graph::resume_many) when several interrupts are open.
    pub id: String,
    /// The node that asked.
    pub node: String,
    /// What the node wants answered.
    pub payload: Value,
    /// Why the previous answer was not accepted, if there was one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected: Option<String>,
}

/// What a finished node contributed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TaskResult {
    /// The node's update, as JSON.
    pub update: Value,
    /// Where the node said to go.
    #[serde(default)]
    pub goto: Next,
}

/// One node to run in a step, and how far it got.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Task {
    /// Unique id; the same when the node is run again for this work.
    pub id: String,
    /// The node to run.
    pub node: String,
    /// What [`Next::send`] passed to this run of the node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item: Option<Value>,
    /// Set once the node finished while others of the step had not, so a retry does not run it again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<TaskResult>,
    /// Open questions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interrupts: Vec<Interrupt>,
    /// Answers so far, by interrupt id.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub answers: BTreeMap<String, Value>,
    /// What the node saved to survive being run again ([`NodeCtx::once`](crate::NodeCtx::once)).
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub saved: Map<String, Value>,
    /// Why the last attempt failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Task {
    pub(crate) fn new(node: String, item: Option<Value>) -> Self {
        Self {
            id: new_id("task"),
            node,
            item,
            result: None,
            interrupts: vec![],
            answers: BTreeMap::new(),
            saved: Map::new(),
            error: None,
        }
    }

    /// The same work, not started yet.
    pub(crate) fn fresh(&self) -> Self {
        Self::new(self.node.clone(), self.item.clone())
    }

    /// Whether running it now can get further: it is unfinished and not just waiting for an answer.
    pub(crate) fn runnable(&self) -> bool {
        self.result.is_none()
            && (self.interrupts.is_empty()
                || self
                    .interrupts
                    .iter()
                    .any(|i| self.answers.contains_key(&i.id)))
    }
}

/// What a checkpoint was saved for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Source {
    /// A run started with new input.
    Input,
    /// A step finished.
    Step,
    /// A stopped run was picked up again.
    Resume,
    /// The state was edited with [`Graph::update_state`](crate::Graph::update_state).
    Update,
    /// Copied from another thread.
    Fork,
}

/// A thread at one moment: the state and what is to run next.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Checkpoint {
    /// Unique id.
    pub id: String,
    /// The checkpoint this one was made from. Branches (time travel) show up as two checkpoints with one parent.
    pub parent: Option<String>,
    /// Position in the thread. The highest is the current one.
    pub seq: u64,
    /// Steps taken to get here.
    pub step: u64,
    /// What made it.
    pub source: Source,
    /// The state, as JSON.
    pub state: Value,
    /// The nodes of the next step. Empty when the graph has finished.
    pub tasks: Vec<Task>,
    /// Joins that are waiting for more nodes: which have arrived.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub joins: BTreeMap<String, BTreeSet<String>>,
    /// When it was made, in milliseconds since the Unix epoch.
    pub created_ms: u64,
    /// The metadata of the run that made it.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub metadata: Map<String, Value>,
}

impl Checkpoint {
    /// A checkpoint with a new id, no tasks and the time set to now.
    pub fn new(seq: u64, source: Source, state: Value) -> Self {
        Self {
            id: new_id("cp"),
            parent: None,
            seq,
            step: 0,
            source,
            state,
            tasks: vec![],
            joins: BTreeMap::new(),
            created_ms: now_ms(),
            metadata: Map::new(),
        }
    }

    /// Open questions of the nodes of this step.
    pub fn interrupts(&self) -> Vec<Interrupt> {
        self.tasks
            .iter()
            .flat_map(|t| t.interrupts.iter().cloned())
            .collect()
    }

    /// The nodes of the next step that have not finished yet, in order.
    pub fn next(&self) -> Vec<String> {
        self.tasks
            .iter()
            .filter(|t| t.result.is_none())
            .map(|t| t.node.clone())
            .collect()
    }
}

/// Keeps the checkpoints of threads.
///
/// Implementors must guarantee:
/// - `put` inserts a checkpoint, or replaces the one with the same id in that thread. Inserting one whose `seq` another
///   checkpoint of the thread already has fails with [`GraphError::Concurrent`] and changes nothing. The check and
///   the insert are one atomic operation, also between processes: it is what keeps two runs from overwriting each other.
/// - `get` returns exactly what was put; without an id, the checkpoint with the highest `seq`.
/// - Nothing of one [`ThreadKey`] is ever visible through another: graph, tenant, subject and thread all count, and
///   `None` differs from an empty string.
/// - `list` is newest first (highest `seq`), `threads` is sorted by thread id.
/// - Calls may come concurrently.
///
/// Check an implementation with `ruxiq_testkit::conformance::checkpoint_store`.
#[async_trait]
pub trait CheckpointStore: Send + Sync {
    /// Saves a checkpoint of the thread `key`.
    async fn put(&self, key: &ThreadKey, checkpoint: &Checkpoint) -> Result<()>;

    /// The checkpoint with this id, or the newest one.
    async fn get(&self, key: &ThreadKey, id: Option<&str>) -> Result<Option<Checkpoint>>;

    /// Up to `limit` checkpoints with a `seq` below `before` (all when `None`), newest first.
    async fn list(
        &self,
        key: &ThreadKey,
        before: Option<u64>,
        limit: usize,
    ) -> Result<Vec<Checkpoint>>;

    /// Removes the checkpoints with a `seq` above `seq`, returning how many. Used to undo a run.
    async fn delete_after(&self, key: &ThreadKey, seq: u64) -> Result<u64>;

    /// Removes a thread. `false` when there was none.
    async fn delete_thread(&self, key: &ThreadKey) -> Result<bool>;

    /// Up to `limit` thread ids with the same graph and owner as `scope` (its `thread` is ignored), sorted, starting
    /// after `after`.
    async fn threads(
        &self,
        scope: &ThreadKey,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<String>>;
}

/// Checkpoints in memory: for tests and for processes whose threads need not survive a restart. Nothing is ever
/// removed by itself; delete threads you are done with.
#[derive(Default)]
pub struct InMemoryCheckpoints(Mutex<BTreeMap<ThreadKey, BTreeMap<u64, Checkpoint>>>);

impl InMemoryCheckpoints {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<ThreadKey, BTreeMap<u64, Checkpoint>>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[async_trait]
impl CheckpointStore for InMemoryCheckpoints {
    async fn put(&self, key: &ThreadKey, cp: &Checkpoint) -> Result<()> {
        let mut all = self.lock();
        let thread = all.entry(key.clone()).or_default();
        if thread.get(&cp.seq).is_some_and(|c| c.id != cp.id) {
            return Err(GraphError::Concurrent);
        }
        thread.insert(cp.seq, cp.clone());
        Ok(())
    }

    async fn get(&self, key: &ThreadKey, id: Option<&str>) -> Result<Option<Checkpoint>> {
        let all = self.lock();
        let Some(thread) = all.get(key) else {
            return Ok(None);
        };
        Ok(match id {
            Some(id) => thread.values().find(|c| c.id == id).cloned(),
            None => thread.values().next_back().cloned(),
        })
    }

    async fn list(
        &self,
        key: &ThreadKey,
        before: Option<u64>,
        limit: usize,
    ) -> Result<Vec<Checkpoint>> {
        let all = self.lock();
        Ok(all
            .get(key)
            .into_iter()
            .flat_map(|t| t.range(..before.unwrap_or(u64::MAX)).rev())
            .take(limit)
            .map(|(_, c)| c.clone())
            .collect())
    }

    async fn delete_after(&self, key: &ThreadKey, seq: u64) -> Result<u64> {
        let mut all = self.lock();
        let Some(thread) = all.get_mut(key) else {
            return Ok(0);
        };
        let before = thread.len();
        thread.retain(|s, _| *s <= seq);
        Ok((before - thread.len()) as u64)
    }

    async fn delete_thread(&self, key: &ThreadKey) -> Result<bool> {
        Ok(self.lock().remove(key).is_some())
    }

    async fn threads(
        &self,
        scope: &ThreadKey,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<String>> {
        let all = self.lock();
        Ok(all
            .iter()
            .filter(|(k, t)| {
                !t.is_empty()
                    && (&k.graph, &k.tenant, &k.subject)
                        == (&scope.graph, &scope.tenant, &scope.subject)
                    && after.is_none_or(|a| k.thread.as_str() > a)
            })
            .take(limit)
            .map(|(k, _)| k.thread.clone())
            .collect())
    }
}
