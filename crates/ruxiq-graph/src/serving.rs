//! Running graphs for a server: graphs of any state type behind one interface, and what to do when a thread gets a
//! message while it is still working on the last one.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

use async_trait::async_trait;
use ruxiq_tools::{CancelToken, Principal};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};

use crate::checkpoint::{ThreadKey, new_id};
use crate::error::{GraphError, Result};
use crate::graph::Graph;
use crate::run::{GraphInput, GraphRun, GraphStream, RunConfig, Snapshot, to_value};
use crate::state::{GraphState, overwritten};

/// A graph with its state as JSON, so graphs of different types can be served side by side. Every [`Graph`] is one.
/// The methods are those of [`Graph`].
#[async_trait]
pub trait AnyGraph: Send + Sync {
    /// The graph's name.
    fn name(&self) -> &str;
    /// Its node names.
    fn node_names(&self) -> Vec<String>;
    /// A Mermaid diagram of it.
    fn mermaid(&self) -> String;
    /// Its step limit.
    fn recursion_limit(&self) -> usize;
    /// Whether the input fits the graph's state and sets only what [`StateGraph::client_fields`](crate::StateGraph::client_fields)
    /// allows.
    fn check_input(&self, input: &GraphInput<Value>) -> Result<()>;
    /// Streams a run.
    fn stream_input(&self, input: GraphInput<Value>, cfg: RunConfig) -> Result<GraphStream<Value>>;
    /// The thread's current snapshot.
    async fn state(&self, cfg: &RunConfig) -> Result<Option<Snapshot<Value>>>;
    /// Snapshots of the thread, newest first.
    async fn history(
        &self,
        cfg: &RunConfig,
        before: Option<u64>,
        limit: usize,
    ) -> Result<Vec<Snapshot<Value>>>;
    /// Changes the thread's state as if `as_node` had.
    async fn update_state(
        &self,
        cfg: &RunConfig,
        update: Value,
        as_node: Option<&str>,
    ) -> Result<Snapshot<Value>>;
    /// Copies the thread to `new_thread`.
    async fn fork_thread(&self, cfg: &RunConfig, new_thread: &str) -> Result<Snapshot<Value>>;
    /// Deletes the thread; `false` if it did not exist.
    async fn delete_thread(&self, cfg: &RunConfig) -> Result<bool>;
    /// The owner's threads, after `after`.
    async fn threads(
        &self,
        owner: &Principal,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<String>>;
    /// Undoes what happened to a thread after the checkpoint with this `seq`, or all of it.
    async fn rewind(&self, cfg: &RunConfig, seq: Option<u64>) -> Result<()>;
}

fn typed<S: GraphState>(update: Value) -> Result<S::Update> {
    serde_json::from_value(update)
        .map_err(|e| GraphError::Request(format!("the input does not fit the graph's state: {e}")))
}

#[async_trait]
impl<S: GraphState> AnyGraph for Graph<S> {
    fn name(&self) -> &str {
        Graph::name(self)
    }

    fn node_names(&self) -> Vec<String> {
        self.nodes().map(String::from).collect()
    }

    fn mermaid(&self) -> String {
        Graph::mermaid(self)
    }

    fn recursion_limit(&self) -> usize {
        self.0.recursion_limit
    }

    fn check_input(&self, input: &GraphInput<Value>) -> Result<()> {
        match input {
            GraphInput::Update(u) => {
                if let (Some(allowed), Some(fields)) = (&self.0.client_fields, u.as_object()) {
                    for (name, value) in fields {
                        if !allowed.contains(name) {
                            return Err(GraphError::Request(format!(
                                "the field `{name}` cannot be set from outside"
                            )));
                        }
                        if overwritten(value).is_some() {
                            return Err(GraphError::Request(format!(
                                "the field `{name}` cannot be overwritten from outside"
                            )));
                        }
                    }
                }
                typed::<S>(u.clone()).map(drop)
            }
            _ => Ok(()),
        }
    }

    fn stream_input(&self, input: GraphInput<Value>, cfg: RunConfig) -> Result<GraphStream<Value>> {
        let input = match input {
            GraphInput::Update(u) => GraphInput::Update(typed::<S>(u)?),
            GraphInput::Resume(a) => GraphInput::Resume(a),
            GraphInput::ResumeMany(a) => GraphInput::ResumeMany(a),
            GraphInput::Continue => GraphInput::Continue,
        };
        let GraphStream { rx, handle } = Graph::stream_input(self, input, cfg);
        let handle = tokio::spawn(async move {
            handle
                .await
                .map_err(|e| GraphError::Request(format!("the run task failed: {e}")))??
                .map(|s| to_value(&s))
        });
        Ok(GraphStream { rx, handle })
    }

    async fn state(&self, cfg: &RunConfig) -> Result<Option<Snapshot<Value>>> {
        Graph::state(self, cfg)
            .await?
            .map(|s| s.map(|s| to_value(&s)))
            .transpose()
    }

    async fn history(
        &self,
        cfg: &RunConfig,
        before: Option<u64>,
        limit: usize,
    ) -> Result<Vec<Snapshot<Value>>> {
        Graph::history(self, cfg, before, limit)
            .await?
            .into_iter()
            .map(|s| s.map(|s| to_value(&s)))
            .collect()
    }

    async fn update_state(
        &self,
        cfg: &RunConfig,
        update: Value,
        as_node: Option<&str>,
    ) -> Result<Snapshot<Value>> {
        Graph::update_state(self, cfg, typed::<S>(update)?, as_node)
            .await?
            .map(|s| to_value(&s))
    }

    async fn fork_thread(&self, cfg: &RunConfig, new_thread: &str) -> Result<Snapshot<Value>> {
        Graph::fork_thread(self, cfg, new_thread)
            .await?
            .map(|s| to_value(&s))
    }

    async fn delete_thread(&self, cfg: &RunConfig) -> Result<bool> {
        Graph::delete_thread(self, cfg).await
    }

    async fn threads(
        &self,
        owner: &Principal,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<String>> {
        Graph::threads(self, owner, after, limit).await
    }

    async fn rewind(&self, cfg: &RunConfig, seq: Option<u64>) -> Result<()> {
        Graph::rewind(self, cfg, seq).await
    }
}

/// What to do with a message for a thread that is still working on the last one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DoubleText {
    /// Refuse it with [`GraphError::Busy`].
    #[default]
    Reject,
    /// Run it when the current run has ended. Messages waiting are lost if the process stops.
    Enqueue,
    /// Stop the current run, keep what it did, and run this.
    Interrupt,
    /// Stop the current run, undo it, and run this.
    Rollback,
}

#[derive(Default)]
struct Slot {
    /// Held by the run in progress.
    running: Arc<AsyncMutex<()>>,
    current: Mutex<Option<Current>>,
}

#[derive(Clone)]
struct Current {
    cancel: CancelToken,
    /// The thread's newest checkpoint when the run started, `None` for a new thread. Not set until the run has started.
    before: Arc<OnceLock<Option<u64>>>,
}

type Slots = Arc<Mutex<HashMap<ThreadKey, Arc<Slot>>>>;

/// Use of a thread's slot, which is forgotten when nobody uses it any more.
struct SlotRef {
    slots: Slots,
    key: ThreadKey,
    slot: Arc<Slot>,
}

impl SlotRef {
    fn new(slots: &Slots, key: ThreadKey) -> Self {
        let slot = lock(slots).entry(key.clone()).or_default().clone();
        Self {
            slots: slots.clone(),
            key,
            slot,
        }
    }
}

impl Drop for SlotRef {
    fn drop(&mut self) {
        let mut slots = lock(&self.slots);
        // only the map and this one
        if Arc::strong_count(&self.slot) == 2 {
            slots.remove(&self.key);
        }
    }
}

/// Keeps a thread reserved while a run holds it.
struct Reservation {
    _running: OwnedMutexGuard<()>,
    used: SlotRef,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        *lock(&self.used.slot.current) = None;
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Graphs for a server: at most one run per thread at a time **in this process**, with a [`DoubleText`] policy for
/// what comes in meanwhile. When two processes run the same thread at once, only one of them can save the next step; the
/// other fails with [`GraphError::Concurrent`].
#[derive(Clone, Default)]
pub struct Threads {
    graphs: BTreeMap<String, Arc<dyn AnyGraph>>,
    slots: Slots,
}

impl Threads {
    /// No graphs yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Serves `graph` under its name. It needs a checkpoint store.
    pub fn graph(mut self, graph: impl AnyGraph + 'static) -> Self {
        self.add(Arc::new(graph));
        self
    }

    /// Serves `graph` under its name.
    pub fn add(&mut self, graph: Arc<dyn AnyGraph>) {
        self.graphs.insert(graph.name().to_string(), graph);
    }

    /// The names of the graphs.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.graphs.keys().map(String::as_str)
    }

    /// The graph called `name`.
    pub fn get(&self, name: &str) -> Option<&Arc<dyn AnyGraph>> {
        self.graphs.get(name)
    }

    /// An id for a new thread.
    pub fn new_thread_id() -> String {
        new_id("thread")
    }

    fn find(&self, graph: &str) -> Result<Arc<dyn AnyGraph>> {
        self.graphs
            .get(graph)
            .cloned()
            .ok_or_else(|| GraphError::NotFound(format!("there is no graph `{graph}`")))
    }

    fn key(graph: &str, cfg: &RunConfig) -> Result<ThreadKey> {
        let thread = cfg
            .thread
            .as_deref()
            .ok_or_else(|| GraphError::Request("say which thread".into()))?;
        Ok(ThreadKey::new(graph, thread).owned_by(&cfg.principal.clone().unwrap_or_default()))
    }

    /// Waits for (or takes over) the thread, as the policy says.
    async fn reserve(
        &self,
        key: ThreadKey,
        policy: DoubleText,
    ) -> Result<(Reservation, Option<Current>)> {
        let used = SlotRef::new(&self.slots, key);
        let slot = &used.slot;
        let mut undo = None;
        let guard = match slot.running.clone().try_lock_owned() {
            Ok(g) => g,
            Err(_) => {
                match policy {
                    DoubleText::Reject => return Err(GraphError::Busy),
                    DoubleText::Enqueue => {}
                    DoubleText::Interrupt | DoubleText::Rollback => {
                        let current = lock(&slot.current).clone();
                        if let Some(c) = current {
                            c.cancel.cancel();
                            if policy == DoubleText::Rollback {
                                undo = Some(c);
                            }
                        }
                    }
                }
                slot.running.clone().lock_owned().await
            }
        };
        Ok((
            Reservation {
                _running: guard,
                used,
            },
            undo,
        ))
    }

    /// Starts a run in a thread and streams it. The thread and the caller are in `cfg`.
    pub async fn stream(
        &self,
        graph: &str,
        input: GraphInput<Value>,
        mut cfg: RunConfig,
        policy: DoubleText,
    ) -> Result<GraphStream<Value>> {
        let g = self.find(graph)?;
        g.check_input(&input)?; // before anything is stopped for it
        let (reservation, undo) = self.reserve(Self::key(graph, &cfg)?, policy).await?;
        let before = Arc::new(OnceLock::new());
        *lock(&reservation.used.slot.current) = Some(Current {
            cancel: cfg.cancel.clone(),
            before: before.clone(),
        });
        if let Some(seq) = undo.and_then(|u| u.before.get().copied()) {
            g.rewind(&cfg, seq).await?;
        }
        // callers may ask for fewer steps than the graph allows, not more
        let limit = g.recursion_limit();
        cfg.recursion_limit = Some(cfg.recursion_limit.unwrap_or(limit).min(limit));
        let newest = RunConfig {
            checkpoint: None,
            ..cfg.clone()
        };
        let _ = before.set(g.state(&newest).await?.map(|s| s.seq));
        cfg.hold = Some(Arc::new(reservation));
        g.stream_input(input, cfg)
    }

    /// Starts a run in a thread and waits for it to end.
    pub async fn run(
        &self,
        graph: &str,
        input: GraphInput<Value>,
        cfg: RunConfig,
        policy: DoubleText,
    ) -> Result<GraphRun<Value>> {
        self.stream(graph, input, cfg, policy).await?.finish().await
    }

    /// Stops the run in progress in a thread. `false` when none is (in this process).
    pub fn cancel(&self, graph: &str, cfg: &RunConfig) -> Result<bool> {
        let key = Self::key(graph, cfg)?;
        let current = lock(&self.slots)
            .get(&key)
            .and_then(|s| lock(&s.current).clone());
        Ok(current.map(|c| c.cancel.cancel()).is_some())
    }

    /// Edits a thread's state ([`Graph::update_state`]), unless a run is in progress.
    pub async fn update_state(
        &self,
        graph: &str,
        cfg: &RunConfig,
        update: Value,
        as_node: Option<&str>,
    ) -> Result<Snapshot<Value>> {
        let g = self.find(graph)?;
        let _r = self
            .reserve(Self::key(graph, cfg)?, DoubleText::Reject)
            .await?;
        g.update_state(cfg, update, as_node).await
    }

    /// Removes a thread, unless a run is in progress.
    pub async fn delete_thread(&self, graph: &str, cfg: &RunConfig) -> Result<bool> {
        let g = self.find(graph)?;
        let _r = self
            .reserve(Self::key(graph, cfg)?, DoubleText::Reject)
            .await?;
        g.delete_thread(cfg).await
    }
}
