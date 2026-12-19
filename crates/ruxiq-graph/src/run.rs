//! Running graphs: the step loop, threads and time travel.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use futures_util::Stream;
use futures_util::future::BoxFuture;
use ruxiq_tools::{CancelToken, Extensions, Principal};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::sync::mpsc;
use tokio::task::{JoinHandle, JoinSet};
use tracing::Instrument;

use crate::checkpoint::{
    Checkpoint, CheckpointStore, Interrupt, Source, Task, TaskResult, ThreadKey,
};
use crate::error::{BoxError, GraphError, NodeResult, Result};
use crate::event::{EventData, Events, GraphEvent, StreamMode};
use crate::graph::{Graph, Next, START};
use crate::node::{NodeCtx, NodeEntryRun, StepLog, run_node};
use crate::state::{Command, GraphState};

/// How to run a graph this time.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct RunConfig {
    /// The conversation to continue or start. Needs a checkpoint store. Without one the run stands alone.
    pub thread: Option<String>,
    /// Start from this checkpoint of the thread instead of the newest (time travel).
    pub checkpoint: Option<String>,
    /// Who the run is for. Owns the thread, and is who agents and tools in the graph act for.
    pub principal: Option<Principal>,
    /// Available to nodes, passed on to agents and tools, and saved with the checkpoints of the run.
    pub metadata: Map<String, Value>,
    /// Values for nodes, agents, tools and hooks (`ctx.extension::<T>()`): pools, clients, a session. Never saved, so
    /// a resumed run needs them passed again.
    pub extensions: Extensions,
    /// Stops the run when cancelled.
    pub cancel: CancelToken,
    /// Overrides the graph's step limit.
    pub recursion_limit: Option<usize>,
    /// What a stream carries; [`StreamMode::Updates`] when empty.
    pub modes: BTreeSet<StreamMode>,
    /// Stops before these nodes, besides the ones the graph itself stops at.
    pub interrupt_before: BTreeSet<String>,
    /// Stops after these nodes, besides the ones the graph itself stops at.
    pub interrupt_after: BTreeSet<String>,
    /// Dropped when the run ends; keeps the thread reserved for it.
    pub(crate) hold: Option<Arc<dyn Any + Send + Sync>>,
}

impl RunConfig {
    /// A standalone run.
    pub fn new() -> Self {
        Self::default()
    }

    /// A run in this thread.
    pub fn thread(id: impl Into<String>) -> Self {
        Self {
            thread: Some(id.into()),
            ..Self::default()
        }
    }

    /// Starts from this checkpoint.
    pub fn checkpoint(mut self, id: impl Into<String>) -> Self {
        self.checkpoint = Some(id.into());
        self
    }

    /// Runs for `principal`.
    pub fn principal(mut self, principal: Principal) -> Self {
        self.principal = Some(principal);
        self
    }

    /// Adds metadata.
    pub fn metadata(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Adds an extension.
    pub fn extension<T: Send + Sync + 'static>(mut self, value: T) -> Self {
        self.extensions = self.extensions.with(value);
        self
    }

    /// Stops the run when `token` is cancelled.
    pub fn cancel(mut self, token: CancelToken) -> Self {
        self.cancel = token;
        self
    }

    /// Overrides the step limit.
    pub fn recursion_limit(mut self, steps: usize) -> Self {
        self.recursion_limit = Some(steps);
        self
    }

    /// What a stream carries.
    pub fn modes(mut self, modes: impl IntoIterator<Item = StreamMode>) -> Self {
        self.modes = modes.into_iter().collect();
        self
    }

    /// Stops before these nodes.
    pub fn interrupt_before<T: Into<String>>(mut self, nodes: impl IntoIterator<Item = T>) -> Self {
        self.interrupt_before = nodes.into_iter().map(Into::into).collect();
        self
    }

    /// Stops after these nodes.
    pub fn interrupt_after<T: Into<String>>(mut self, nodes: impl IntoIterator<Item = T>) -> Self {
        self.interrupt_after = nodes.into_iter().map(Into::into).collect();
        self
    }

    fn key(&self, graph: &str) -> Option<ThreadKey> {
        self.thread
            .as_ref()
            .map(|t| ThreadKey::new(graph, t).owned_by(&self.principal.clone().unwrap_or_default()))
    }
}

/// What to run a thread with.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum GraphInput<U> {
    /// An update to the state, after which the graph starts from the beginning. Open questions of an earlier run are
    /// dropped.
    Update(U),
    /// The answer to the one open interrupt.
    Resume(Value),
    /// Answers by interrupt id. Interrupts left out stay open.
    ResumeMany(BTreeMap<String, Value>),
    /// Carry on where the thread stopped: after a static interrupt, a failure, a cancel or a crash. With a checkpoint
    /// id, run again from there (replay).
    Continue,
}

/// How a run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GraphStatus {
    /// Reached the end.
    Completed,
    /// Waiting: for answers to `interrupts`, or (when there are none) to be continued after a static interrupt.
    Interrupted,
    /// Stopped by its cancel token; the thread can be continued.
    Cancelled,
}

/// What a run produced.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[non_exhaustive]
pub struct GraphRun<S> {
    /// How it ended.
    pub status: GraphStatus,
    /// The state at the end.
    pub state: S,
    /// Questions to answer with [`Graph::resume`].
    pub interrupts: Vec<Interrupt>,
    /// Nodes still to run.
    pub next: Vec<String>,
    /// Steps taken by this run.
    pub steps: usize,
    /// The thread, if any.
    pub thread_id: Option<String>,
    /// The thread's newest checkpoint. `None` without a thread.
    pub checkpoint_id: Option<String>,
}

impl<S> GraphRun<S> {
    /// Whether it reached the end.
    pub fn is_completed(&self) -> bool {
        self.status == GraphStatus::Completed
    }

    pub(crate) fn map<T>(self, f: impl FnOnce(S) -> Result<T>) -> Result<GraphRun<T>> {
        Ok(GraphRun {
            status: self.status,
            state: f(self.state)?,
            interrupts: self.interrupts,
            next: self.next,
            steps: self.steps,
            thread_id: self.thread_id,
            checkpoint_id: self.checkpoint_id,
        })
    }
}

/// A thread at one checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[non_exhaustive]
pub struct Snapshot<S> {
    /// The state.
    pub state: S,
    /// Nodes still to run; empty when the graph had finished.
    pub next: Vec<String>,
    /// Open questions.
    pub interrupts: Vec<Interrupt>,
    /// Why nodes of this step failed, by node.
    pub errors: BTreeMap<String, String>,
    /// The checkpoint's id.
    pub checkpoint_id: String,
    /// The checkpoint it was made from.
    pub parent_id: Option<String>,
    /// Its position in the thread.
    pub seq: u64,
    /// Steps taken to get here.
    pub step: u64,
    /// What made it.
    pub source: Source,
    /// When it was made, in milliseconds since the Unix epoch.
    pub created_ms: u64,
    /// The metadata of the run that made it.
    pub metadata: Map<String, Value>,
}

impl<S> Snapshot<S> {
    pub(crate) fn map<T>(self, f: impl FnOnce(S) -> Result<T>) -> Result<Snapshot<T>> {
        Ok(Snapshot {
            state: f(self.state)?,
            next: self.next,
            interrupts: self.interrupts,
            errors: self.errors,
            checkpoint_id: self.checkpoint_id,
            parent_id: self.parent_id,
            seq: self.seq,
            step: self.step,
            source: self.source,
            created_ms: self.created_ms,
            metadata: self.metadata,
        })
    }
}

/// A run in progress, as a stream of events. The run goes on in a task of its own whether or not it is watched;
/// cancel it through [`RunConfig::cancel`].
pub struct GraphStream<S> {
    pub(crate) rx: mpsc::UnboundedReceiver<GraphEvent>,
    pub(crate) handle: JoinHandle<Result<GraphRun<S>>>,
}

impl<S> Stream for GraphStream<S> {
    type Item = GraphEvent;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<GraphEvent>> {
        self.rx.poll_recv(cx)
    }
}

impl<S> GraphStream<S> {
    /// Waits for the run to end.
    pub async fn finish(self) -> Result<GraphRun<S>> {
        drop(self.rx);
        self.handle
            .await
            .map_err(|e| GraphError::Request(format!("the run task failed: {e}")))?
    }
}

/// Where checkpoints of a run go.
#[derive(Clone)]
pub(crate) enum Persist {
    Nowhere,
    Store(Arc<dyn CheckpointStore>, ThreadKey),
    /// A subgraph's progress is kept by the node that runs it, so it lives and dies with that task.
    Parent(NodeCtx),
}

/// Where a subgraph's checkpoint is saved in its task.
pub(crate) const NESTED: &str = "__graph";

impl Persist {
    pub fn durable(&self) -> bool {
        match self {
            Persist::Nowhere => false,
            Persist::Store(..) => true,
            Persist::Parent(ctx) => ctx.0.log.durable(),
        }
    }

    pub fn put<'a>(&'a self, cp: &'a Checkpoint) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            match self {
                Persist::Nowhere => Ok(()),
                Persist::Store(store, key) => store.put(key, cp).await,
                Persist::Parent(ctx) => ctx.save(NESTED, cp).await,
            }
        })
    }
}

impl<S: GraphState> Graph<S> {
    /// Runs the graph once, without a thread.
    pub async fn invoke(&self, input: S::Update) -> Result<GraphRun<S>> {
        self.run(GraphInput::Update(input), RunConfig::new()).await
    }

    /// Runs the graph with new input: in a thread the input is combined with the state so far.
    pub async fn invoke_with(&self, input: S::Update, cfg: RunConfig) -> Result<GraphRun<S>> {
        self.run(GraphInput::Update(input), cfg).await
    }

    /// Answers the open interrupt and carries on. With several open, use [`resume_many`](Self::resume_many).
    pub async fn resume(&self, answer: impl Into<Value>, cfg: RunConfig) -> Result<GraphRun<S>> {
        self.run(GraphInput::Resume(answer.into()), cfg).await
    }

    /// Answers interrupts by id.
    pub async fn resume_many(
        &self,
        answers: impl IntoIterator<Item = (String, Value)>,
        cfg: RunConfig,
    ) -> Result<GraphRun<S>> {
        self.run(GraphInput::ResumeMany(answers.into_iter().collect()), cfg)
            .await
    }

    /// Carries on a thread that stopped before the end: after a static interrupt, a failure, a cancel or a crash.
    /// Nodes of the interrupted step that had finished are not run again. With [`RunConfig::checkpoint`] everything
    /// after that checkpoint is run again (replay), as a new branch of the thread.
    pub async fn continue_run(&self, cfg: RunConfig) -> Result<GraphRun<S>> {
        self.run(GraphInput::Continue, cfg).await
    }

    /// Runs the graph to the end or the next interrupt.
    pub async fn run(&self, input: GraphInput<S::Update>, cfg: RunConfig) -> Result<GraphRun<S>> {
        self.run_events(input, cfg, Events::default()).await
    }

    /// Runs the graph with new input in a background task and streams what happens.
    pub fn stream(&self, input: S::Update, cfg: RunConfig) -> GraphStream<S> {
        self.stream_input(GraphInput::Update(input), cfg)
    }

    /// [`run`](Self::run), streamed.
    pub fn stream_input(&self, input: GraphInput<S::Update>, mut cfg: RunConfig) -> GraphStream<S> {
        if cfg.modes.is_empty() {
            cfg.modes.insert(StreamMode::Updates);
        }
        let (tx, rx) = mpsc::unbounded_channel();
        let events = Events::new(tx, cfg.modes.clone());
        let graph = self.clone();
        let handle = tokio::spawn(
            async move { graph.run_events(input, cfg, events).await }.in_current_span(),
        );
        GraphStream { rx, handle }
    }

    async fn run_events(
        &self,
        input: GraphInput<S::Update>,
        cfg: RunConfig,
        events: Events,
    ) -> Result<GraphRun<S>> {
        let (persist, base, seq) = match cfg.key(self.name()) {
            Some(key) => {
                let store = self.store("a thread")?;
                let newest = store.get(&key, None).await?;
                let seq = newest.as_ref().map_or(0, |c| c.seq + 1);
                let base = match &cfg.checkpoint {
                    Some(id) if newest.as_ref().is_none_or(|c| c.id != *id) => {
                        Some(get_checkpoint(&*store, &key, id).await?)
                    }
                    _ => newest,
                };
                (Persist::Store(store, key), base, seq)
            }
            None if cfg.checkpoint.is_some() => {
                return Err(GraphError::Request("a checkpoint needs a thread".into()));
            }
            None => (Persist::Nowhere, None, 0),
        };
        self.run_from(input, cfg, events, persist, base, seq).await
    }

    /// Runs from `base`, writing checkpoints to `persist` from `seq` on.
    pub(crate) async fn run_from(
        &self,
        input: GraphInput<S::Update>,
        cfg: RunConfig,
        events: Events,
        persist: Persist,
        base: Option<Checkpoint>,
        seq: u64,
    ) -> Result<GraphRun<S>> {
        let span =
            tracing::info_span!("graph.run", graph = %self.name(), thread = cfg.thread.as_deref());
        let run = Run {
            graph: self.clone(),
            cfg,
            events,
            persist,
        };
        async {
            let result = run.drive(input, base, seq).await;
            match &result {
                Ok(r) => tracing::info!(status = ?r.status, steps = r.steps, "graph run stopped"),
                Err(e) => tracing::warn!(error = %e, "graph run failed"),
            }
            result
        }
        .instrument(span)
        .await
    }

    // ------------------------------------------------------------ threads

    fn store(&self, what: &'static str) -> Result<Arc<dyn CheckpointStore>> {
        self.0.store.clone().ok_or(GraphError::NoStore(what))
    }

    fn located(&self, cfg: &RunConfig) -> Result<(Arc<dyn CheckpointStore>, ThreadKey)> {
        let key = cfg
            .key(self.name())
            .ok_or_else(|| GraphError::Request("say which thread".into()))?;
        Ok((self.store("a thread")?, key))
    }

    fn restore(&self, value: Value) -> Result<S> {
        self.0.initial.restore(value).map_err(|e| {
            GraphError::Store(format!(
                "the saved state does not fit the graph's state: {e}"
            ))
        })
    }

    fn snapshot(&self, cp: Checkpoint) -> Result<Snapshot<S>> {
        Ok(Snapshot {
            next: cp.next(),
            interrupts: cp.interrupts(),
            errors: cp
                .tasks
                .iter()
                .filter_map(|t| t.error.clone().map(|e| (t.node.clone(), e)))
                .collect(),
            state: self.restore(cp.state)?,
            checkpoint_id: cp.id,
            parent_id: cp.parent,
            seq: cp.seq,
            step: cp.step,
            source: cp.source,
            created_ms: cp.created_ms,
            metadata: cp.metadata,
        })
    }

    /// The thread as it is now, or at [`RunConfig::checkpoint`]. `None` when there is no such thread.
    pub async fn state(&self, cfg: &RunConfig) -> Result<Option<Snapshot<S>>> {
        let (store, key) = self.located(cfg)?;
        let cp = store.get(&key, cfg.checkpoint.as_deref()).await?;
        cp.map(|c| self.snapshot(c)).transpose()
    }

    /// Up to `limit` checkpoints of the thread, newest first, with a [`Snapshot::seq`] below `before`.
    pub async fn history(
        &self,
        cfg: &RunConfig,
        before: Option<u64>,
        limit: usize,
    ) -> Result<Vec<Snapshot<S>>> {
        let (store, key) = self.located(cfg)?;
        store
            .list(&key, before, limit)
            .await?
            .into_iter()
            .map(|c| self.snapshot(c))
            .collect()
    }

    /// Edits the thread's state from outside, as a new checkpoint. Creates the thread if needed.
    ///
    /// With `as_node` the update counts as made by that node: what runs next is what follows it. Otherwise whatever was
    /// to run next still is. With [`RunConfig::checkpoint`] the edit starts a new branch from there.
    pub async fn update_state(
        &self,
        cfg: &RunConfig,
        update: S::Update,
        as_node: Option<&str>,
    ) -> Result<Snapshot<S>> {
        let (store, key) = self.located(cfg)?;
        let newest = store.get(&key, None).await?;
        let seq = newest.as_ref().map_or(0, |c| c.seq + 1);
        let base = match &cfg.checkpoint {
            Some(id) => Some(get_checkpoint(&*store, &key, id).await?),
            None => newest,
        };
        let mut state = match &base {
            Some(b) => self.restore(b.state.clone())?,
            None => self.0.initial.clone(),
        };
        state.apply(update).map_err(GraphError::Request)?;
        let mut cp = Checkpoint::new(seq, Source::Update, to_value(&state)?);
        if let Some(b) = base {
            (cp.parent, cp.step, cp.joins, cp.tasks) = (Some(b.id), b.step, b.joins, b.tasks);
        }
        if let Some(node) = as_node {
            if node != START && !self.0.nodes.contains_key(node) {
                return Err(GraphError::Request(format!("there is no node `{node}`")));
            }
            cp.tasks = self
                .0
                .advance(&state, &[(node, &Next::end())], &mut cp.joins)?;
        }
        cp.metadata = cfg.metadata.clone();
        store.put(&key, &cp).await?;
        self.snapshot(cp)
    }

    /// Starts a new thread from this one, at its newest checkpoint or [`RunConfig::checkpoint`]. The threads are
    /// independent afterwards.
    pub async fn fork_thread(
        &self,
        cfg: &RunConfig,
        new_thread: impl Into<String>,
    ) -> Result<Snapshot<S>> {
        let (store, key) = self.located(cfg)?;
        let Some(mut cp) = store.get(&key, cfg.checkpoint.as_deref()).await? else {
            return Err(GraphError::NotFound(format!(
                "thread `{}` has no such checkpoint",
                key.thread
            )));
        };
        let mut target = key;
        target.thread = new_thread.into();
        if store.get(&target, None).await?.is_some() {
            return Err(GraphError::Request(format!(
                "there already is a thread `{}`",
                target.thread
            )));
        }
        let fresh = Checkpoint::new(0, Source::Fork, Value::Null);
        (cp.id, cp.created_ms) = (fresh.id, fresh.created_ms);
        (cp.parent, cp.seq, cp.source) = (None, 0, Source::Fork);
        store.put(&target, &cp).await?;
        self.snapshot(cp)
    }

    /// Removes the thread and its history. `false` when there was none.
    pub async fn delete_thread(&self, cfg: &RunConfig) -> Result<bool> {
        let (store, key) = self.located(cfg)?;
        store.delete_thread(&key).await
    }

    /// Up to `limit` thread ids of `owner` in this graph, sorted, starting after `after`.
    pub async fn threads(
        &self,
        owner: &Principal,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<String>> {
        let scope = ThreadKey::new(self.name(), "").owned_by(owner);
        self.store("a thread")?.threads(&scope, after, limit).await
    }

    /// Undoes what was done to a thread after the checkpoint with this `seq` (everything, when `None`).
    pub(crate) async fn rewind(&self, cfg: &RunConfig, seq: Option<u64>) -> Result<()> {
        let (store, key) = self.located(cfg)?;
        match seq {
            Some(s) => store.delete_after(&key, s).await.map(drop),
            None => store.delete_thread(&key).await.map(drop),
        }
    }
}

async fn get_checkpoint(
    store: &dyn CheckpointStore,
    key: &ThreadKey,
    id: &str,
) -> Result<Checkpoint> {
    store.get(key, Some(id)).await?.ok_or_else(|| {
        GraphError::NotFound(format!("thread `{}` has no checkpoint `{id}`", key.thread))
    })
}

pub(crate) fn to_value(v: &impl Serialize) -> Result<Value> {
    serde_json::to_value(v)
        .map_err(|e| GraphError::Store(format!("the state cannot be serialised: {e}")))
}

struct Run<S: GraphState> {
    graph: Graph<S>,
    cfg: RunConfig,
    events: Events,
    persist: Persist,
}

enum Step {
    /// Every node finished.
    Done(Checkpoint),
    /// Some wait for answers.
    Interrupted(Checkpoint),
    Cancelled(Checkpoint),
}

impl<S: GraphState> Run<S> {
    /// The state as saved in checkpoints. Skipped when nobody will read it.
    fn saved_state(&self, state: &S) -> Result<Value> {
        match self.persist {
            Persist::Nowhere => Ok(Value::Null),
            _ => to_value(state),
        }
    }

    async fn commit(&self, cp: &Checkpoint) -> Result<()> {
        self.persist.put(cp).await?;
        self.events.send(
            cp.step,
            EventData::Checkpoint {
                id: cp.id.clone(),
                seq: cp.seq,
                next: cp.next(),
            },
        );
        Ok(())
    }

    fn values(&self, step: u64, state: &S) -> Result<()> {
        if self.events.wants(StreamMode::Values) {
            self.events.send(
                step,
                EventData::Values {
                    state: to_value(state)?,
                },
            );
        }
        Ok(())
    }

    fn report(&self, status: GraphStatus, state: S, cp: &Checkpoint, steps: usize) -> GraphRun<S> {
        let interrupts = cp.interrupts();
        // a subgraph's questions are reported by the outermost graph, which the caller resumes
        if status == GraphStatus::Interrupted && self.events.path.is_empty() {
            self.events.send(
                cp.step,
                EventData::Interrupted {
                    interrupts: interrupts.clone(),
                },
            );
        }
        GraphRun {
            status,
            state,
            interrupts,
            next: cp.next(),
            steps,
            thread_id: self.cfg.thread.clone(),
            checkpoint_id: match self.persist {
                Persist::Nowhere => None,
                _ => Some(cp.id.clone()),
            },
        }
    }

    /// The checkpoint the run starts with.
    fn begin(
        &self,
        input: GraphInput<S::Update>,
        base: Option<Checkpoint>,
        seq: u64,
    ) -> Result<(S, Checkpoint, bool)> {
        let g = &self.graph;
        let mut state = match &base {
            Some(b) => g.restore(b.state.clone())?,
            None => g.0.initial.clone(),
        };
        let explicit = self.cfg.checkpoint.is_some();
        let (mut cp, skip_static) = match input {
            GraphInput::Update(u) => {
                state
                    .apply(u)
                    .map_err(|e| GraphError::Request(format!("the input does not fit: {e}")))?;
                let mut cp = Checkpoint::new(seq, Source::Input, Value::Null);
                cp.tasks =
                    g.0.advance(&state, &[(START, &Next::end())], &mut cp.joins)?;
                (cp, false)
            }
            GraphInput::Continue => {
                let b = base
                    .as_ref()
                    .ok_or_else(|| GraphError::NotFound("there is nothing to continue".into()))?;
                let mut cp = Checkpoint::new(seq, Source::Resume, Value::Null);
                cp.joins = b.joins.clone();
                cp.tasks = b.tasks.clone();
                if explicit {
                    // replay: the step is run again from scratch
                    cp.tasks = b.tasks.iter().map(Task::fresh).collect();
                }
                (cp, true)
            }
            GraphInput::Resume(answer) => {
                let open = base
                    .as_ref()
                    .map(Checkpoint::interrupts)
                    .unwrap_or_default();
                let [one] = open.as_slice() else {
                    return Err(GraphError::Request(match open.len() {
                        0 => "no interrupt is open; use `continue_run` to carry on".into(),
                        n => format!(
                            "{n} interrupts are open; answer them by id: {}",
                            open.iter()
                                .map(|i| i.id.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                    }));
                };
                let answers = BTreeMap::from([(one.id.clone(), answer)]);
                (self.answered(base.as_ref(), answers, seq)?, true)
            }
            GraphInput::ResumeMany(answers) => (self.answered(base.as_ref(), answers, seq)?, true),
        };
        cp.parent = base.as_ref().map(|b| b.id.clone());
        cp.step = base.as_ref().map_or(0, |b| b.step);
        cp.metadata = self.cfg.metadata.clone();
        cp.state = self.saved_state(&state)?;
        Ok((state, cp, skip_static))
    }

    fn answered(
        &self,
        base: Option<&Checkpoint>,
        answers: BTreeMap<String, Value>,
        seq: u64,
    ) -> Result<Checkpoint> {
        let mut cp = Checkpoint::new(seq, Source::Resume, Value::Null);
        if let Some(b) = base {
            cp.joins = b.joins.clone();
            cp.tasks = b.tasks.clone();
        }
        if answers.is_empty() {
            return Err(GraphError::Request("no answers were given".into()));
        }
        for (id, answer) in answers {
            let Some(t) = cp
                .tasks
                .iter_mut()
                .find(|t| t.interrupts.iter().any(|i| i.id == id))
            else {
                return Err(GraphError::Request(format!("no interrupt `{id}` is open")));
            };
            t.answers.insert(id, answer);
        }
        Ok(cp)
    }

    async fn drive(
        &self,
        input: GraphInput<S::Update>,
        base: Option<Checkpoint>,
        seq: u64,
    ) -> Result<GraphRun<S>> {
        let g = &self.graph.0;
        let limit = self.cfg.recursion_limit.unwrap_or(g.recursion_limit);
        let is_input = matches!(input, GraphInput::Update(_));
        let (mut state, mut cp, mut skip_static) = self.begin(input, base, seq)?;
        self.commit(&cp).await?;
        if is_input {
            self.values(cp.step, &state)?;
        }
        let mut steps = 0;
        loop {
            if cp.tasks.is_empty() {
                return Ok(self.report(GraphStatus::Completed, state, &cp, steps));
            }
            if self.cfg.cancel.is_cancelled() {
                return Ok(self.report(GraphStatus::Cancelled, state, &cp, steps));
            }
            let stops = |t: &Task| {
                g.before.contains(&t.node) || self.cfg.interrupt_before.contains(&t.node)
            };
            if !std::mem::take(&mut skip_static) && cp.tasks.iter().any(stops) {
                self.pausable()?;
                return Ok(self.report(GraphStatus::Interrupted, state, &cp, steps));
            }
            if steps >= limit {
                return Err(GraphError::RecursionLimit(limit));
            }
            steps += 1;
            let done = match self.step(&state, cp).await? {
                Step::Done(cp) => cp,
                Step::Interrupted(cp) => {
                    return Ok(self.report(GraphStatus::Interrupted, state, &cp, steps));
                }
                Step::Cancelled(cp) => {
                    return Ok(self.report(GraphStatus::Cancelled, state, &cp, steps));
                }
            };
            (state, cp) = self.merge(state, &done)?;
            self.commit(&cp).await?;
            self.values(cp.step, &state)?;
            let paused =
                |t: &Task| g.after.contains(&t.node) || self.cfg.interrupt_after.contains(&t.node);
            if !cp.tasks.is_empty() && done.tasks.iter().any(paused) {
                self.pausable()?;
                return Ok(self.report(GraphStatus::Interrupted, state, &cp, steps));
            }
        }
    }

    fn pausable(&self) -> Result<()> {
        if self.persist.durable() {
            Ok(())
        } else {
            Err(GraphError::NoStore("stopping for an interrupt"))
        }
    }

    /// Combines what the nodes of a step returned, in the order the nodes were reached, and finds the next step.
    fn merge(&self, mut state: S, done: &Checkpoint) -> Result<(S, Checkpoint)> {
        let g = &self.graph.0;
        let mut owners: BTreeMap<String, &str> = BTreeMap::new();
        let mut finished = vec![];
        for t in &done.tasks {
            let Some(r) = &t.result else { continue };
            let bad = |e: String| GraphError::Node {
                node: t.node.clone(),
                source: format!("its update does not fit the state: {e}").into(),
            };
            let update: S::Update =
                serde_json::from_value(r.update.clone()).map_err(|e| bad(e.to_string()))?;
            for field in state.exclusive(&update) {
                if let Some(other) = owners.insert(field.clone(), &t.node) {
                    return Err(GraphError::Conflict {
                        field,
                        nodes: vec![other.into(), t.node.clone()],
                    });
                }
            }
            state.apply(update).map_err(bad)?;
            finished.push((t.node.as_str(), &r.goto));
        }
        let mut cp = Checkpoint::new(done.seq + 1, Source::Step, self.saved_state(&state)?);
        cp.parent = Some(done.id.clone());
        cp.step = done.step + 1;
        cp.metadata = done.metadata.clone();
        cp.joins = done.joins.clone();
        cp.tasks = g.advance(&state, &finished, &mut cp.joins)?;
        Ok((state, cp))
    }

    /// Runs the unfinished nodes of a step.
    async fn step(&self, state: &S, mut cp: Checkpoint) -> Result<Step> {
        let g = &self.graph.0;
        let step = cp.step + 1;
        let mut queue: VecDeque<Task> = cp.tasks.iter().filter(|t| t.runnable()).cloned().collect();
        for t in cp.tasks.iter_mut().filter(|t| t.runnable()) {
            t.interrupts.clear();
            t.error = None;
        }
        // with one node the next checkpoint follows at once, so saving its result first gains nothing
        let save_each = cp.tasks.len() > 1;
        let shared = Arc::new(state.clone());
        let log = Arc::new(StepLog::new(cp, self.persist.clone()));
        let mut running: JoinSet<(Task, u64, NodeEntryRun<S>)> = JoinSet::new();
        let mut interrupted = false;
        loop {
            while running.len() < g.max_concurrency
                && let Some(task) = queue.pop_front()
            {
                let Some(entry) = g.nodes.get(&task.node).cloned() else {
                    return Err(GraphError::BadTarget {
                        from: "the saved thread".into(),
                        to: task.node,
                        why: "which is no longer a node of this graph",
                    });
                };
                let ctx = NodeCtx::new(
                    &task,
                    step,
                    self.cfg.thread.clone(),
                    self.cfg.principal.clone(),
                    self.cfg.metadata.clone(),
                    self.cfg.extensions.clone(),
                    self.cfg.cancel.clone(),
                    self.events.clone(),
                    log.clone(),
                    #[cfg(feature = "memory")]
                    g.memory.clone(),
                );
                self.events.send(
                    step,
                    EventData::TaskStarted {
                        node: task.node.clone(),
                        task: task.id.clone(),
                        item: task.item.clone(),
                    },
                );
                let span = tracing::info_span!("graph.node", node = %task.node, step);
                let shared = shared.clone();
                running.spawn(
                    async move {
                        let started = Instant::now();
                        let outcome = run_node(entry, shared, ctx).await;
                        (task, started.elapsed().as_millis() as u64, outcome)
                    }
                    .instrument(span),
                );
            }
            let joined = tokio::select! {
                biased;
                _ = self.cfg.cancel.cancelled(), if !running.is_empty() => {
                    running.shutdown().await;
                    return Ok(Step::Cancelled(log.snapshot().await));
                }
                j = running.join_next() => j,
            };
            let Some(joined) = joined else { break };
            let (task, duration_ms, outcome) =
                joined.map_err(|e| GraphError::Request(format!("a node task was lost: {e}")))?;
            let finished = |error: Option<String>| {
                self.events.send(
                    step,
                    EventData::TaskFinished {
                        node: task.node.clone(),
                        task: task.id.clone(),
                        duration_ms,
                        error,
                    },
                );
            };
            match outcome {
                NodeEntryRun::Done(command) => {
                    let Command { update, goto } = command;
                    let update = to_value(&update)?;
                    finished(None);
                    self.events.send(
                        step,
                        EventData::Update {
                            node: task.node.clone(),
                            update: update.clone(),
                        },
                    );
                    log.record(&task.id, save_each, |t| {
                        t.result = Some(TaskResult { update, goto });
                        t.saved.clear();
                        t.answers.clear();
                    })
                    .await?;
                }
                NodeEntryRun::Interrupted(asked) => {
                    self.pausable()?;
                    interrupted = true;
                    log.record(&task.id, true, |t| {
                        for i in &asked {
                            t.answers.remove(&i.id);
                        }
                        t.interrupts = asked;
                    })
                    .await?;
                }
                NodeEntryRun::Failed(source) => {
                    finished(Some(source.to_string()));
                    running.shutdown().await;
                    log.record(&task.id, true, |t| t.error = Some(source.to_string()))
                        .await?;
                    return Err(GraphError::Node {
                        node: task.node,
                        source,
                    });
                }
            }
        }
        let cp = log.snapshot().await;
        // interrupts answered only in part leave questions open from before
        Ok(
            if interrupted || cp.tasks.iter().any(|t| t.result.is_none()) {
                Step::Interrupted(cp)
            } else {
                Step::Done(cp)
            },
        )
    }
}

/// A subgraph inside a node: shares the thread's identity, cancel and stream; its progress is saved with the node's.
pub(crate) async fn run_nested<C: GraphState>(
    graph: &Graph<C>,
    input: impl FnOnce() -> NodeResult<C::Update>,
    ctx: &NodeCtx,
) -> std::result::Result<GraphRun<C>, BoxError> {
    let base: Option<Checkpoint> = ctx.saved(NESTED)?;
    let pause_id = |cp: &Checkpoint| format!("{}:{}", ctx.task_id(), cp.id);
    let input = match &base {
        None => GraphInput::Update(input()?),
        Some(cp) => {
            let answers: BTreeMap<String, Value> = cp
                .interrupts()
                .into_iter()
                .filter_map(|i| ctx.0.answers.get(&i.id).map(|a| (i.id, a.clone())))
                .collect();
            if !answers.is_empty() {
                GraphInput::ResumeMany(answers)
            } else {
                GraphInput::Continue
            }
        }
    };
    let cfg = RunConfig {
        thread: ctx.0.thread.clone(),
        principal: ctx.0.principal.clone(),
        metadata: ctx.0.metadata.clone(),
        cancel: ctx.0.cancel.clone(),
        ..RunConfig::default()
    };
    let seq = base.as_ref().map_or(0, |c| c.seq + 1);
    let run = graph
        .run_from(
            input,
            cfg,
            ctx.0.events.nested(ctx.node()),
            Persist::Parent(ctx.clone()),
            base,
            seq,
        )
        .await?;
    match run.status {
        GraphStatus::Completed => Ok(run),
        GraphStatus::Cancelled => Err("the run was cancelled".into()),
        GraphStatus::Interrupted if !run.interrupts.is_empty() => {
            Err(ctx.raise(run.interrupts).into())
        }
        GraphStatus::Interrupted => {
            // a static interrupt in the subgraph: any answer carries on
            let id = ctx
                .saved::<Checkpoint>(NESTED)?
                .as_ref()
                .map(pause_id)
                .unwrap_or_default();
            Err(ctx
                .raise(vec![Interrupt {
                    id,
                    node: ctx.node().into(),
                    payload: serde_json::json!({"kind": "pause", "next": run.next}),
                    rejected: None,
                }])
                .into())
        }
    }
}
