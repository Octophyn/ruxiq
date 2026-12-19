//! Nodes and what they can do besides returning an update.

use std::collections::BTreeMap;
use std::future::Future;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_tools::{CancelToken, Extensions, Principal, RetryPolicy};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use crate::checkpoint::{Checkpoint, Interrupt, Task};
use crate::error::{BoxError, GraphError, NodeResult, Result};
use crate::event::{EventData, Events};
use crate::run::Persist;
use crate::state::{Command, GraphState, IntoCommand};

/// One unit of work in a graph. Async functions are nodes already ([`StateGraph::node`](crate::StateGraph::node));
/// implement this for nodes with their own settings, and add them with [`StateGraph::add_node`](crate::StateGraph::add_node).
///
/// Implementors must guarantee:
/// - the state is only read; changes are returned;
/// - the node may be run again **from the start** after an interrupt, a failure or a crash, so work that must not
///   happen twice goes through [`NodeCtx::once`];
/// - errors from [`NodeCtx::interrupt`] are passed on (`?`), not swallowed;
/// - nothing depends on `run` finishing: it is dropped when the run is cancelled or a sibling fails.
#[async_trait]
pub trait Node<S: GraphState>: Send + Sync {
    /// Runs the node on `state`.
    async fn run(&self, state: Arc<S>, ctx: NodeCtx) -> NodeResult<Command<S>>;
}

#[async_trait]
impl<S: GraphState, N: Node<S> + ?Sized> Node<S> for Arc<N> {
    async fn run(&self, state: Arc<S>, ctx: NodeCtx) -> NodeResult<Command<S>> {
        (**self).run(state, ctx).await
    }
}

/// An async function as a node. Made by [`StateGraph::node`](crate::StateGraph::node).
pub struct FnNode<S, F, R> {
    f: F,
    _types: PhantomData<fn(S) -> R>,
}

impl<S, F, R> FnNode<S, F, R> {
    /// Wraps `f`.
    pub fn new<Fut>(f: F) -> Self
    where
        F: Fn(S, NodeCtx) -> Fut + Send + Sync,
        Fut: Future<Output = NodeResult<R>> + Send,
    {
        Self {
            f,
            _types: PhantomData,
        }
    }
}

#[async_trait]
impl<S, F, Fut, R> Node<S> for FnNode<S, F, R>
where
    S: GraphState,
    F: Fn(S, NodeCtx) -> Fut + Send + Sync,
    Fut: Future<Output = NodeResult<R>> + Send,
    R: IntoCommand<S> + Send + 'static,
{
    async fn run(&self, state: Arc<S>, ctx: NodeCtx) -> NodeResult<Command<S>> {
        (self.f)(Arc::unwrap_or_clone(state), ctx)
            .await
            .map(IntoCommand::into_command)
    }
}

type RetryIf = Arc<dyn Fn(&BoxError) -> bool + Send + Sync>;

/// How a node is run. Set it with [`StateGraph::options`](crate::StateGraph::options).
#[derive(Clone)]
#[non_exhaustive]
pub struct NodeOptions {
    /// Default: no retries.
    pub retry: RetryPolicy,
    pub(crate) retry_if: Option<RetryIf>,
    /// The longest one attempt may take.
    pub timeout: Option<Duration>,
    /// Where commands returned by the node may lead. Only used for drawing the graph.
    pub leads_to: Vec<String>,
}

impl Default for NodeOptions {
    fn default() -> Self {
        Self {
            retry: RetryPolicy::none(),
            retry_if: None,
            timeout: None,
            leads_to: vec![],
        }
    }
}

impl NodeOptions {
    /// No retries, no timeout, no declared targets.
    pub fn new() -> Self {
        Self::default()
    }

    /// Tries a failed node again. Work wrapped in [`NodeCtx::once`] is not repeated.
    pub fn retry(mut self, policy: RetryPolicy) -> Self {
        self.retry = policy;
        self
    }

    /// Which failures are worth another try (default: all).
    pub fn retry_if(mut self, f: impl Fn(&BoxError) -> bool + Send + Sync + 'static) -> Self {
        self.retry_if = Some(Arc::new(f));
        self
    }

    /// Fails an attempt that takes longer than `limit`.
    pub fn timeout(mut self, limit: Duration) -> Self {
        self.timeout = Some(limit);
        self
    }

    /// The nodes this node's commands may go to, for validation and diagrams.
    pub fn leads_to<T: Into<String>>(mut self, nodes: impl IntoIterator<Item = T>) -> Self {
        self.leads_to = nodes.into_iter().map(Into::into).collect();
        self
    }
}

/// The error a node gets from [`NodeCtx::interrupt`] while there is no answer yet. Pass it on with `?`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interrupted;

impl std::fmt::Display for Interrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the run is waiting for an answer")
    }
}

impl std::error::Error for Interrupted {}

/// The step in progress, shared by its nodes so each can record progress durably.
pub(crate) struct StepLog {
    cp: tokio::sync::Mutex<Checkpoint>,
    persist: Persist,
}

impl StepLog {
    pub fn new(cp: Checkpoint, persist: Persist) -> Self {
        Self {
            cp: tokio::sync::Mutex::new(cp),
            persist,
        }
    }

    pub fn durable(&self) -> bool {
        self.persist.durable()
    }

    /// Changes one task, and saves the checkpoint if `save`.
    pub async fn record(&self, task: &str, save: bool, f: impl FnOnce(&mut Task)) -> Result<()> {
        let mut cp = self.cp.lock().await;
        if let Some(t) = cp.tasks.iter_mut().find(|t| t.id == task) {
            f(t);
        }
        if save {
            self.persist.put(&cp).await?;
        }
        Ok(())
    }

    pub async fn snapshot(&self) -> Checkpoint {
        self.cp.lock().await.clone()
    }
}

#[derive(Default)]
struct Progress {
    saved: Map<String, Value>,
    /// Interrupts asked so far in this attempt; they are matched to answers by order.
    asked: usize,
    open: Vec<Interrupt>,
}

pub(crate) struct CtxInner {
    pub node: String,
    pub task: String,
    pub step: u64,
    pub thread: Option<String>,
    pub principal: Option<Principal>,
    pub metadata: Map<String, Value>,
    pub extensions: Extensions,
    pub cancel: CancelToken,
    pub item: Option<Value>,
    pub answers: BTreeMap<String, Value>,
    pub events: Events,
    pub log: Arc<StepLog>,
    #[cfg(feature = "memory")]
    pub memory: Option<Arc<ruxiq_memory::MemoryManager>>,
    progress: Mutex<Progress>,
}

/// What a running node can do besides returning an update: ask a person, report progress, call for work exactly once,
/// and find out who and what it runs for. Cheap to clone.
#[derive(Clone)]
pub struct NodeCtx(pub(crate) Arc<CtxInner>);

impl NodeCtx {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        task: &Task,
        step: u64,
        thread: Option<String>,
        principal: Option<Principal>,
        metadata: Map<String, Value>,
        extensions: Extensions,
        cancel: CancelToken,
        events: Events,
        log: Arc<StepLog>,
        #[cfg(feature = "memory")] memory: Option<Arc<ruxiq_memory::MemoryManager>>,
    ) -> Self {
        Self(Arc::new(CtxInner {
            node: task.node.clone(),
            task: task.id.clone(),
            step,
            thread,
            principal,
            metadata,
            extensions,
            cancel,
            item: task.item.clone(),
            answers: task.answers.clone(),
            events,
            log,
            #[cfg(feature = "memory")]
            memory,
            progress: Mutex::new(Progress {
                saved: task.saved.clone(),
                ..Progress::default()
            }),
        }))
    }

    fn progress(&self) -> std::sync::MutexGuard<'_, Progress> {
        self.0.progress.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn begin_attempt(&self) {
        let mut p = self.progress();
        p.asked = 0;
        p.open.clear();
    }

    pub(crate) fn take_open(&self) -> Vec<Interrupt> {
        std::mem::take(&mut self.progress().open)
    }

    /// Stops the run for these questions (from a subgraph, or asked directly).
    pub(crate) fn raise(&self, interrupts: Vec<Interrupt>) -> Interrupted {
        self.progress().open.extend(interrupts);
        Interrupted
    }

    /// Asks for something from outside and waits, for days if need be: the run stops with this payload and carries on
    /// when it is [resumed](crate::Graph::resume) with an answer.
    ///
    /// The node then runs **again from the start**, and this call returns the answer. So put side effects after the
    /// interrupt, or in [`once`](Self::once), and ask several questions always in the same order.
    /// An answer that is not a valid `T` is refused and the question is asked again, with
    /// [`Interrupt::rejected`] saying why.
    ///
    /// ```
    /// # use ruxiq_graph::{NodeCtx, NodeResult};
    /// # use serde_json::json;
    /// # fn f(ctx: NodeCtx, draft: String) -> NodeResult<bool> {
    /// let approved: bool = ctx.interrupt(json!({"question": "Send the email?", "draft": draft}))?;
    /// # Ok(approved) }
    /// ```
    ///
    /// Needs a checkpoint store and a thread id.
    pub fn interrupt<T: DeserializeOwned>(
        &self,
        payload: impl Into<Value>,
    ) -> std::result::Result<T, Interrupted> {
        let n = {
            let mut p = self.progress();
            p.asked += 1;
            p.asked - 1
        };
        self.ask(&n.to_string(), payload.into(), |a| {
            serde_json::from_value(a).map_err(|e| e.to_string())
        })
    }

    /// [`interrupt`](Self::interrupt) with a name instead of a position, for questions asked in a loop or only
    /// sometimes. Keys are per task and must not be plain numbers.
    pub fn interrupt_keyed<T: DeserializeOwned>(
        &self,
        key: &str,
        payload: impl Into<Value>,
    ) -> std::result::Result<T, Interrupted> {
        self.ask(key, payload.into(), |a| {
            serde_json::from_value(a).map_err(|e| e.to_string())
        })
    }

    pub(crate) fn ask<T>(
        &self,
        key: &str,
        payload: Value,
        parse: impl FnOnce(Value) -> std::result::Result<T, String>,
    ) -> std::result::Result<T, Interrupted> {
        let id = format!("{}:{key}", self.0.task);
        let rejected = match self.0.answers.get(&id).cloned().map(parse) {
            Some(Ok(v)) => return Ok(v),
            Some(Err(e)) => Some(e),
            None => None,
        };
        Err(self.raise(vec![Interrupt {
            id,
            node: self.0.node.clone(),
            payload,
            rejected,
        }]))
    }

    /// Does `work` once, even if the node is run again after an interrupt, a retry or (with a checkpoint store) a
    /// crash: the result is saved under `key` and returned from then on. Failures are not saved. Keys are per task.
    ///
    /// A crash after `work` finished but before its result was saved repeats it, so give external systems an
    /// idempotency key where they take one; [`task_id`](Self::task_id) is a good one.
    pub async fn once<T, Fut>(&self, key: &str, work: Fut) -> NodeResult<T>
    where
        T: Serialize + DeserializeOwned,
        Fut: Future<Output = NodeResult<T>>,
    {
        if let Some(v) = self.saved(key)? {
            return Ok(v);
        }
        let v = work.await?;
        self.save(key, &v).await?;
        Ok(v)
    }

    /// What was saved under `key` by an earlier run of this task.
    pub fn saved<T: DeserializeOwned>(&self, key: &str) -> Result<Option<T>> {
        let v = self.progress().saved.get(key).cloned();
        v.map(serde_json::from_value).transpose().map_err(|e| {
            GraphError::Store(format!("what was saved as `{key}` cannot be read: {e}"))
        })
    }

    /// Saves progress of this task, for when it is run again. It is dropped when the task finishes.
    pub async fn save(&self, key: &str, value: &impl Serialize) -> Result<()> {
        let v = serde_json::to_value(value)
            .map_err(|e| GraphError::Store(format!("cannot save `{key}`: {e}")))?;
        self.progress().saved.insert(key.into(), v);
        // read under the step's lock, so of two concurrent saves the later one has both
        self.0
            .log
            .record(&self.0.task, true, |t| {
                t.saved = self.progress().saved.clone()
            })
            .await
    }

    /// What [`Next::send`](crate::Next::send) passed to this run of the node.
    pub fn item<T: DeserializeOwned>(&self) -> NodeResult<T> {
        let v = self.0.item.clone().ok_or_else(|| {
            format!(
                "`{}` was reached by an edge, not by `Next::send`, so it has no item",
                self.0.node
            )
        })?;
        Ok(serde_json::from_value(v)?)
    }

    /// Sends progress to streams in mode `custom`.
    pub fn emit(&self, data: impl Into<Value>) {
        self.event(EventData::Custom {
            node: self.0.node.clone(),
            data: data.into(),
        });
    }

    /// Sends a piece of text to streams in mode `messages`, for nodes that call a model themselves.
    pub fn emit_text(&self, delta: impl Into<String>) {
        self.event(EventData::Message {
            node: self.0.node.clone(),
            delta: delta.into(),
        });
    }

    pub(crate) fn event(&self, data: EventData) {
        self.0.events.send(self.0.step, data);
    }

    /// The node's name.
    pub fn node(&self) -> &str {
        &self.0.node
    }

    /// Identifies this piece of work: the same when the node is run again for it.
    pub fn task_id(&self) -> &str {
        &self.0.task
    }

    /// The step the node runs in.
    pub fn step(&self) -> u64 {
        self.0.step
    }

    /// The thread, if the run has one.
    pub fn thread_id(&self) -> Option<&str> {
        self.0.thread.as_deref()
    }

    /// Who the run is for, if the caller said.
    pub fn principal(&self) -> Option<&Principal> {
        self.0.principal.as_ref()
    }

    /// The metadata the run was started with.
    pub fn metadata(&self) -> &Map<String, Value> {
        &self.0.metadata
    }

    /// The values the run was started with ([`RunConfig::extension`](crate::RunConfig::extension)), for example a
    /// database pool or a session. Passed on to agents, tools and hooks in the graph; never saved.
    pub fn extensions(&self) -> &Extensions {
        &self.0.extensions
    }

    /// The extension of type `T`, if the run was given one.
    pub fn extension<T: Send + Sync + 'static>(&self) -> Option<&T> {
        self.0.extensions.get::<T>()
    }

    /// Cancelled when the run is. Work awaited in the node is dropped anyway; pass this to work that runs elsewhere.
    pub fn cancel_token(&self) -> &CancelToken {
        &self.0.cancel
    }

    /// The long-term memory given to [`StateGraph::memory`](crate::StateGraph::memory).
    #[cfg(feature = "memory")]
    pub fn memory(&self) -> Option<&Arc<ruxiq_memory::MemoryManager>> {
        self.0.memory.as_ref()
    }

    /// Who to read and write memories as: the run's principal, with the thread as the session.
    #[cfg(feature = "memory")]
    pub fn memory_caller(&self) -> ruxiq_memory::Caller {
        let p = self.0.principal.clone().unwrap_or_default();
        let mut caller = ruxiq_memory::Caller::new(p.tenant.unwrap_or_else(|| "default".into()));
        if let Some(u) = p.subject {
            caller = caller.user(u);
        }
        if let Some(t) = &self.0.thread {
            caller = caller.session(t.clone());
        }
        caller
    }
}

/// How running a node ended.
pub(crate) enum NodeEntryRun<S: GraphState> {
    Done(Command<S>),
    Interrupted(Vec<Interrupt>),
    Failed(BoxError),
}

/// Runs a node with its retries and timeout.
pub(crate) async fn run_node<S: GraphState>(
    entry: crate::graph::NodeEntry<S>,
    state: Arc<S>,
    ctx: NodeCtx,
) -> NodeEntryRun<S> {
    use futures_util::FutureExt;
    use std::panic::AssertUnwindSafe;

    let o = &entry.options;
    let mut attempt = 1;
    loop {
        ctx.begin_attempt();
        let run = AssertUnwindSafe(entry.node.run(state.clone(), ctx.clone())).catch_unwind();
        let result = match o.timeout {
            Some(limit) => match tokio::time::timeout(limit, run).await {
                Ok(r) => r,
                Err(_) => Ok(Err(format!("it took longer than {limit:?}").into())),
            },
            None => run.await,
        };
        let result = result.unwrap_or_else(|p| {
            let what = p
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            Err(format!("it panicked: {what}").into())
        });
        let open = ctx.take_open();
        if !open.is_empty() {
            return NodeEntryRun::Interrupted(open);
        }
        let error = match result {
            Ok(command) => return NodeEntryRun::Done(command),
            Err(e) => e,
        };
        let again = attempt < o.retry.max_attempts
            && o.retry_if.as_ref().is_none_or(|f| f(&error))
            && !ctx.0.cancel.is_cancelled();
        if !again {
            return NodeEntryRun::Failed(error);
        }
        ctx.event(EventData::TaskRetried {
            node: ctx.0.node.clone(),
            attempt,
            error: error.to_string(),
        });
        tracing::debug!(node = %ctx.0.node, attempt, error = %error, "node failed, trying again");
        tokio::time::sleep(o.retry.delay(attempt)).await;
        attempt += 1;
    }
}
