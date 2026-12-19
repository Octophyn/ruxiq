use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures_util::future::BoxFuture;
use futures_util::stream::{FuturesUnordered, StreamExt};
use ruxiq_tools::{CancelToken, RetryPolicy};
use serde_json::{Value, json};

use crate::error::{Result, WorkflowError};
use crate::node::{Kind, LoopStep, Node, TriggerRule};
use crate::state::{Ctx, NodeState, NodeStatus, WorkflowState, WorkflowStatus};
use crate::store::StateStore;
use crate::workflow::Workflow;

/// Cancel and pause switches for a run. Clones share state.
#[derive(Clone, Default)]
pub struct WorkflowControl {
    cancel: CancelToken,
    paused: Arc<AtomicBool>,
}

impl WorkflowControl {
    /// A control that is neither paused nor cancelled.
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn from_token(cancel: CancelToken) -> Self {
        Self {
            cancel,
            paused: Arc::default(),
        }
    }

    /// Abandons running nodes; they run again on resume.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Lets running nodes finish, starts no new ones, and stops with `Paused`.
    pub fn pause(&self) {
        self.paused.store(true, Ordering::SeqCst);
    }

    /// Clears a pause request.
    pub fn unpause(&self) {
        self.paused.store(false, Ordering::SeqCst);
    }

    /// Whether [`cancel`](Self::cancel) was called.
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }
}

/// Progress, for logs and UIs.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum WorkflowEvent {
    /// A node began.
    NodeStarted {
        /// The run.
        run_id: String,
        /// The node's id.
        node: String,
    },
    /// A node ended.
    NodeFinished {
        /// The run.
        run_id: String,
        /// The node's id.
        node: String,
        /// How it ended.
        status: NodeStatus,
        /// How long it took.
        duration_ms: u64,
    },
    /// The run stopped.
    Finished {
        /// The run.
        run_id: String,
        /// How it stopped.
        status: WorkflowStatus,
    },
}

/// A person's answer to an approval node.
#[derive(Debug, Clone)]
pub enum ApprovalDecision {
    /// Carry on.
    Approve {
        /// An optional remark, kept with the node's output.
        note: Option<String>,
    },
    /// Fail the node.
    Reject {
        /// Why; becomes the node's error.
        reason: String,
    },
}

enum Outcome {
    Ok(Value),
    Err(String),
    Cancelled,
}

struct Finished {
    outcome: Outcome,
    attempts: u32,
    duration_ms: u64,
}

type Observer = Arc<dyn Fn(&WorkflowEvent) + Send + Sync>;

/// Runs workflows.
#[derive(Clone, Default)]
pub struct Engine {
    store: Option<Arc<dyn StateStore>>,
    observer: Option<Observer>,
}

static RUN_SEQ: AtomicU64 = AtomicU64::new(0);

fn new_run_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("wf_{nanos:x}_{}", RUN_SEQ.fetch_add(1, Ordering::Relaxed))
}

/// Retries and times an operation; returns early if cancelled.
async fn attempts<T>(
    retry: &RetryPolicy,
    timeout: Option<Duration>,
    cancel: &CancelToken,
    mut op: impl FnMut() -> BoxFuture<'static, std::result::Result<T, String>>,
) -> (std::result::Result<T, Option<String>>, u32) {
    let max = retry.max_attempts.max(1);
    for attempt in 1..=max {
        let fut = op();
        let result = tokio::select! {
            biased;
            _ = cancel.cancelled() => return (Err(None), attempt),
            r = async {
                match timeout {
                    Some(t) => tokio::time::timeout(t, fut).await.unwrap_or_else(|_| Err(format!("timed out after {t:?}"))),
                    None => fut.await,
                }
            } => r,
        };
        match result {
            Ok(v) => return (Ok(v), attempt),
            Err(e) if attempt >= max => return (Err(Some(e)), attempt),
            Err(_) => {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return (Err(None), attempt),
                    _ = tokio::time::sleep(retry.delay(attempt)) => {}
                }
            }
        }
    }
    unreachable!("the loop returns on its last attempt")
}

fn run_node(node: &Node, ctx: Ctx) -> BoxFuture<'static, Finished> {
    let (retry, timeout) = (node.retry.clone(), node.timeout);
    let kind = match &node.kind {
        Kind::Task(f) => Kind::Task(f.clone()),
        Kind::Map {
            items,
            body,
            concurrency,
        } => Kind::Map {
            items: items.clone(),
            body: body.clone(),
            concurrency: *concurrency,
        },
        Kind::Loop {
            max_iterations,
            body,
        } => Kind::Loop {
            max_iterations: *max_iterations,
            body: body.clone(),
        },
        Kind::Approval(p) => Kind::Approval(p.clone()),
    };
    Box::pin(async move {
        let started = Instant::now();
        let cancel = ctx.cancel.clone();
        let done = |outcome, attempts| Finished {
            outcome,
            attempts,
            duration_ms: started.elapsed().as_millis() as u64,
        };
        let as_outcome = |r: std::result::Result<Value, Option<String>>| match r {
            Ok(v) => Outcome::Ok(v),
            Err(Some(e)) => Outcome::Err(e),
            Err(None) => Outcome::Cancelled,
        };
        match kind {
            Kind::Approval(_) => done(Outcome::Err("approval nodes are not executed".into()), 0),
            Kind::Task(f) => {
                let (r, n) = attempts(&retry, timeout, &cancel, || f(ctx.clone())).await;
                done(as_outcome(r), n)
            }
            Kind::Map {
                items,
                body,
                concurrency,
            } => {
                let items = match items(&ctx) {
                    Ok(i) => i,
                    Err(e) => return done(Outcome::Err(e), 1),
                };
                let results: Vec<(std::result::Result<Value, Option<String>>, u32)> =
                    futures_util::stream::iter(items)
                        .map(|item| {
                            let (body, ctx, retry, cancel) =
                                (body.clone(), ctx.clone(), retry.clone(), cancel.clone());
                            async move {
                                attempts(&retry, timeout, &cancel, || {
                                    body(ctx.clone(), item.clone())
                                })
                                .await
                            }
                        })
                        .buffered(concurrency)
                        .collect()
                        .await;
                let n = results.iter().map(|(_, n)| *n).max().unwrap_or(0);
                let mut out = Vec::with_capacity(results.len());
                for (i, (r, _)) in results.into_iter().enumerate() {
                    match r {
                        Ok(v) => out.push(v),
                        Err(None) => return done(Outcome::Cancelled, n),
                        Err(Some(e)) => return done(Outcome::Err(format!("item {i}: {e}")), n),
                    }
                }
                done(Outcome::Ok(Value::Array(out)), n)
            }
            Kind::Loop {
                max_iterations,
                body,
            } => {
                let mut prev: Option<Value> = None;
                let mut total = 0;
                for i in 0..max_iterations {
                    let p = prev.clone();
                    let (r, n) =
                        attempts(&retry, timeout, &cancel, || body(ctx.clone(), i, p.clone()))
                            .await;
                    total += n;
                    match r {
                        Ok(LoopStep::Done(v)) => return done(Outcome::Ok(v), total),
                        Ok(LoopStep::Continue(v)) => prev = Some(v),
                        Err(None) => return done(Outcome::Cancelled, total),
                        Err(Some(e)) => {
                            return done(Outcome::Err(format!("iteration {i}: {e}")), total);
                        }
                    }
                }
                done(
                    Outcome::Err(format!("did not finish within {max_iterations} iterations")),
                    total,
                )
            }
        }
    })
}

enum Decision {
    Run,
    Skip(String),
}

fn decide(node: &Node, state: &WorkflowState, ctx: &dyn Fn() -> Ctx) -> Decision {
    let ok = |d: &String| state.nodes[d].status.succeeded();
    let go = match node.trigger {
        TriggerRule::AllSuccess => node.deps.iter().all(ok),
        TriggerRule::AnySuccess => node.deps.is_empty() || node.deps.iter().any(ok),
        TriggerRule::AllDone => true,
    };
    if !go {
        return Decision::Skip(match node.trigger {
            TriggerRule::AnySuccess => "no dependency succeeded".into(),
            _ => "a dependency did not succeed".into(),
        });
    }
    if let Some(when) = &node.when
        && !when(&ctx())
    {
        return Decision::Skip("its condition was false".into());
    }
    Decision::Run
}

impl Engine {
    /// An engine that keeps no state and reports to no one.
    pub fn new() -> Self {
        Self::default()
    }

    /// Saves the run after every node finishes.
    pub fn store(mut self, store: Arc<dyn StateStore>) -> Self {
        self.store = Some(store);
        self
    }

    /// Calls `f` with every [`WorkflowEvent`].
    pub fn observer(mut self, f: impl Fn(&WorkflowEvent) + Send + Sync + 'static) -> Self {
        self.observer = Some(Arc::new(f));
        self
    }

    fn emit(&self, e: WorkflowEvent) {
        if let Some(o) = &self.observer {
            o(&e);
        }
    }

    /// Saves the run. A failure is returned so the run can stop: carrying on would do work
    /// that a crash would then repeat, since nothing records it.
    async fn checkpoint(&self, state: &WorkflowState) -> std::result::Result<(), String> {
        if let Some(s) = &self.store
            && let Err(e) = s.save(state).await
        {
            tracing::error!(run_id = %state.run_id, error = %e, "could not save the workflow run");
            return Err(e.to_string());
        }
        Ok(())
    }

    /// Runs `wf` with `inputs` until it finishes, waits for approval, or fails.
    pub async fn run(&self, wf: &Workflow, inputs: Value) -> Result<WorkflowState> {
        self.run_with(wf, inputs, WorkflowControl::new()).await
    }

    /// Like [`run`](Self::run), with switches to pause or cancel it.
    pub async fn run_with(
        &self,
        wf: &Workflow,
        inputs: Value,
        control: WorkflowControl,
    ) -> Result<WorkflowState> {
        wf.validate()?;
        self.drive(wf, wf.fresh_state(new_run_id(), inputs), control)
            .await
    }

    /// Carries on a paused, cancelled, waiting or crashed run. Nodes that were running when it
    /// stopped run again, so side effects should be idempotent.
    pub async fn resume(
        &self,
        wf: &Workflow,
        state: WorkflowState,
        control: WorkflowControl,
    ) -> Result<WorkflowState> {
        wf.validate()?;
        if state.workflow != wf.name {
            return Err(WorkflowError::State(format!(
                "this run belongs to `{}`, not `{}`",
                state.workflow, wf.name
            )));
        }
        if state.status == WorkflowStatus::Completed {
            return Err(WorkflowError::State("the run is already complete".into()));
        }
        // a definition changed under a run must not silently drop work the run still owes
        let defined: BTreeSet<&str> = wf.node_ids().into_iter().collect();
        let orphaned: Vec<&str> = state
            .nodes
            .iter()
            .filter(|(id, n)| {
                !defined.contains(id.as_str())
                    && !matches!(n.status, NodeStatus::Succeeded | NodeStatus::Skipped { .. })
            })
            .map(|(id, _)| id.as_str())
            .collect();
        if !orphaned.is_empty() {
            return Err(WorkflowError::State(format!(
                "the workflow no longer defines unfinished node(s) {}; resume with the definition the run started with",
                orphaned.join(", ")
            )));
        }
        self.drive(wf, state, control).await
    }

    /// Makes failed nodes pending again, so `resume` retries them.
    pub fn retry_failed(&self, state: &mut WorkflowState) {
        for n in state.nodes.values_mut() {
            if matches!(n.status, NodeStatus::Failed { .. }) {
                *n = NodeState::pending();
            }
        }
        state.status = WorkflowStatus::Paused;
    }

    /// Answers an approval node. Call [`resume`](Self::resume) afterwards.
    pub async fn resolve_approval(
        &self,
        state: &mut WorkflowState,
        node: &str,
        decision: ApprovalDecision,
    ) -> Result<()> {
        let Some(n) = state.nodes.get_mut(node) else {
            return Err(WorkflowError::State(format!("there is no node `{node}`")));
        };
        if !matches!(n.status, NodeStatus::WaitingApproval { .. }) {
            return Err(WorkflowError::State(format!(
                "node `{node}` is not waiting for approval"
            )));
        }
        match decision {
            ApprovalDecision::Approve { note } => {
                n.status = NodeStatus::Succeeded;
                n.output = Some(json!({"approved": true, "note": note}));
                state.completion_order.push(node.to_string());
            }
            ApprovalDecision::Reject { reason } => {
                n.status = NodeStatus::Failed {
                    error: format!("rejected: {reason}"),
                }
            }
        }
        // the decision is in `state` either way; a failed save is reported so it can be saved again
        self.checkpoint(state)
            .await
            .map_err(|e| WorkflowError::Store(format!("the decision could not be saved: {e}")))
    }

    fn ctx(state: &WorkflowState, cancel: &CancelToken) -> Ctx {
        Ctx {
            run_id: state.run_id.clone(),
            inputs: state.inputs.clone(),
            cancel: cancel.clone(),
            outputs: Arc::new(state.outputs()),
        }
    }

    async fn drive(
        &self,
        wf: &Workflow,
        mut state: WorkflowState,
        control: WorkflowControl,
    ) -> Result<WorkflowState> {
        // a definition may have grown since the state was saved; interrupted nodes start over
        for n in &wf.nodes {
            state
                .nodes
                .entry(n.id.clone())
                .or_insert_with(NodeState::pending);
        }
        for n in state.nodes.values_mut() {
            if n.status == NodeStatus::Running {
                *n = NodeState::pending();
            }
        }
        state.status = WorkflowStatus::Running;

        tracing::info!(workflow = %wf.name, run_id = %state.run_id, "workflow run started");
        let mut running: FuturesUnordered<BoxFuture<'static, (String, Finished)>> =
            FuturesUnordered::new();
        let mut in_flight: BTreeSet<String> = BTreeSet::new();
        // set when progress could not be saved: nothing new starts after that
        let mut unsaved: Option<String> = None;

        loop {
            // the first failure nobody allowed stops the run
            let failure = wf
                .nodes
                .iter()
                .find_map(|n| match &state.nodes[&n.id].status {
                    NodeStatus::Failed { error } if !n.allow_failure => {
                        Some((n.id.clone(), error.clone()))
                    }
                    _ => None,
                });

            // skip whatever cannot run, until nothing changes; what is left ready can start
            let mut ready: Vec<String> = vec![];
            loop {
                ready.clear();
                let mut changed = false;
                if failure.is_none() {
                    for node in &wf.nodes {
                        if state.nodes[&node.id].status != NodeStatus::Pending
                            || in_flight.contains(&node.id)
                        {
                            continue;
                        }
                        if !node.deps.iter().all(|d| state.nodes[d].status.is_done()) {
                            continue;
                        }
                        let ctx = || Self::ctx(&state, &control.cancel);
                        match decide(node, &state, &ctx) {
                            Decision::Run => ready.push(node.id.clone()),
                            Decision::Skip(reason) => {
                                let ns = state.nodes.get_mut(&node.id).expect("indexed");
                                ns.status = NodeStatus::Skipped { reason };
                                self.emit(WorkflowEvent::NodeFinished {
                                    run_id: state.run_id.clone(),
                                    node: node.id.clone(),
                                    status: ns.status.clone(),
                                    duration_ms: 0,
                                });
                                changed = true;
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }

            let stopping = failure.is_some()
                || unsaved.is_some()
                || control.cancel.is_cancelled()
                || control.paused.load(Ordering::SeqCst);
            if !stopping {
                for id in ready {
                    if running.len() >= wf.max_parallel {
                        break;
                    }
                    let node = wf.find(&id).expect("ready nodes exist");
                    if let Kind::Approval(prompt) = &node.kind {
                        let p = prompt(&Self::ctx(&state, &control.cancel));
                        state.nodes.get_mut(&id).expect("indexed").status =
                            NodeStatus::WaitingApproval { prompt: p };
                        if let Err(e) = self.checkpoint(&state).await {
                            unsaved = Some(e);
                            break;
                        }
                        continue;
                    }
                    state.nodes.get_mut(&id).expect("indexed").status = NodeStatus::Running;
                    in_flight.insert(id.clone());
                    self.emit(WorkflowEvent::NodeStarted {
                        run_id: state.run_id.clone(),
                        node: id.clone(),
                    });
                    let fut = run_node(node, Self::ctx(&state, &control.cancel));
                    running.push(Box::pin(async move { (id, fut.await) }));
                }
            }

            if running.is_empty() {
                let all_done = state.nodes.values().all(|n| n.status.is_done());
                state.status = if let Some((node, error)) = failure {
                    WorkflowStatus::Failed { node, error }
                } else if let Some(e) = unsaved.take() {
                    WorkflowStatus::Failed {
                        node: String::new(),
                        error: format!(
                            "progress could not be saved ({e}); stopped so no more work runs unrecorded — fix the store and resume"
                        ),
                    }
                } else if control.cancel.is_cancelled() {
                    WorkflowStatus::Cancelled
                } else if all_done {
                    WorkflowStatus::Completed
                } else if control.paused.load(Ordering::SeqCst) {
                    WorkflowStatus::Paused
                } else if state
                    .nodes
                    .values()
                    .any(|n| matches!(n.status, NodeStatus::WaitingApproval { .. }))
                {
                    WorkflowStatus::WaitingApproval
                } else {
                    WorkflowStatus::Failed {
                        node: String::new(),
                        error: "the workflow stalled with nodes that can never run".into(),
                    }
                };
                break;
            }

            let Some((id, fin)) = running.next().await else {
                continue;
            };
            in_flight.remove(&id);
            let ns = state.nodes.get_mut(&id).expect("indexed");
            ns.attempts = fin.attempts;
            ns.duration_ms = fin.duration_ms;
            match fin.outcome {
                Outcome::Ok(v) => {
                    ns.status = NodeStatus::Succeeded;
                    ns.output = Some(v);
                    state.completion_order.push(id.clone());
                }
                Outcome::Err(error) => ns.status = NodeStatus::Failed { error },
                Outcome::Cancelled => *ns = NodeState::pending(),
            }
            if !matches!(state.nodes[&id].status, NodeStatus::Pending) {
                self.emit(WorkflowEvent::NodeFinished {
                    run_id: state.run_id.clone(),
                    node: id.clone(),
                    status: state.nodes[&id].status.clone(),
                    duration_ms: fin.duration_ms,
                });
            }
            if let Err(e) = self.checkpoint(&state).await {
                unsaved.get_or_insert(e);
            }
        }

        if matches!(state.status, WorkflowStatus::Failed { .. }) && wf.compensate_on_failure {
            self.compensate(wf, &mut state).await;
        }
        self.emit(WorkflowEvent::Finished {
            run_id: state.run_id.clone(),
            status: state.status.clone(),
        });
        // already reported above if the store is failing; the state is returned either way
        let _ = self.checkpoint(&state).await;
        Ok(state)
    }

    /// Undoes finished work, newest first. A failing compensation is logged and the rest still run.
    async fn compensate(&self, wf: &Workflow, state: &mut WorkflowState) {
        let ctx = Self::ctx(state, &CancelToken::new());
        for id in state.completion_order.clone().into_iter().rev() {
            let Some(comp) = wf.find(&id).and_then(|n| n.compensate.clone()) else {
                continue;
            };
            let output = state.nodes[&id].output.clone().unwrap_or(Value::Null);
            match comp(ctx.clone(), output).await {
                Ok(()) => state.compensated.push(id),
                Err(e) => tracing::error!(node = %id, error = %e, "compensation failed"),
            }
        }
    }
}
