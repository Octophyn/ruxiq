use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ruxiq_agent::{Agent, RunControl, RunOptions, RunStatus};
use ruxiq_tools::Principal;
use serde::Serialize;
use tokio::sync::{Notify, broadcast};
use tokio::task::JoinHandle;

use crate::clock::{Clock, SystemClock, ms};
use crate::error::{QueueError, Result};
use crate::job::*;
use crate::store::JobStore;

/// How long to wait before attempt `n + 1`: `base × factor^(n-1)`, capped.
#[derive(Debug, Clone)]
pub struct Backoff {
    /// Wait before the second attempt (default 1 s).
    pub base: Duration,
    /// Growth per attempt (default 2).
    pub factor: f64,
    /// Longest wait (default 300 s).
    pub max: Duration,
}

impl Default for Backoff {
    fn default() -> Self {
        Self {
            base: Duration::from_secs(1),
            factor: 2.0,
            max: Duration::from_secs(300),
        }
    }
}

impl Backoff {
    /// The wait after `failed_attempts` failures.
    pub fn delay(&self, failed_attempts: u32) -> Duration {
        let d =
            self.base.as_secs_f64() * self.factor.powi(failed_attempts.saturating_sub(1) as i32);
        Duration::from_secs_f64(d.min(self.max.as_secs_f64()))
    }
}

/// What happened to a job.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum EventKind {
    /// A worker started an attempt.
    Started {
        /// Which attempt, from 1.
        attempt: u32,
    },
    /// It completed.
    Completed,
    /// An attempt failed and the job will run again.
    Retrying {
        /// When, in milliseconds since the Unix epoch.
        at_ms: u64,
        /// Why the attempt failed.
        error: String,
    },
    /// It ran out of attempts.
    Dead {
        /// The last error.
        error: String,
    },
    /// It was cancelled.
    Cancelled,
    /// Given back unfinished because the pool is shutting down.
    Released,
    /// The fallback agent answered instead.
    FallbackUsed {
        /// The fallback agent's name.
        fallback: String,
    },
}

/// A job event, broadcast to [`WorkerPool::subscribe`] receivers.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct JobEvent {
    /// The job.
    pub job_id: String,
    /// Its agent.
    pub agent: String,
    /// What happened.
    #[serde(flatten)]
    pub kind: EventKind,
}

/// Counters since the pool started.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct PoolStats {
    /// Attempts started.
    pub started: u64,
    /// Jobs completed.
    pub completed: u64,
    /// Failed attempts that will run again.
    pub retried: u64,
    /// Jobs that ran out of attempts.
    pub dead: u64,
    /// Jobs cancelled while running.
    pub cancelled: u64,
    /// Jobs given back at shutdown.
    pub released: u64,
    /// Jobs answered by a fallback agent.
    pub fallbacks: u64,
    /// Jobs running now.
    pub running_now: usize,
}

/// What a shutdown did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShutdownReport {
    /// Jobs that were running and finished within the grace period.
    pub finished: usize,
    /// Jobs still running at the end of the grace period, stopped and given back to the queue.
    pub released: usize,
}

struct Bucket {
    tokens: f64,
    last_ms: u64,
    per_sec: f64,
    burst: f64,
}

impl Bucket {
    fn refill(&mut self, now: u64) {
        self.tokens = (self.tokens
            + now.saturating_sub(self.last_ms) as f64 / 1000.0 * self.per_sec)
            .min(self.burst);
        self.last_ms = now;
    }
}

#[derive(Default)]
struct Breaker {
    fails: u32,
    open_until: u64,
}

struct RunningJob {
    control: RunControl,
    tenant: Option<String>,
    user_cancelled: Arc<AtomicBool>,
}

#[derive(Default)]
struct State {
    running: HashMap<String, RunningJob>,
    buckets: HashMap<String, Bucket>,
    breakers: HashMap<String, Breaker>,
}

struct Config {
    workers: usize,
    poll: Duration,
    lease: Duration,
    backoff: Backoff,
    per_tenant: Option<usize>,
    breaker_threshold: u32,
    breaker_cooldown: Duration,
    default_timeout: Option<Duration>,
}

type DeadHandler = Arc<dyn Fn(&Job) + Send + Sync>;

struct Shared {
    store: Arc<dyn JobStore>,
    clock: Arc<dyn Clock>,
    agents: BTreeMap<String, Arc<Agent>>,
    fallbacks: HashMap<String, String>,
    cfg: Config,
    on_dead: Option<DeadHandler>,
    state: Mutex<State>,
    notify: Notify,
    paused: AtomicBool,
    stopping: AtomicBool,
    events: broadcast::Sender<JobEvent>,
    started: AtomicU64,
    completed: AtomicU64,
    retried: AtomicU64,
    dead: AtomicU64,
    cancelled: AtomicU64,
    released: AtomicU64,
    fallbacks_used: AtomicU64,
}

/// Configures a [`WorkerPool`].
pub struct PoolBuilder {
    store: Arc<dyn JobStore>,
    clock: Arc<dyn Clock>,
    agents: BTreeMap<String, Arc<Agent>>,
    fallbacks: HashMap<String, String>,
    rates: HashMap<String, (f64, u32)>,
    cfg: Config,
    on_dead: Option<DeadHandler>,
}

impl PoolBuilder {
    /// An agent jobs can name.
    pub fn agent(mut self, name: impl Into<String>, agent: Arc<Agent>) -> Self {
        self.agents.insert(name.into(), agent);
        self
    }

    /// When jobs for `primary` run out of attempts, try once with `fallback` (a simpler or cheaper agent) before giving up.
    pub fn fallback(mut self, primary: impl Into<String>, fallback: impl Into<String>) -> Self {
        self.fallbacks.insert(primary.into(), fallback.into());
        self
    }

    /// Jobs running at once (default 4).
    pub fn workers(mut self, n: usize) -> Self {
        self.cfg.workers = n.max(1);
        self
    }

    /// How often idle workers look for work, besides being woken by new jobs (default 200 ms).
    pub fn poll_interval(mut self, d: Duration) -> Self {
        self.cfg.poll = d;
        self
    }

    /// How long a worker may go without renewing before others take its job (default 30 s; renewed every third of it).
    pub fn lease(mut self, d: Duration) -> Self {
        self.cfg.lease = d;
        self
    }

    /// How long to wait between attempts.
    pub fn backoff(mut self, b: Backoff) -> Self {
        self.cfg.backoff = b;
        self
    }

    /// At most this many jobs of one tenant run at once, so one customer cannot take every worker.
    pub fn per_tenant_limit(mut self, n: usize) -> Self {
        self.cfg.per_tenant = Some(n.max(1));
        self
    }

    /// At most `per_second` job starts per second for an agent, with bursts up to `burst` (protects a model or tool quota).
    pub fn rate_limit(mut self, agent: impl Into<String>, per_second: f64, burst: u32) -> Self {
        self.rates.insert(agent.into(), (per_second, burst.max(1)));
        self
    }

    /// After `threshold` failures in a row, an agent's jobs wait `cooldown` before the next try. They stay queued and do not
    /// use up attempts, so an outage at the model provider does not turn every job into a dead one.
    pub fn circuit_breaker(mut self, threshold: u32, cooldown: Duration) -> Self {
        self.cfg.breaker_threshold = threshold.max(1);
        self.cfg.breaker_cooldown = cooldown;
        self
    }

    /// Stop any job running longer than this (a job's own `timeout_secs` wins).
    pub fn default_timeout(mut self, d: Duration) -> Self {
        self.cfg.default_timeout = Some(d);
        self
    }

    /// Called for every job that ends up dead, to alert someone or file it away.
    pub fn on_dead(mut self, f: impl Fn(&Job) + Send + Sync + 'static) -> Self {
        self.on_dead = Some(Arc::new(f));
        self
    }

    /// Replaces the wall clock (tests use a clock that follows Tokio's paused time).
    pub fn clock(mut self, c: Arc<dyn Clock>) -> Self {
        self.clock = c;
        self
    }

    /// Starts the workers. Must be called inside a Tokio runtime.
    pub fn start(self) -> Result<WorkerPool> {
        if self.agents.is_empty() {
            return Err(QueueError::Setup("add at least one agent".into()));
        }
        for (p, f) in &self.fallbacks {
            if !self.agents.contains_key(p) || !self.agents.contains_key(f) {
                return Err(QueueError::Setup(format!(
                    "fallback `{p}` -> `{f}` names an agent that was not added"
                )));
            }
        }
        let now = self.clock.now_ms();
        let buckets = self
            .rates
            .into_iter()
            .map(|(a, (r, b))| {
                (
                    a,
                    Bucket {
                        tokens: b as f64,
                        last_ms: now,
                        per_sec: r,
                        burst: b as f64,
                    },
                )
            })
            .collect();
        let (events, _) = broadcast::channel(1024);
        let workers = self.cfg.workers;
        let shared = Arc::new(Shared {
            store: self.store,
            clock: self.clock,
            agents: self.agents,
            fallbacks: self.fallbacks,
            cfg: self.cfg,
            on_dead: self.on_dead,
            state: Mutex::new(State {
                buckets,
                ..State::default()
            }),
            notify: Notify::new(),
            paused: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            events,
            started: 0.into(),
            completed: 0.into(),
            retried: 0.into(),
            dead: 0.into(),
            cancelled: 0.into(),
            released: 0.into(),
            fallbacks_used: 0.into(),
        });
        let handles = (0..workers)
            .map(|i| {
                tokio::spawn(
                    shared
                        .clone()
                        .worker_loop(format!("worker-{}-{i}", std::process::id())),
                )
            })
            .collect();
        Ok(WorkerPool {
            shared,
            handles: Arc::new(Mutex::new(handles)),
        })
    }
}

/// Runs queued jobs on a set of agents: several at once, with leases that survive crashes, retries with backoff,
/// per-tenant and per-agent limits, a circuit breaker per agent, fallbacks, and a clean shutdown.
#[derive(Clone)]
pub struct WorkerPool {
    shared: Arc<Shared>,
    handles: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl WorkerPool {
    /// Starts configuring a pool that takes jobs from `store`.
    pub fn builder(store: Arc<dyn JobStore>) -> PoolBuilder {
        PoolBuilder {
            store,
            clock: Arc::new(SystemClock),
            agents: BTreeMap::new(),
            fallbacks: HashMap::new(),
            rates: HashMap::new(),
            cfg: Config {
                workers: 4,
                poll: Duration::from_millis(200),
                lease: Duration::from_secs(30),
                backoff: Backoff::default(),
                per_tenant: None,
                breaker_threshold: 5,
                breaker_cooldown: Duration::from_secs(30),
                default_timeout: None,
            },
            on_dead: None,
        }
    }

    /// The job store.
    pub fn store(&self) -> Arc<dyn JobStore> {
        self.shared.store.clone()
    }

    /// Now, by the pool's clock.
    pub fn now_ms(&self) -> u64 {
        self.shared.clock.now_ms()
    }

    /// Adds a job; with an idempotency key already used, returns the existing job.
    pub async fn enqueue(&self, new: NewJob) -> Result<Job> {
        if !self.shared.agents.contains_key(&new.agent) {
            return Err(QueueError::Setup(format!(
                "this pool has no agent `{}`; it runs: {}",
                new.agent,
                self.shared
                    .agents
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        let job = self.shared.store.enqueue(new, self.now_ms()).await?;
        self.shared.notify.notify_one();
        Ok(job)
    }

    /// The job `id`.
    pub async fn get(&self, id: &str) -> Result<Option<Job>> {
        self.shared.store.get(id).await
    }

    /// Waits for a job to finish (completed, dead or cancelled).
    pub async fn wait(&self, id: &str, timeout: Duration) -> Result<Job> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let job = self
                .get(id)
                .await?
                .ok_or_else(|| QueueError::NotFound(id.to_string()))?;
            if job.status.is_finished() {
                return Ok(job);
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(QueueError::Timeout);
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    /// Cancels a queued job at once, or stops a running one at its next heartbeat. `false` if there was nothing to cancel.
    pub async fn cancel(&self, id: &str) -> Result<bool> {
        let done = self.shared.store.cancel(id, self.now_ms()).await?;
        // a job running in this pool can be stopped without waiting for the heartbeat
        if let Some(r) = self
            .shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .running
            .get(id)
        {
            r.user_cancelled.store(true, Ordering::SeqCst);
            r.control.cancel();
        }
        Ok(done)
    }

    /// Receives every job event from now on.
    pub fn subscribe(&self) -> broadcast::Receiver<JobEvent> {
        self.shared.events.subscribe()
    }

    /// The pool's counters.
    pub fn stats(&self) -> PoolStats {
        let s = &self.shared;
        PoolStats {
            started: s.started.load(Ordering::Relaxed),
            completed: s.completed.load(Ordering::Relaxed),
            retried: s.retried.load(Ordering::Relaxed),
            dead: s.dead.load(Ordering::Relaxed),
            cancelled: s.cancelled.load(Ordering::Relaxed),
            released: s.released.load(Ordering::Relaxed),
            fallbacks: s.fallbacks_used.load(Ordering::Relaxed),
            running_now: s
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .running
                .len(),
        }
    }

    /// Stops taking new jobs (running ones carry on). Use it to drain a pool or to degrade on purpose.
    pub fn pause(&self) {
        self.shared.paused.store(true, Ordering::SeqCst);
    }

    /// Takes jobs again after [`pause`](Self::pause).
    pub fn resume(&self) {
        self.shared.paused.store(false, Ordering::SeqCst);
        self.shared.notify.notify_waiters();
    }

    /// Whether the pool is paused.
    pub fn is_paused(&self) -> bool {
        self.shared.paused.load(Ordering::SeqCst)
    }

    /// Stops taking jobs, lets running ones finish for up to `grace`, then stops the rest and gives them back to the
    /// queue (without using up an attempt) so another worker, or the next start, picks them up.
    pub async fn shutdown(&self, grace: Duration) -> ShutdownReport {
        let s = &self.shared;
        s.stopping.store(true, Ordering::SeqCst);
        s.notify.notify_waiters();
        let in_flight = s
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .running
            .len();
        let deadline = tokio::time::Instant::now() + grace;
        while !s
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .running
            .is_empty()
            && tokio::time::Instant::now() < deadline
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let stragglers: Vec<RunControl> = s
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .running
            .values()
            .map(|r| r.control.clone())
            .collect();
        let released = stragglers.len();
        for c in stragglers {
            c.cancel();
        }
        let handles: Vec<_> =
            std::mem::take(&mut *self.handles.lock().unwrap_or_else(|e| e.into_inner()));
        for h in handles {
            let _ = h.await;
        }
        ShutdownReport {
            finished: in_flight.saturating_sub(released),
            released,
        }
    }
}

enum Outcome {
    Done(Box<ruxiq_agent::RunReport>),
    /// `retryable` is false when trying again cannot help (needs a person, hit a limit).
    Failed {
        reason: String,
        retryable: bool,
    },
    Cancelled,
}

impl Shared {
    fn emit(&self, job: &Job, kind: EventKind) {
        let _ = self.events.send(JobEvent {
            job_id: job.id.clone(),
            agent: job.agent.clone(),
            kind,
        });
    }

    /// Whether a job may start now, judged against the limits. It does not use up any allowance.
    fn eligible(&self, job: &Job, now: u64) -> bool {
        if !self.agents.contains_key(&job.agent) {
            return false;
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st
            .breakers
            .get(&job.agent)
            .is_some_and(|b| b.open_until > now)
        {
            return false;
        }
        if let (Some(cap), Some(t)) = (self.cfg.per_tenant, &job.tenant)
            && st
                .running
                .values()
                .filter(|r| r.tenant.as_ref() == Some(t))
                .count()
                >= cap
        {
            return false;
        }
        if let Some(b) = st.buckets.get(&job.agent) {
            // look at the bucket as it would be refilled, without touching it
            let tokens =
                (b.tokens + now.saturating_sub(b.last_ms) as f64 / 1000.0 * b.per_sec).min(b.burst);
            if tokens < 1.0 {
                return false;
            }
        }
        true
    }

    async fn worker_loop(self: Arc<Self>, name: String) {
        loop {
            if self.stopping.load(Ordering::SeqCst) {
                return;
            }
            if self.paused.load(Ordering::SeqCst) {
                self.idle().await;
                continue;
            }
            let now = self.clock.now_ms();
            let me = self.clone();
            let eligible: crate::store::Eligible = Arc::new(move |j: &Job| me.eligible(j, now));
            match self
                .store
                .claim(&name, now, ms(self.cfg.lease), eligible)
                .await
            {
                Ok(Some(job)) => self.run_job(&name, job).await,
                Ok(None) => self.idle().await,
                Err(e) => {
                    tracing::error!(error = %e, "could not claim a job");
                    self.idle().await;
                }
            }
        }
    }

    async fn idle(&self) {
        tokio::select! {
            _ = self.notify.notified() => {}
            _ = tokio::time::sleep(self.cfg.poll) => {}
        }
    }

    async fn run_job(self: &Arc<Self>, worker: &str, job: Job) {
        let control = RunControl::new();
        let user_cancelled = Arc::new(AtomicBool::new(false));
        let lost = Arc::new(AtomicBool::new(false));
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(b) = st.buckets.get_mut(&job.agent) {
                b.refill(self.clock.now_ms());
                b.tokens -= 1.0;
            }
            st.running.insert(
                job.id.clone(),
                RunningJob {
                    control: control.clone(),
                    tenant: job.tenant.clone(),
                    user_cancelled: user_cancelled.clone(),
                },
            );
        }
        self.started.fetch_add(1, Ordering::Relaxed);
        self.emit(
            &job,
            EventKind::Started {
                attempt: job.attempts,
            },
        );

        // keep the lease alive while the agent works; learn if it is lost or the job is cancelled
        let heartbeat = {
            let (sh, control, user_cancelled, lost, id, worker) = (
                self.clone(),
                control.clone(),
                user_cancelled.clone(),
                lost.clone(),
                job.id.clone(),
                worker.to_string(),
            );
            tokio::spawn(async move {
                let every = (sh.cfg.lease / 3).max(Duration::from_millis(10));
                loop {
                    tokio::time::sleep(every).await;
                    match sh
                        .store
                        .heartbeat(&id, &worker, sh.clock.now_ms(), ms(sh.cfg.lease))
                        .await
                    {
                        Ok(Lease::Held) => {}
                        Ok(Lease::CancelRequested) => {
                            user_cancelled.store(true, Ordering::SeqCst);
                            control.cancel();
                        }
                        Ok(Lease::Lost) => {
                            lost.store(true, Ordering::SeqCst);
                            control.cancel();
                            return;
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, job = %id, "could not renew the lease")
                        }
                    }
                }
            })
        };

        let mut outcome = self.execute(&job.agent, &job, control.clone()).await;
        // out of attempts: one try with the fallback agent, if there is one — still under this
        // worker's lease, so no other worker takes the job meanwhile and cancel and shutdown reach it
        let mut via_fallback = None;
        if let Outcome::Failed { retryable, .. } = &outcome
            && !(*retryable && job.attempts < job.max_attempts)
            && !control.is_cancelled()
            && let Some(fallback) = self.fallbacks.get(&job.agent)
        {
            if *retryable {
                self.breaker_result(&job.agent, false);
            }
            self.emit(
                &job,
                EventKind::FallbackUsed {
                    fallback: fallback.clone(),
                },
            );
            match self.execute(fallback, &job, control.clone()).await {
                done @ Outcome::Done(_) => {
                    outcome = done;
                    via_fallback = Some(fallback.clone());
                }
                Outcome::Cancelled => outcome = Outcome::Cancelled,
                // the primary's failure is the one reported
                Outcome::Failed { .. } => {}
            }
        }
        heartbeat.abort();
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .running
            .remove(&job.id);

        if lost.load(Ordering::SeqCst) {
            tracing::warn!(job = %job.id, "the lease was lost; another worker has this job, so this result is dropped");
            return;
        }
        if let Err(e) = self
            .settle(
                worker,
                &job,
                outcome,
                via_fallback,
                user_cancelled.load(Ordering::SeqCst),
            )
            .await
        {
            tracing::error!(error = %e, job = %job.id, "could not record the outcome of a job");
        }
    }

    async fn execute(&self, agent_name: &str, job: &Job, control: RunControl) -> Outcome {
        let Some(agent) = self.agents.get(agent_name) else {
            return Outcome::Failed {
                reason: format!("there is no agent `{agent_name}`"),
                retryable: false,
            };
        };
        let mut opts = RunOptions::new().control(control.clone());
        opts.metadata = job.metadata.clone();
        opts.metadata.insert("job_id".into(), job.id.clone().into());
        if let Some(identity) = &job.identity {
            opts = opts.principal(identity.to_principal());
        } else if let Some(t) = &job.tenant {
            opts = opts.principal(Principal::anonymous().tenant(t.clone()));
        }
        let limit = job
            .timeout_secs
            .map(Duration::from_secs)
            .or(self.cfg.default_timeout);
        let run = agent.run_with(job.input.clone(), opts);
        let result = match limit {
            Some(l) => match tokio::time::timeout(l, run).await {
                Ok(r) => r,
                Err(_) => {
                    control.cancel();
                    return Outcome::Failed {
                        reason: format!("timed out after {} s", l.as_secs()),
                        retryable: true,
                    };
                }
            },
            None => run.await,
        };
        match result {
            Err(e) => Outcome::Failed { reason: e.to_string(), retryable: true },
            Ok(report) => match &report.status {
                RunStatus::Completed => Outcome::Done(Box::new(report)),
                RunStatus::Cancelled => Outcome::Cancelled,
                RunStatus::WaitingApproval => Outcome::Failed { reason: "the agent needs a person's approval, which a background job cannot wait for".into(), retryable: false },
                RunStatus::LimitReached { limit } => Outcome::Failed { reason: format!("the agent hit its {limit:?} limit"), retryable: false },
                RunStatus::Failed { reason } => Outcome::Failed { reason: reason.clone(), retryable: true },
                other => Outcome::Failed { reason: format!("the run stopped unexpectedly ({other:?})"), retryable: true },
            },
        }
    }

    fn breaker_result(&self, agent: &str, ok: bool) {
        let now = self.clock.now_ms();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let b = st.breakers.entry(agent.to_string()).or_default();
        if ok {
            b.fails = 0;
            b.open_until = 0;
        } else {
            b.fails += 1;
            if b.fails >= self.cfg.breaker_threshold {
                b.open_until = now + ms(self.cfg.breaker_cooldown);
                tracing::warn!(
                    agent,
                    failures = b.fails,
                    "too many failures in a row; pausing this agent's jobs"
                );
            }
        }
    }

    async fn settle(
        &self,
        worker: &str,
        job: &Job,
        outcome: Outcome,
        via_fallback: Option<String>,
        user_cancelled: bool,
    ) -> Result<()> {
        let now = self.clock.now_ms();
        match outcome {
            Outcome::Done(report) => {
                if via_fallback.is_none() {
                    self.breaker_result(&job.agent, true);
                }
                let fallback = via_fallback.is_some();
                let result = JobResult {
                    output: report.output,
                    run_id: report.run_id,
                    tokens: report.usage.total_tokens,
                    via_fallback,
                };
                if self.store.complete(&job.id, worker, result, now).await? {
                    if fallback {
                        self.fallbacks_used.fetch_add(1, Ordering::Relaxed);
                    }
                    self.completed.fetch_add(1, Ordering::Relaxed);
                    self.emit(job, EventKind::Completed);
                }
            }
            Outcome::Cancelled => {
                if self.stopping.load(Ordering::SeqCst) && !user_cancelled {
                    if self.store.release(&job.id, worker).await? {
                        self.released.fetch_add(1, Ordering::Relaxed);
                        self.emit(job, EventKind::Released);
                    }
                } else if self.store.finish_cancelled(&job.id, worker, now).await? {
                    self.cancelled.fetch_add(1, Ordering::Relaxed);
                    self.emit(job, EventKind::Cancelled);
                }
            }
            Outcome::Failed { reason, retryable } => {
                // when a fallback ran, the primary's failure was recorded before it
                let fallback_tried = self.fallbacks.contains_key(&job.agent)
                    && !(retryable && job.attempts < job.max_attempts);
                if retryable && !fallback_tried {
                    self.breaker_result(&job.agent, false);
                }
                if retryable && job.attempts < job.max_attempts {
                    let at = now + ms(self.cfg.backoff.delay(job.attempts));
                    if self
                        .store
                        .fail(&job.id, worker, &reason, Some(at), now)
                        .await?
                    {
                        self.retried.fetch_add(1, Ordering::Relaxed);
                        self.emit(
                            job,
                            EventKind::Retrying {
                                at_ms: at,
                                error: reason,
                            },
                        );
                    }
                    return Ok(());
                }
                if self
                    .store
                    .fail(&job.id, worker, &reason, None, self.clock.now_ms())
                    .await?
                {
                    self.dead.fetch_add(1, Ordering::Relaxed);
                    self.emit(
                        job,
                        EventKind::Dead {
                            error: reason.clone(),
                        },
                    );
                    if let Some(h) = &self.on_dead {
                        let mut dead = job.clone();
                        dead.status = JobStatus::Dead;
                        dead.error = Some(reason);
                        h(&dead);
                    }
                }
            }
        }
        Ok(())
    }
}
