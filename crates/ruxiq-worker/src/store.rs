use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;

use crate::error::{QueueError, Result};
use crate::job::*;

/// Decides whether a job may be started right now (rate limits, per-tenant caps and so on live with the caller).
pub type Eligible = std::sync::Arc<dyn Fn(&Job) -> bool + Send + Sync>;

/// Where jobs live. Every operation is atomic, and a job is claimed by at most one worker at a time:
/// claiming gives the worker a *lease* that it must keep renewing, so a worker that dies loses its jobs
/// to others after the lease runs out (jobs are run at least once).
///
/// Implementors must also guarantee:
/// - Atomicity across every worker (and process) sharing the store: concurrent `claim`s hand each job out exactly once.
/// - Job ids are unique, even for jobs enqueued in the same millisecond.
/// - Only the worker holding a running job's lease may `heartbeat`, `complete`, `fail`, `release` or
///   `finish_cancelled` it; anyone else gets `false` (or [`Lease::Lost`]) and nothing changes.
/// - Times come from the `now_ms` arguments, never from a clock of the store's own.
/// - `list` returns jobs oldest first; `purge` never touches unfinished jobs and its cutoff is exclusive.
///
/// No method has a default. Check an implementation with `ruxiq_testkit::conformance::job_store`.
#[async_trait]
pub trait JobStore: Send + Sync {
    /// Adds a job; a repeated `idempotency_key` returns the existing job instead.
    async fn enqueue(&self, new: NewJob, now_ms: u64) -> Result<Job>;

    /// Takes the best job that is due and that `eligible` accepts: highest priority first, then oldest.
    /// Queued jobs whose time has come qualify, and so do running jobs whose lease has run out (their worker is
    /// presumed dead). Starting a job counts as an attempt; a job that has used all its attempts this way is
    /// declared dead instead of being handed out again.
    async fn claim(
        &self,
        worker: &str,
        now_ms: u64,
        lease_ms: u64,
        eligible: Eligible,
    ) -> Result<Option<Job>>;

    /// Extends the lease and reports whether the worker still holds the job.
    async fn heartbeat(&self, id: &str, worker: &str, now_ms: u64, lease_ms: u64) -> Result<Lease>;

    /// Records success. `false` if the worker no longer holds the job.
    async fn complete(
        &self,
        id: &str,
        worker: &str,
        result: JobResult,
        now_ms: u64,
    ) -> Result<bool>;

    /// Records a failed attempt: `retry_at_ms` queues it again for then; `None` gives up (dead).
    async fn fail(
        &self,
        id: &str,
        worker: &str,
        error: &str,
        retry_at_ms: Option<u64>,
        now_ms: u64,
    ) -> Result<bool>;

    /// Gives a job back without counting the attempt (the worker is shutting down).
    async fn release(&self, id: &str, worker: &str) -> Result<bool>;

    /// Marks a running job cancelled after the worker stopped it.
    async fn finish_cancelled(&self, id: &str, worker: &str, now_ms: u64) -> Result<bool>;

    /// Cancels a queued job now, or asks the worker running it to stop. `false` if there is nothing to cancel.
    async fn cancel(&self, id: &str, now_ms: u64) -> Result<bool>;

    /// The job `id`.
    async fn get(&self, id: &str) -> Result<Option<Job>>;
    /// Up to `limit` jobs, optionally only those with `status`.
    async fn list(&self, status: Option<JobStatus>, limit: usize) -> Result<Vec<Job>>;
    /// How many jobs are in each state.
    async fn counts(&self) -> Result<Counts>;

    /// Deletes finished jobs older than the cutoff. Returns how many.
    async fn purge(&self, finished_before_ms: u64) -> Result<usize>;
}

static SEQ: AtomicU64 = AtomicU64::new(0);

/// A token that differs between processes (and hosts), so ids made at the same millisecond by different workers never collide.
fn process_token() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    static TOKEN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *TOKEN.get_or_init(|| {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u32(std::process::id());
        h.finish()
    })
}

/// Builds a queued job from a request. Stores call this when they accept a job; ids are unique across processes.
pub fn new_job(new: NewJob, now_ms: u64) -> Job {
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    Job {
        id: format!("job_{now_ms:x}_{:08x}_{seq}", process_token() as u32),
        seq,
        agent: new.agent,
        input: new.input,
        priority: new.priority,
        run_at_ms: new.run_at_ms.unwrap_or(now_ms),
        max_attempts: new.max_attempts.max(1),
        attempts: 0,
        tenant: new.tenant,
        idempotency_key: new.idempotency_key,
        metadata: new.metadata,
        timeout_secs: new.timeout_secs,
        identity: new.identity,
        status: JobStatus::Queued,
        created_ms: now_ms,
        finished_ms: None,
        worker: None,
        lease_until_ms: None,
        cancel_requested: false,
        result: None,
        error: None,
    }
}

/// The state changes, shared by every store so they behave the same.
pub mod ops {
    use super::*;

    /// Whether a job can be claimed: queued and due, or running with an expired lease.
    pub fn is_due(j: &Job, now: u64) -> bool {
        match j.status {
            JobStatus::Queued => j.run_at_ms <= now,
            JobStatus::Running => j.lease_until_ms.is_some_and(|t| t <= now),
            _ => false,
        }
    }

    /// The claim order: highest priority, then earliest due, then oldest.
    pub fn order_key(j: &Job) -> (std::cmp::Reverse<i32>, u64, u64, u64) {
        (
            std::cmp::Reverse(j.priority),
            j.run_at_ms,
            j.created_ms,
            j.seq,
        )
    }

    /// What claiming does to a due job. `Some(true)` means it can be handed out (and now is); `Some(false)` means it was
    /// settled instead (abandoned or cancelled); `None` means the caller declined it.
    pub fn try_claim(
        j: &mut Job,
        worker: &str,
        now: u64,
        lease_ms: u64,
        eligible: &dyn Fn(&Job) -> bool,
    ) -> Option<bool> {
        if j.status == JobStatus::Running {
            // its worker stopped renewing: it is presumed dead
            if j.cancel_requested {
                finish(j, JobStatus::Cancelled, now);
                return Some(false);
            }
            if j.attempts >= j.max_attempts {
                j.error = Some(format!(
                    "abandoned: {} attempts ended without a result (the workers running it died)",
                    j.attempts
                ));
                finish(j, JobStatus::Dead, now);
                return Some(false);
            }
        }
        if !eligible(j) {
            return None;
        }
        j.attempts += 1;
        j.status = JobStatus::Running;
        j.worker = Some(worker.to_string());
        j.lease_until_ms = Some(now + lease_ms);
        Some(true)
    }

    fn finish(j: &mut Job, status: JobStatus, now: u64) {
        j.status = status;
        j.finished_ms = Some(now);
        j.worker = None;
        j.lease_until_ms = None;
    }

    /// Renews `worker`'s lease and reports whether it still holds the job.
    pub fn heartbeat(j: &mut Job, worker: &str, now: u64, lease_ms: u64) -> Lease {
        if j.status != JobStatus::Running || j.worker.as_deref() != Some(worker) {
            return Lease::Lost;
        }
        j.lease_until_ms = Some(now + lease_ms);
        if j.cancel_requested {
            Lease::CancelRequested
        } else {
            Lease::Held
        }
    }

    fn held(j: &Job, worker: &str) -> bool {
        j.status == JobStatus::Running && j.worker.as_deref() == Some(worker)
    }

    /// Completes the job if `worker` holds it.
    pub fn complete(j: &mut Job, worker: &str, result: JobResult, now: u64) -> bool {
        if !held(j, worker) {
            return false;
        }
        j.result = Some(result);
        j.error = None;
        finish(j, JobStatus::Completed, now);
        true
    }

    /// Records a failed attempt if `worker` holds it: requeues at `retry_at`, or moves it to the dead-letter state.
    pub fn fail(j: &mut Job, worker: &str, error: &str, retry_at: Option<u64>, now: u64) -> bool {
        if !held(j, worker) {
            return false;
        }
        j.error = Some(error.to_string());
        match retry_at {
            Some(t) => {
                j.status = JobStatus::Queued;
                j.run_at_ms = t;
                j.worker = None;
                j.lease_until_ms = None;
            }
            None => finish(j, JobStatus::Dead, now),
        }
        true
    }

    /// Gives the job back unfinished, without counting the attempt.
    pub fn release(j: &mut Job, worker: &str) -> bool {
        if !held(j, worker) {
            return false;
        }
        j.attempts = j.attempts.saturating_sub(1);
        j.status = JobStatus::Queued;
        j.worker = None;
        j.lease_until_ms = None;
        true
    }

    /// Marks the job cancelled if `worker` holds it.
    pub fn finish_cancelled(j: &mut Job, worker: &str, now: u64) -> bool {
        if !held(j, worker) {
            return false;
        }
        finish(j, JobStatus::Cancelled, now);
        true
    }

    /// Cancels a queued job, or flags a running one; `false` if it already finished.
    pub fn cancel(j: &mut Job, now: u64) -> bool {
        match j.status {
            JobStatus::Queued => {
                finish(j, JobStatus::Cancelled, now);
                true
            }
            JobStatus::Running => {
                j.cancel_requested = true;
                true
            }
            _ => false,
        }
    }
}

/// Jobs in memory: for tests and for work that need not survive a restart.
#[derive(Default)]
pub struct InMemoryJobStore {
    jobs: Mutex<HashMap<String, Job>>,
}

impl InMemoryJobStore {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, HashMap<String, Job>>> {
        self.jobs
            .lock()
            .map_err(|_| QueueError::Store("lock poisoned".into()))
    }
}

#[async_trait]
impl JobStore for InMemoryJobStore {
    async fn enqueue(&self, new: NewJob, now_ms: u64) -> Result<Job> {
        let mut g = self.lock()?;
        if let Some(key) = &new.idempotency_key
            && let Some(existing) = g.values().find(|j| j.idempotency_key.as_ref() == Some(key))
        {
            return Ok(existing.clone());
        }
        let job = new_job(new, now_ms);
        g.insert(job.id.clone(), job.clone());
        Ok(job)
    }

    async fn claim(
        &self,
        worker: &str,
        now_ms: u64,
        lease_ms: u64,
        eligible: Eligible,
    ) -> Result<Option<Job>> {
        let mut g = self.lock()?;
        let mut due: Vec<String> = g
            .values()
            .filter(|j| ops::is_due(j, now_ms))
            .map(|j| j.id.clone())
            .collect();
        due.sort_by_key(|id| ops::order_key(&g[id]));
        for id in due {
            let j = g.get_mut(&id).expect("listed above");
            if ops::try_claim(j, worker, now_ms, lease_ms, eligible.as_ref()) == Some(true) {
                return Ok(Some(j.clone()));
            }
        }
        Ok(None)
    }

    async fn heartbeat(&self, id: &str, worker: &str, now_ms: u64, lease_ms: u64) -> Result<Lease> {
        Ok(self
            .lock()?
            .get_mut(id)
            .map_or(Lease::Lost, |j| ops::heartbeat(j, worker, now_ms, lease_ms)))
    }

    async fn complete(
        &self,
        id: &str,
        worker: &str,
        result: JobResult,
        now_ms: u64,
    ) -> Result<bool> {
        Ok(self
            .lock()?
            .get_mut(id)
            .is_some_and(|j| ops::complete(j, worker, result, now_ms)))
    }

    async fn fail(
        &self,
        id: &str,
        worker: &str,
        error: &str,
        retry_at_ms: Option<u64>,
        now_ms: u64,
    ) -> Result<bool> {
        Ok(self
            .lock()?
            .get_mut(id)
            .is_some_and(|j| ops::fail(j, worker, error, retry_at_ms, now_ms)))
    }

    async fn release(&self, id: &str, worker: &str) -> Result<bool> {
        Ok(self
            .lock()?
            .get_mut(id)
            .is_some_and(|j| ops::release(j, worker)))
    }

    async fn finish_cancelled(&self, id: &str, worker: &str, now_ms: u64) -> Result<bool> {
        Ok(self
            .lock()?
            .get_mut(id)
            .is_some_and(|j| ops::finish_cancelled(j, worker, now_ms)))
    }

    async fn cancel(&self, id: &str, now_ms: u64) -> Result<bool> {
        Ok(self
            .lock()?
            .get_mut(id)
            .is_some_and(|j| ops::cancel(j, now_ms)))
    }

    async fn get(&self, id: &str) -> Result<Option<Job>> {
        Ok(self.lock()?.get(id).cloned())
    }

    async fn list(&self, status: Option<JobStatus>, limit: usize) -> Result<Vec<Job>> {
        let g = self.lock()?;
        let mut v: Vec<Job> = g
            .values()
            .filter(|j| status.is_none_or(|s| j.status == s))
            .cloned()
            .collect();
        v.sort_by_key(|j| (j.created_ms, j.seq));
        v.truncate(limit);
        Ok(v)
    }

    async fn counts(&self) -> Result<Counts> {
        let mut c = Counts::default();
        for j in self.lock()?.values() {
            match j.status {
                JobStatus::Queued => c.queued += 1,
                JobStatus::Running => c.running += 1,
                JobStatus::Completed => c.completed += 1,
                JobStatus::Dead => c.dead += 1,
                JobStatus::Cancelled => c.cancelled += 1,
            }
        }
        Ok(c)
    }

    async fn purge(&self, finished_before_ms: u64) -> Result<usize> {
        let mut g = self.lock()?;
        let before = g.len();
        g.retain(|_, j| {
            !(j.status.is_finished() && j.finished_ms.is_some_and(|t| t < finished_before_ms))
        });
        Ok(before - g.len())
    }
}
