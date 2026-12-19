use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use tokio::task::JoinHandle;

use crate::clock::{Clock, SystemClock, ms};
use crate::cron::Cron;
use crate::error::{QueueError, Result};
use crate::job::*;
use crate::store::JobStore;

/// When something recurs.
#[derive(Debug, Clone)]
pub enum Schedule {
    /// At the times a cron expression gives.
    Cron(Cron),
    /// Every period, aligned to the epoch so that every process computes the same moments.
    Every(Duration),
}

impl Schedule {
    /// Parses a five-field cron expression.
    pub fn cron(expr: &str) -> Result<Self> {
        Cron::parse(expr).map(Schedule::Cron)
    }

    /// Every `period`; at least one second.
    pub fn every(period: Duration) -> Result<Self> {
        if period < Duration::from_secs(1) {
            return Err(QueueError::Schedule(
                "an interval must be at least one second".into(),
            ));
        }
        Ok(Schedule::Every(period))
    }

    /// The first moment strictly after `after_ms`.
    pub fn next_after(&self, after_ms: u64) -> Option<u64> {
        match self {
            Schedule::Cron(c) => c.next_after(after_ms),
            Schedule::Every(p) => {
                let p = ms(*p).max(1000);
                Some((after_ms / p + 1) * p)
            }
        }
    }
}

struct Entry {
    name: String,
    schedule: Schedule,
    job: NewJob,
    allow_overlap: bool,
}

/// Puts recurring jobs on the queue at the right moments.
///
/// Each occurrence is enqueued with an idempotency key naming the schedule and the moment, so running a scheduler in
/// several processes against one queue still enqueues each occurrence once. Occurrences missed while nothing was running
/// are skipped, not replayed.
pub struct Scheduler {
    store: Arc<dyn JobStore>,
    clock: Arc<dyn Clock>,
    entries: Vec<Entry>,
}

/// A running scheduler.
pub struct SchedulerHandle {
    stop: Arc<AtomicBool>,
    task: JoinHandle<()>,
}

impl SchedulerHandle {
    /// Stops the scheduler.
    pub async fn stop(self) {
        self.stop.store(true, Ordering::SeqCst);
        self.task.abort();
        let _ = self.task.await;
    }
}

impl Scheduler {
    /// A scheduler that enqueues into `store`, with no entries yet.
    pub fn new(store: Arc<dyn JobStore>) -> Self {
        Self {
            store,
            clock: Arc::new(SystemClock),
            entries: vec![],
        }
    }

    /// Uses this clock instead of the system clock.
    pub fn clock(mut self, c: Arc<dyn Clock>) -> Self {
        self.clock = c;
        self
    }

    /// Adds a recurring job. `job` is the template; its `run_at_ms` is ignored.
    pub fn add(mut self, name: impl Into<String>, schedule: Schedule, job: NewJob) -> Self {
        self.entries.push(Entry {
            name: name.into(),
            schedule,
            job,
            allow_overlap: true,
        });
        self
    }

    /// Like [`add`](Self::add), but an occurrence is skipped while the previous one is still queued or running.
    pub fn add_no_overlap(
        mut self,
        name: impl Into<String>,
        schedule: Schedule,
        job: NewJob,
    ) -> Self {
        self.entries.push(Entry {
            name: name.into(),
            schedule,
            job,
            allow_overlap: false,
        });
        self
    }

    /// Starts the scheduler in the background.
    pub fn start(self) -> SchedulerHandle {
        let stop = Arc::new(AtomicBool::new(false));
        let task = tokio::spawn(self.run(stop.clone()));
        SchedulerHandle { stop, task }
    }

    async fn run(self, stop: Arc<AtomicBool>) {
        let start = self.clock.now_ms();
        let mut next: Vec<Option<u64>> = self
            .entries
            .iter()
            .map(|e| e.schedule.next_after(start))
            .collect();
        while !stop.load(Ordering::SeqCst) {
            let now = self.clock.now_ms();
            for (i, e) in self.entries.iter().enumerate() {
                // the clock went back (an NTP step, a restored VM): aim at the next slot from the new
                // now instead of waiting for the old one. Slots already enqueued are not repeated —
                // each slot's idempotency key is already taken
                if let (Some(planned), Some(fresh)) = (next[i], e.schedule.next_after(now))
                    && fresh < planned
                {
                    next[i] = Some(fresh);
                }
                while let Some(slot) = next[i].filter(|s| *s <= now) {
                    // a slot long past (the process was suspended) is skipped, not replayed
                    if now - slot <= 60_000
                        && let Err(err) = self.fire(e, slot).await
                    {
                        tracing::error!(schedule = %e.name, error = %err, "could not enqueue a scheduled job");
                    }
                    next[i] = e.schedule.next_after(slot);
                }
            }
            let soonest = next.iter().flatten().min().copied();
            let wait = soonest.map_or(Duration::from_secs(1), |t| {
                Duration::from_millis(t.saturating_sub(self.clock.now_ms()).clamp(1, 1000))
            });
            tokio::time::sleep(wait).await;
        }
    }

    async fn fire(&self, e: &Entry, slot: u64) -> Result<()> {
        if !e.allow_overlap {
            for status in [JobStatus::Queued, JobStatus::Running] {
                let busy = self
                    .store
                    .list(Some(status), 10_000)
                    .await?
                    .into_iter()
                    .any(|j| j.metadata.get("schedule").and_then(|v| v.as_str()) == Some(&e.name));
                if busy {
                    return Ok(());
                }
            }
        }
        let mut job = e.job.clone();
        job.run_at_ms = Some(slot);
        job.idempotency_key = Some(format!("schedule:{}:{slot}", e.name));
        job.metadata
            .insert("schedule".into(), e.name.clone().into());
        job.metadata.insert("scheduled_for_ms".into(), slot.into());
        self.store.enqueue(job, self.clock.now_ms()).await?;
        Ok(())
    }
}
