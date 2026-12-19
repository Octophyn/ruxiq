//! A work queue and worker pool for running agents in the background.
#![warn(missing_docs)]
mod clock;
mod cron;
mod error;
mod job;
mod pool;
mod scheduler;
#[cfg(feature = "sqlite")]
mod sqlite;
mod store;

pub use clock::{Clock, SystemClock, TokioClock};
pub use cron::{Cron, utc_ms};
pub use error::{QueueError, Result};
pub use job::*;
pub use pool::{Backoff, EventKind, JobEvent, PoolBuilder, PoolStats, ShutdownReport, WorkerPool};
pub use scheduler::{Schedule, Scheduler, SchedulerHandle};
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteJobStore;
pub use store::{Eligible, InMemoryJobStore, JobStore, new_job, ops};
