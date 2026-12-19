use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::time::Instant;

/// Milliseconds since the Unix epoch. Queues store times as numbers so they survive restarts.
pub trait Clock: Send + Sync {
    /// Now, in milliseconds since the Unix epoch.
    fn now_ms(&self) -> u64;
}

/// The wall clock.
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }
}

/// A clock that follows Tokio's time, so a test that pauses and advances the runtime clock moves this one too.
pub struct TokioClock {
    start: Instant,
    base_ms: u64,
}

impl TokioClock {
    /// Starts at `base_ms` since the epoch.
    pub fn starting_at(base_ms: u64) -> Self {
        Self {
            start: Instant::now(),
            base_ms,
        }
    }
}

impl Clock for TokioClock {
    fn now_ms(&self) -> u64 {
        self.base_ms + self.start.elapsed().as_millis() as u64
    }
}

pub(crate) fn ms(d: Duration) -> u64 {
    d.as_millis() as u64
}
