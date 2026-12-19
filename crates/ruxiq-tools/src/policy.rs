use std::sync::Mutex;
use std::time::Duration;

use tokio::time::Instant;

/// Token-bucket rate limiter: `burst` calls at once, then `per_second` sustained.
#[derive(Debug)]
pub(crate) struct RateLimiter {
    per_second: f64,
    burst: f64,
    state: Mutex<(f64, Instant)>,
}

impl RateLimiter {
    pub(crate) fn new(per_second: f64, burst: u32) -> Self {
        let burst = f64::from(burst.max(1));
        Self {
            per_second: per_second.max(1e-6),
            burst,
            state: Mutex::new((burst, Instant::now())),
        }
    }

    /// Takes a token, or says how long until one is available.
    pub(crate) fn try_acquire(&self) -> Result<(), Duration> {
        let Ok(mut state) = self.state.lock() else {
            return Ok(());
        };
        let now = Instant::now();
        let refill = now.duration_since(state.1).as_secs_f64() * self.per_second;
        state.0 = (state.0 + refill).min(self.burst);
        state.1 = now;
        if state.0 >= 1.0 {
            state.0 -= 1.0;
            Ok(())
        } else {
            Err(Duration::from_secs_f64((1.0 - state.0) / self.per_second))
        }
    }
}

#[derive(Debug)]
struct BreakerState {
    consecutive_failures: u32,
    opened_at: Option<Instant>,
    trial_in_flight: bool,
    /// When the trial call started: one that never reports back (its future was dropped) is released after a
    /// cooldown, so a lost probe cannot keep the circuit open for good.
    trial_started: Option<Instant>,
}

/// Stops calling a tool that keeps failing, then lets one trial call through
/// after a cooldown to see whether it has recovered.
#[derive(Debug)]
pub(crate) struct CircuitBreaker {
    threshold: u32,
    cooldown: Duration,
    state: Mutex<BreakerState>,
}

impl CircuitBreaker {
    pub(crate) fn new(threshold: u32, cooldown: Duration) -> Self {
        Self {
            threshold: threshold.max(1),
            cooldown,
            state: Mutex::new(BreakerState {
                consecutive_failures: 0,
                opened_at: None,
                trial_in_flight: false,
                trial_started: None,
            }),
        }
    }

    /// Permits a call, or says how long until the next one will be.
    pub(crate) fn allow(&self) -> Result<(), Duration> {
        let Ok(mut s) = self.state.lock() else {
            return Ok(());
        };
        let Some(opened) = s.opened_at else {
            return Ok(());
        };
        let elapsed = Instant::now().duration_since(opened);
        if elapsed < self.cooldown {
            return Err(self.cooldown - elapsed);
        }
        let now = Instant::now();
        if s.trial_in_flight
            && s.trial_started
                .is_some_and(|t| now.duration_since(t) < self.cooldown)
        {
            return Err(Duration::from_millis(100));
        }
        s.trial_in_flight = true; // half-open: exactly one probe at a time
        s.trial_started = Some(now);
        Ok(())
    }

    pub(crate) fn record_success(&self) {
        if let Ok(mut s) = self.state.lock() {
            *s = BreakerState {
                consecutive_failures: 0,
                opened_at: None,
                trial_in_flight: false,
                trial_started: None,
            };
        }
    }

    pub(crate) fn record_failure(&self) {
        if let Ok(mut s) = self.state.lock() {
            s.consecutive_failures += 1;
            if s.trial_in_flight || s.consecutive_failures >= self.threshold {
                s.opened_at = Some(Instant::now());
            }
            s.trial_in_flight = false;
        }
    }

    /// A permitted call ended without saying anything about the tool's health
    /// (cancelled, bad arguments): release a half-open probe without judging it.
    pub(crate) fn record_neutral(&self) {
        if let Ok(mut s) = self.state.lock() {
            s.trial_in_flight = false;
        }
    }

    pub(crate) fn is_open(&self) -> bool {
        self.state
            .lock()
            .map(|s| s.opened_at.is_some())
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn the_bucket_allows_a_burst_then_refills_steadily() {
        let limiter = RateLimiter::new(2.0, 3);
        for _ in 0..3 {
            limiter.try_acquire().unwrap();
        }
        let wait = limiter.try_acquire().unwrap_err();
        assert_eq!(
            wait,
            Duration::from_millis(500),
            "one token every half second"
        );

        tokio::time::advance(Duration::from_millis(500)).await;
        limiter.try_acquire().unwrap();
        assert!(limiter.try_acquire().is_err());

        tokio::time::advance(Duration::from_secs(60)).await;
        for _ in 0..3 {
            limiter.try_acquire().unwrap();
        }
        assert!(
            limiter.try_acquire().is_err(),
            "an idle bucket never holds more than the burst"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn the_breaker_opens_after_repeated_failures_and_probes_once_after_cooldown() {
        let b = CircuitBreaker::new(3, Duration::from_secs(10));
        for _ in 0..2 {
            b.allow().unwrap();
            b.record_failure();
        }
        assert!(!b.is_open());
        b.allow().unwrap();
        b.record_failure();
        assert!(b.is_open());
        assert_eq!(b.allow().unwrap_err(), Duration::from_secs(10));

        tokio::time::advance(Duration::from_secs(4)).await;
        assert_eq!(b.allow().unwrap_err(), Duration::from_secs(6));

        tokio::time::advance(Duration::from_secs(6)).await;
        b.allow().unwrap(); // the probe
        assert!(b.allow().is_err(), "only one probe at a time");
        b.record_failure();
        assert!(
            b.allow().is_err(),
            "a failed probe re-opens the circuit for a full cooldown"
        );

        tokio::time::advance(Duration::from_secs(10)).await;
        b.allow().unwrap();
        b.record_success();
        assert!(!b.is_open());
        b.allow().unwrap();
        b.allow().unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn successes_reset_the_count_and_neutral_outcomes_release_a_probe() {
        let b = CircuitBreaker::new(3, Duration::from_secs(10));
        b.record_failure();
        b.record_failure();
        b.record_success();
        b.record_failure();
        b.record_failure();
        assert!(!b.is_open(), "failures must be consecutive");

        b.record_failure();
        tokio::time::advance(Duration::from_secs(10)).await;
        b.allow().unwrap();
        b.record_neutral();
        b.allow().unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn a_probe_that_never_reports_back_is_released_after_a_cooldown() {
        let b = CircuitBreaker::new(1, Duration::from_secs(10));
        b.record_failure();
        tokio::time::advance(Duration::from_secs(10)).await;
        b.allow().unwrap(); // the probe's future is then dropped without a verdict
        assert!(b.allow().is_err());
        tokio::time::advance(Duration::from_secs(10)).await;
        b.allow()
            .expect("a lost probe does not keep the circuit open for good");
    }
}
