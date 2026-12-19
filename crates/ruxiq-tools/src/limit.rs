//! Rate limits and circuit breakers whose state can live outside the process, so a fleet of instances shares one
//! budget per tool, caller or model.
//!
//! The registry, `ruxiq-sec`'s `RequestLimiter` and the agent's model limit take an optional
//! [`RateLimitBackend`]. Without one each process keeps its own state ([`LocalLimits`], the default); with a shared
//! backend (PostgreSQL in `ruxiq-store-postgres`, or your own over Redis and the like) the limits hold across every
//! instance.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;

use crate::policy::{CircuitBreaker, RateLimiter};
use crate::spec::RateLimit;

/// The answer to a request for a token or a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    /// Go ahead.
    Granted,
    /// Refused; this is how long until it would be granted.
    Wait(Duration),
}

impl Admission {
    /// Whether it was granted.
    pub fn is_granted(self) -> bool {
        self == Admission::Granted
    }
}

/// When a circuit opens and how long it stays open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BreakerConfig {
    /// Consecutive failures that open the circuit.
    pub threshold: u32,
    /// How long an open circuit refuses calls before letting one trial call through.
    pub cooldown: Duration,
}

/// How a call that the breaker let through went.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The call worked: closes the circuit.
    Success,
    /// A failure of the protected service: counts towards opening the circuit.
    Failure,
    /// Says nothing about the service's health (cancelled, bad arguments): only releases a trial call.
    Neutral,
}

/// A backend failed (the database is unreachable, …).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("rate limit backend: {0}")]
#[non_exhaustive]
pub struct LimitError(pub String);

impl LimitError {
    /// A failure described by `message`, for backends you write.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

/// Keeps token buckets and circuit breakers, by key.
///
/// Implementors must guarantee, for each key independently:
/// * `acquire`: a bucket of `burst` tokens refilled at `per_second`; a new key starts full; each grant takes one
///   token; a refusal says how long until the next token.
/// * `breaker_allow`: grants while the circuit is closed. After `threshold` consecutive `Failure`s (or a failed trial
///   call) it refuses for `cooldown`, then grants exactly one trial call at a time; the trial's `Success` closes the
///   circuit. A trial call that never reports back is released after another `cooldown`.
/// * Calls may come concurrently from many processes.
///
/// Callers treat a backend error as a grant (and log it), so an outage of the backend does not stop the service.
/// Check an implementation with `ruxiq_testkit::conformance::rate_limit_backend`.
#[async_trait]
pub trait RateLimitBackend: Send + Sync {
    /// Takes a token from the bucket `key`.
    async fn acquire(&self, key: &str, limit: RateLimit) -> Result<Admission, LimitError>;

    /// Asks the breaker `key` whether a call may go ahead.
    async fn breaker_allow(
        &self,
        key: &str,
        config: BreakerConfig,
    ) -> Result<Admission, LimitError>;

    /// Reports how a granted call went.
    async fn breaker_record(
        &self,
        key: &str,
        outcome: Outcome,
        config: BreakerConfig,
    ) -> Result<(), LimitError>;
}

/// Limits kept in this process: the default.
#[derive(Default)]
pub struct LocalLimits {
    buckets: Mutex<HashMap<String, RateLimiter>>,
    breakers: Mutex<HashMap<String, CircuitBreaker>>,
}

impl LocalLimits {
    /// Empty buckets and closed circuits.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl RateLimitBackend for LocalLimits {
    async fn acquire(&self, key: &str, limit: RateLimit) -> Result<Admission, LimitError> {
        let mut buckets = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        let bucket = buckets
            .entry(key.to_owned())
            .or_insert_with(|| RateLimiter::new(limit.per_second, limit.burst));
        Ok(match bucket.try_acquire() {
            Ok(()) => Admission::Granted,
            Err(wait) => Admission::Wait(wait),
        })
    }

    async fn breaker_allow(
        &self,
        key: &str,
        config: BreakerConfig,
    ) -> Result<Admission, LimitError> {
        let mut breakers = self.breakers.lock().unwrap_or_else(|e| e.into_inner());
        let b = breakers
            .entry(key.to_owned())
            .or_insert_with(|| CircuitBreaker::new(config.threshold, config.cooldown));
        Ok(match b.allow() {
            Ok(()) => Admission::Granted,
            Err(wait) => Admission::Wait(wait),
        })
    }

    async fn breaker_record(
        &self,
        key: &str,
        outcome: Outcome,
        config: BreakerConfig,
    ) -> Result<(), LimitError> {
        let mut breakers = self.breakers.lock().unwrap_or_else(|e| e.into_inner());
        let b = breakers
            .entry(key.to_owned())
            .or_insert_with(|| CircuitBreaker::new(config.threshold, config.cooldown));
        match outcome {
            Outcome::Success => b.record_success(),
            Outcome::Failure => b.record_failure(),
            Outcome::Neutral => b.record_neutral(),
        }
        Ok(())
    }
}

/// Asks `backend` for a token; a backend error is logged and counts as a grant.
pub async fn acquire_or_grant(
    backend: &dyn RateLimitBackend,
    key: &str,
    limit: RateLimit,
) -> Admission {
    match backend.acquire(key, limit).await {
        Ok(a) => a,
        Err(e) => {
            tracing::warn!(key, error = %e, "rate limit backend failed; allowing the call");
            Admission::Granted
        }
    }
}
