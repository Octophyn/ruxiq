use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_agent::{Guard, GuardContext, GuardVerdict};
use ruxiq_tools::RateLimit;
use ruxiq_tools::limit::{Admission, RateLimitBackend, acquire_or_grant};
use tokio::time::Instant;

/// Limits how often each caller may start a turn: `burst` at once, refilling `per_second`.
/// Callers are told apart by the run's principal: its subject (or "anonymous"), per tenant. [`take`](Self::take)
/// with a subject uses the same bucket as a run without a tenant.
///
/// The buckets live in this process unless [`backend`](Self::backend) names a shared one (for example
/// `ruxiq-store-postgres`), which makes the limit hold across every instance.
pub struct RequestLimiter {
    per_second: f64,
    burst: f64,
    buckets: Mutex<HashMap<String, (f64, Instant)>>,
    backend: Option<Arc<dyn RateLimitBackend>>,
}

impl RequestLimiter {
    /// Up to `burst` turns at once per caller, refilled at `per_second`.
    pub fn new(per_second: f64, burst: u32) -> Self {
        Self {
            per_second: per_second.max(0.0),
            burst: burst.max(1) as f64,
            buckets: Mutex::new(HashMap::new()),
            backend: None,
        }
    }

    /// Keeps the buckets in `backend` (keys `request:<subject>` without a tenant, `request:<tenant>\u{1f}<subject>`
    /// with one). A backend error lets the request
    /// through, and is logged.
    pub fn backend(mut self, backend: Arc<dyn RateLimitBackend>) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Takes one token for `who`; on refusal, how long until one is available.
    pub fn take(&self, who: &str) -> Result<(), Duration> {
        let now = Instant::now();
        let mut buckets = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        let (tokens, at) = buckets.entry(who.to_string()).or_insert((self.burst, now));
        *tokens =
            (*tokens + now.duration_since(*at).as_secs_f64() * self.per_second).min(self.burst);
        *at = now;
        if *tokens >= 1.0 {
            *tokens -= 1.0;
            Ok(())
        } else if self.per_second > 0.0 {
            Err(Duration::from_secs_f64((1.0 - *tokens) / self.per_second))
        } else {
            Err(Duration::MAX)
        }
    }
}

#[async_trait]
impl Guard for RequestLimiter {
    async fn check_input(&self, _: &str, ctx: &GuardContext<'_>) -> GuardVerdict {
        // the subject alone without a tenant (so `take(subject)` shares its bucket), else tenant and subject
        let subject = ctx.principal.subject.as_deref().unwrap_or("anonymous");
        let who = match ctx.principal.tenant.as_deref() {
            Some(t) => format!("{t}\u{1f}{subject}"),
            None => subject.to_string(),
        };
        let verdict = match &self.backend {
            Some(b) => {
                let limit = RateLimit {
                    per_second: self.per_second.max(1e-6),
                    burst: self.burst as u32,
                };
                match acquire_or_grant(b.as_ref(), &format!("request:{who}"), limit).await {
                    Admission::Granted => Ok(()),
                    Admission::Wait(w) => Err(w),
                }
            }
            None => self.take(&who),
        };
        match verdict {
            Ok(()) => GuardVerdict::Allow,
            Err(wait) => GuardVerdict::Block(format!(
                "too many requests; try again in {} seconds",
                wait.as_secs().max(1)
            )),
        }
    }
}
