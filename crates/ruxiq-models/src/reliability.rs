//! Per-attempt timeouts and retry with exponential backoff.

use std::future::Future;
use std::time::Duration;

use crate::error::ModelError;

const BASE_DELAY: Duration = Duration::from_millis(200);
const MAX_DELAY: Duration = Duration::from_secs(5);
const MAX_RETRY_AFTER: Duration = Duration::from_secs(30);

/// Delay before retry number `attempt` (0-based): exponential, capped, and
/// never shorter than a server supplied `Retry-After` (itself capped).
pub fn backoff_delay(attempt: u32, retry_after: Option<Duration>) -> Duration {
    let exp = BASE_DELAY
        .saturating_mul(2u32.saturating_pow(attempt.min(16)))
        .min(MAX_DELAY);
    match retry_after {
        Some(hint) => exp.max(hint.min(MAX_RETRY_AFTER)),
        None => exp,
    }
}

/// Small time based jitter (0..=50ms) so concurrent callers do not retry in lockstep.
fn jitter() -> Duration {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    Duration::from_millis(u64::from(nanos % 51))
}

/// Runs `op`, enforcing `timeout` on every attempt and retrying retryable
/// errors up to `max_retries` additional times.
pub async fn with_retry<T, F, Fut>(
    timeout: Option<Duration>,
    max_retries: u32,
    mut op: F,
) -> Result<T, ModelError>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, ModelError>>,
{
    let mut attempt = 0;
    loop {
        let result = match timeout {
            Some(limit) => match tokio::time::timeout(limit, op()).await {
                Ok(r) => r,
                Err(_) => Err(ModelError::Timeout(limit)),
            },
            None => op().await,
        };
        match result {
            Err(e) if attempt < max_retries && e.is_retryable() => {
                tokio::time::sleep(backoff_delay(attempt, e.retry_after()) + jitter()).await;
                attempt += 1;
            }
            other => return other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[test]
    fn backoff_grows_and_caps() {
        assert_eq!(backoff_delay(0, None), Duration::from_millis(200));
        assert_eq!(backoff_delay(1, None), Duration::from_millis(400));
        assert_eq!(backoff_delay(10, None), MAX_DELAY);
        assert_eq!(backoff_delay(u32::MAX, None), MAX_DELAY);
    }

    #[test]
    fn backoff_honours_retry_after() {
        assert_eq!(
            backoff_delay(0, Some(Duration::from_secs(2))),
            Duration::from_secs(2)
        );
        assert_eq!(
            backoff_delay(0, Some(Duration::from_secs(600))),
            MAX_RETRY_AFTER
        );
    }

    #[tokio::test(start_paused = true)]
    async fn retries_retryable_errors_until_success() {
        let calls = AtomicU32::new(0);
        let out = with_retry(None, 3, || async {
            if calls.fetch_add(1, Ordering::SeqCst) < 2 {
                Err(ModelError::Network("boom".into()))
            } else {
                Ok(7)
            }
        })
        .await;
        assert_eq!(out.unwrap(), 7);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test(start_paused = true)]
    async fn gives_up_after_max_retries() {
        let calls = AtomicU32::new(0);
        let out: Result<(), _> = with_retry(None, 2, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Err(ModelError::Network("down".into()))
        })
        .await;
        assert!(matches!(out, Err(ModelError::Network(_))));
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test(start_paused = true)]
    async fn does_not_retry_permanent_errors() {
        let calls = AtomicU32::new(0);
        let out: Result<(), _> = with_retry(None, 5, || async {
            calls.fetch_add(1, Ordering::SeqCst);
            Err(ModelError::Auth("bad key".into()))
        })
        .await;
        assert!(matches!(out, Err(ModelError::Auth(_))));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn enforces_timeout_per_attempt() {
        let out: Result<(), _> = with_retry(Some(Duration::from_secs(1)), 1, || async {
            tokio::time::sleep(Duration::from_secs(10)).await;
            Ok(())
        })
        .await;
        assert!(matches!(out, Err(ModelError::Timeout(_))));
    }
}
