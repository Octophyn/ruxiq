//! Suite for rate-limit backends (`ruxiq_tools::RateLimitBackend`).

use std::future::Future;
use std::time::Duration;

use ruxiq_tools::RateLimit;
use ruxiq_tools::limit::{Admission, BreakerConfig, Outcome, RateLimitBackend};

fn granted(a: Admission) -> bool {
    a == Admission::Granted
}

/// Runs every `RateLimitBackend` scenario against a fresh backend made by `fresh`.
///
/// The scenarios use real time (one-second refills and three-second cooldowns, wide enough for a loaded machine),
/// so the suite takes about fourteen seconds.
/// Keys are unique to each run, so a shared database is fine.
///
/// ```ignore
/// #[tokio::test]
/// async fn my_backend_limits() {
///     ruxiq_testkit::conformance::rate_limit_backend(|| async { MyBackend::connect().await }).await;
/// }
/// ```
pub async fn rate_limit_backend<B, F, Fut>(fresh: F)
where
    B: RateLimitBackend + 'static,
    F: Fn() -> Fut,
    Fut: Future<Output = B>,
{
    let b = std::sync::Arc::new(fresh().await);
    let run = format!(
        "{:x}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let key = |k: &str| format!("conformance:{run}:{k}");

    // ---- token bucket (one token a second, so a slow backend cannot refill one between the calls below)
    let limit = RateLimit {
        per_second: 1.0,
        burst: 3,
    };
    for i in 0..3 {
        assert!(
            granted(b.acquire(&key("bucket"), limit).await.unwrap()),
            "[bucket] a new key starts with `burst` tokens ({i})"
        );
    }
    match b.acquire(&key("bucket"), limit).await.unwrap() {
        Admission::Wait(w) => assert!(
            w > Duration::ZERO && w <= Duration::from_millis(1010),
            "[bucket] a refusal says when the next token comes ({w:?})"
        ),
        Admission::Granted => panic!("[bucket] no more than `burst` at once"),
    }
    assert!(
        granted(b.acquire(&key("other"), limit).await.unwrap()),
        "[bucket] keys are independent"
    );
    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert!(
        granted(b.acquire(&key("bucket"), limit).await.unwrap()),
        "[bucket] tokens refill at `per_second`"
    );

    // concurrent takers never get more than the burst
    let slow = RateLimit {
        per_second: 0.001,
        burst: 5,
    };
    let takes = (0..12).map(|_| {
        let b = b.clone();
        let k = key("race");
        async move { b.acquire(&k, slow).await.unwrap() }
    });
    let got = futures_util::future::join_all(takes).await;
    assert_eq!(
        got.into_iter().filter(|a| granted(*a)).count(),
        5,
        "[bucket] concurrent takers share one budget"
    );

    // ---- circuit breaker
    // a trial call is reserved for one cooldown, so the cooldown must outlast the six concurrent probes below even
    // when a slow machine has to open a connection for each
    let cfg = BreakerConfig {
        threshold: 2,
        cooldown: Duration::from_secs(3),
    };
    let k = key("breaker");
    assert!(
        granted(b.breaker_allow(&k, cfg).await.unwrap()),
        "[breaker] a new circuit is closed"
    );
    b.breaker_record(&k, Outcome::Failure, cfg).await.unwrap();
    b.breaker_record(&k, Outcome::Success, cfg).await.unwrap();
    b.breaker_record(&k, Outcome::Failure, cfg).await.unwrap();
    assert!(
        granted(b.breaker_allow(&k, cfg).await.unwrap()),
        "[breaker] only consecutive failures count"
    );
    b.breaker_record(&k, Outcome::Failure, cfg).await.unwrap();
    match b.breaker_allow(&k, cfg).await.unwrap() {
        Admission::Wait(w) => assert!(
            w <= cfg.cooldown,
            "[breaker] it opens for at most the cooldown ({w:?})"
        ),
        Admission::Granted => panic!("[breaker] `threshold` consecutive failures open the circuit"),
    }
    tokio::time::sleep(cfg.cooldown + Duration::from_millis(100)).await;
    let probes = (0..6).map(|_| {
        let b = b.clone();
        let k = k.clone();
        async move { b.breaker_allow(&k, cfg).await.unwrap() }
    });
    let got = futures_util::future::join_all(probes).await;
    assert_eq!(
        got.into_iter().filter(|a| granted(*a)).count(),
        1,
        "[breaker] after the cooldown exactly one trial call goes through"
    );
    b.breaker_record(&k, Outcome::Failure, cfg).await.unwrap();
    assert!(
        !granted(b.breaker_allow(&k, cfg).await.unwrap()),
        "[breaker] a failed trial re-opens the circuit"
    );
    tokio::time::sleep(cfg.cooldown + Duration::from_millis(100)).await;
    assert!(
        granted(b.breaker_allow(&k, cfg).await.unwrap()),
        "[breaker] another trial"
    );
    b.breaker_record(&k, Outcome::Neutral, cfg).await.unwrap();
    assert!(
        granted(b.breaker_allow(&k, cfg).await.unwrap()),
        "[breaker] a neutral outcome releases the trial without judging it"
    );
    b.breaker_record(&k, Outcome::Success, cfg).await.unwrap();
    for _ in 0..3 {
        assert!(
            granted(b.breaker_allow(&k, cfg).await.unwrap()),
            "[breaker] a successful trial closes the circuit"
        );
    }

    // a trial call that never reports back is released after another cooldown
    let k = key("lost-trial");
    b.breaker_record(&k, Outcome::Failure, cfg).await.unwrap();
    b.breaker_record(&k, Outcome::Failure, cfg).await.unwrap();
    tokio::time::sleep(cfg.cooldown + Duration::from_millis(100)).await;
    assert!(granted(b.breaker_allow(&k, cfg).await.unwrap()));
    assert!(
        !granted(b.breaker_allow(&k, cfg).await.unwrap()),
        "[breaker] one trial at a time"
    );
    tokio::time::sleep(cfg.cooldown + Duration::from_millis(100)).await;
    assert!(
        granted(b.breaker_allow(&k, cfg).await.unwrap()),
        "[breaker] a trial that never reported back is released after a cooldown"
    );
}
