//! A behaviour suite every [`JobStore`] must pass. Run it against your own implementation:
//!
//! ```ignore
//! #[tokio::test]
//! async fn my_store_is_a_job_store() {
//!     ruxiq_testkit::conformance::job_store(|| async { MyStore::connect_fresh().await }).await;
//! }
//! ```
//!
//! The factory is called once per scenario and must return a store that is **empty** (a fresh schema or database), because
//! scenarios count jobs. Times are passed in explicitly, so nothing sleeps. Failures panic with the scenario named.

use std::future::Future;
use std::sync::Arc;

use ruxiq_worker::*;

fn accept_all() -> Eligible {
    Arc::new(|_| true)
}

/// Runs every scenario against fresh stores made by `fresh`.
pub async fn job_store<S, F, Fut>(fresh: F)
where
    S: JobStore + 'static,
    F: Fn() -> Fut,
    Fut: Future<Output = S>,
{
    enqueue_and_idempotency(&fresh().await).await;
    ordering_priority_then_age(&fresh().await).await;
    delayed_jobs_wait_for_their_time(&fresh().await).await;
    eligibility_predicate(&fresh().await).await;
    refused_jobs_never_hide_the_rest(&fresh().await).await;
    leases_heartbeats_and_takeover(&fresh().await).await;
    attempts_run_out(&fresh().await).await;
    completion_failure_retry_release(&fresh().await).await;
    cancellation(&fresh().await).await;
    listing_counting_purging(&fresh().await).await;
    identity_and_metadata_round_trip(&fresh().await).await;
    Arc::new(fresh().await)
        .concurrent_claims_never_hand_out_a_job_twice()
        .await;
}

async fn enqueue_and_idempotency(s: &impl JobStore) {
    let a = s
        .enqueue(NewJob::new("agent", "one"), 1_000)
        .await
        .expect("enqueue");
    let b = s.enqueue(NewJob::new("agent", "two"), 1_000).await.unwrap();
    assert_ne!(
        a.id, b.id,
        "[ids] two jobs made at the same millisecond need different ids"
    );
    assert_eq!(
        (a.status, a.attempts, a.max_attempts),
        (JobStatus::Queued, 0, 3),
        "[defaults]"
    );
    let k1 = s
        .enqueue(NewJob::new("agent", "x").idempotency_key("k"), 1_000)
        .await
        .unwrap();
    let k2 = s
        .enqueue(NewJob::new("agent", "y").idempotency_key("k"), 2_000)
        .await
        .unwrap();
    assert_eq!(
        k1.id, k2.id,
        "[idempotency] the same key returns the existing job"
    );
    assert_eq!(k2.input, "x", "[idempotency] and does not replace it");
    assert_eq!(s.get(&a.id).await.unwrap().unwrap().input, "one", "[get]");
    assert!(
        s.get("job_missing").await.unwrap().is_none(),
        "[get] unknown id"
    );
}

async fn ordering_priority_then_age(s: &impl JobStore) {
    let low = s
        .enqueue(NewJob::new("a", "low").priority(0), 1_000)
        .await
        .unwrap();
    let high = s
        .enqueue(NewJob::new("a", "high").priority(5), 1_001)
        .await
        .unwrap();
    let low2 = s
        .enqueue(NewJob::new("a", "low2").priority(0), 1_002)
        .await
        .unwrap();
    let mut got = vec![];
    while let Some(j) = s.claim("w", 5_000, 1_000, accept_all()).await.unwrap() {
        got.push(j.id);
    }
    assert_eq!(
        got,
        vec![high.id, low.id, low2.id],
        "[order] higher priority first, then first come first served"
    );
}

async fn delayed_jobs_wait_for_their_time(s: &impl JobStore) {
    let later = s
        .enqueue(NewJob::new("a", "later").run_at_ms(10_000), 1_000)
        .await
        .unwrap();
    assert!(
        s.claim("w", 9_999, 1_000, accept_all())
            .await
            .unwrap()
            .is_none(),
        "[delay] not before run_at"
    );
    let got = s
        .claim("w", 10_000, 1_000, accept_all())
        .await
        .unwrap()
        .expect("[delay] due at run_at");
    assert_eq!(got.id, later.id);
}

async fn eligibility_predicate(s: &impl JobStore) {
    s.enqueue(NewJob::new("blocked", "x"), 1_000).await.unwrap();
    let ok = s.enqueue(NewJob::new("fine", "y"), 1_001).await.unwrap();
    let only_fine: Eligible = Arc::new(|j: &Job| j.agent == "fine");
    let got = s
        .claim("w", 2_000, 1_000, only_fine.clone())
        .await
        .unwrap()
        .expect("[eligible] skips jobs the predicate refuses");
    assert_eq!(got.id, ok.id);
    assert!(
        s.claim("w", 2_000, 1_000, only_fine)
            .await
            .unwrap()
            .is_none(),
        "[eligible] refused jobs stay queued, unclaimed"
    );
    assert_eq!(
        s.counts().await.unwrap().queued,
        1,
        "[eligible] the refused job is still queued"
    );
}

async fn refused_jobs_never_hide_the_rest(s: &impl JobStore) {
    // a backlog from one tenant, ahead of everyone else in claim order, that the pool refuses (the
    // tenant is at its limit): the store must still find the other tenant's job behind it
    for i in 0..450 {
        s.enqueue(
            NewJob::new("a", format!("noisy {i}"))
                .tenant("noisy")
                .priority(5),
            1_000,
        )
        .await
        .unwrap();
    }
    let quiet = s
        .enqueue(NewJob::new("a", "quiet").tenant("quiet"), 2_000)
        .await
        .unwrap();
    let not_noisy: Eligible = Arc::new(|j: &Job| j.tenant.as_deref() != Some("noisy"));
    let got = s
        .claim("w", 3_000, 1_000, not_noisy)
        .await
        .unwrap()
        .expect("[eligible] a long refused backlog must not hide a claimable job behind it");
    assert_eq!(got.id, quiet.id);
}

async fn leases_heartbeats_and_takeover(s: &impl JobStore) {
    let j = s.enqueue(NewJob::new("a", "x"), 1_000).await.unwrap();
    let c = s
        .claim("w1", 2_000, 500, accept_all())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        (c.status, c.attempts, c.worker.as_deref(), c.lease_until_ms),
        (JobStatus::Running, 1, Some("w1"), Some(2_500)),
        "[claim]"
    );
    assert!(
        s.claim("w2", 2_400, 500, accept_all())
            .await
            .unwrap()
            .is_none(),
        "[lease] a held job is not handed out again"
    );
    assert_eq!(
        s.heartbeat(&j.id, "w1", 2_400, 500).await.unwrap(),
        Lease::Held,
        "[heartbeat] the holder renews"
    );
    assert_eq!(
        s.heartbeat(&j.id, "w2", 2_400, 500).await.unwrap(),
        Lease::Lost,
        "[heartbeat] a stranger does not hold it"
    );
    assert!(
        s.claim("w2", 2_899, 500, accept_all())
            .await
            .unwrap()
            .is_none(),
        "[lease] renewal moved the deadline to 2900"
    );
    let t = s
        .claim("w2", 2_900, 500, accept_all())
        .await
        .unwrap()
        .expect("[takeover] an expired lease is taken over");
    assert_eq!(
        (t.id.as_str(), t.worker.as_deref(), t.attempts),
        (j.id.as_str(), Some("w2"), 2),
        "[takeover] counts as another attempt"
    );
    assert_eq!(
        s.heartbeat(&j.id, "w1", 2_950, 500).await.unwrap(),
        Lease::Lost,
        "[takeover] the old worker learns it lost the job"
    );
    assert!(
        !s.complete(&j.id, "w1", result(), 3_000).await.unwrap(),
        "[takeover] the old worker cannot complete it"
    );
    assert!(s.complete(&j.id, "w2", result(), 3_000).await.unwrap());
}

fn result() -> JobResult {
    JobResult {
        output: Some("done".into()),
        run_id: "run_1".into(),
        tokens: 7,
        via_fallback: None,
    }
}

async fn attempts_run_out(s: &impl JobStore) {
    let j = s
        .enqueue(NewJob::new("a", "x").max_attempts(2), 1_000)
        .await
        .unwrap();
    s.claim("w1", 2_000, 100, accept_all())
        .await
        .unwrap()
        .unwrap(); // attempt 1, worker dies
    s.claim("w2", 3_000, 100, accept_all())
        .await
        .unwrap()
        .unwrap(); // attempt 2, worker dies
    assert!(
        s.claim("w3", 4_000, 100, accept_all())
            .await
            .unwrap()
            .is_none(),
        "[attempts] a job that used all its attempts is not handed out again"
    );
    let dead = s.get(&j.id).await.unwrap().unwrap();
    assert_eq!(
        dead.status,
        JobStatus::Dead,
        "[attempts] it is declared dead instead"
    );
    assert!(
        dead.error.unwrap().contains("abandoned"),
        "[attempts] with a reason"
    );
}

async fn completion_failure_retry_release(s: &impl JobStore) {
    let j = s
        .enqueue(NewJob::new("a", "x").max_attempts(3), 1_000)
        .await
        .unwrap();
    s.claim("w", 2_000, 1_000, accept_all())
        .await
        .unwrap()
        .unwrap();
    assert!(
        s.fail(&j.id, "w", "boom", Some(5_000), 2_100)
            .await
            .unwrap(),
        "[fail] with retry"
    );
    let q = s.get(&j.id).await.unwrap().unwrap();
    assert_eq!(
        (q.status, q.run_at_ms, q.error.as_deref(), q.worker.clone()),
        (JobStatus::Queued, 5_000, Some("boom"), None),
        "[fail] queued again for the retry time"
    );
    assert!(
        s.claim("w", 4_999, 1_000, accept_all())
            .await
            .unwrap()
            .is_none(),
        "[retry] waits for retry_at"
    );
    s.claim("w", 5_000, 1_000, accept_all())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        s.get(&j.id).await.unwrap().unwrap().attempts,
        2,
        "[retry] attempts accumulate"
    );
    assert!(
        s.release(&j.id, "w").await.unwrap(),
        "[release] gives the job back"
    );
    let r = s.get(&j.id).await.unwrap().unwrap();
    assert_eq!(
        (r.status, r.attempts),
        (JobStatus::Queued, 1),
        "[release] without counting the attempt"
    );
    s.claim("w", 6_000, 1_000, accept_all())
        .await
        .unwrap()
        .unwrap();
    assert!(
        s.fail(&j.id, "w", "fatal", None, 6_100).await.unwrap(),
        "[fail] without retry gives up"
    );
    let d = s.get(&j.id).await.unwrap().unwrap();
    assert_eq!(
        (d.status, d.finished_ms),
        (JobStatus::Dead, Some(6_100)),
        "[dead]"
    );
    assert!(
        !s.fail(&j.id, "w", "again", None, 6_200).await.unwrap(),
        "[fail] only the holder of a running job can fail it"
    );

    let ok = s.enqueue(NewJob::new("a", "y"), 7_000).await.unwrap();
    s.claim("w", 7_000, 1_000, accept_all())
        .await
        .unwrap()
        .unwrap();
    assert!(s.complete(&ok.id, "w", result(), 7_500).await.unwrap());
    let done = s.get(&ok.id).await.unwrap().unwrap();
    assert_eq!(
        (
            done.status,
            done.finished_ms,
            done.result.unwrap().output.as_deref().map(str::to_string)
        ),
        (JobStatus::Completed, Some(7_500), Some("done".to_string())),
        "[complete]"
    );
    assert!(
        !s.complete(&ok.id, "w", result(), 7_600).await.unwrap(),
        "[complete] twice is refused"
    );
}

async fn cancellation(s: &impl JobStore) {
    let queued = s.enqueue(NewJob::new("a", "q"), 1_000).await.unwrap();
    assert!(
        s.cancel(&queued.id, 1_100).await.unwrap(),
        "[cancel] a queued job is cancelled at once"
    );
    assert_eq!(
        s.get(&queued.id).await.unwrap().unwrap().status,
        JobStatus::Cancelled
    );
    assert!(
        s.claim("w", 2_000, 1_000, accept_all())
            .await
            .unwrap()
            .is_none(),
        "[cancel] and is never handed out"
    );
    assert!(
        !s.cancel(&queued.id, 1_200).await.unwrap(),
        "[cancel] nothing left to cancel"
    );

    let running = s.enqueue(NewJob::new("a", "r"), 3_000).await.unwrap();
    s.claim("w", 3_000, 1_000, accept_all())
        .await
        .unwrap()
        .unwrap();
    assert!(
        s.cancel(&running.id, 3_100).await.unwrap(),
        "[cancel] a running job is asked to stop"
    );
    assert_eq!(
        s.heartbeat(&running.id, "w", 3_200, 1_000).await.unwrap(),
        Lease::CancelRequested,
        "[cancel] the worker learns at its next heartbeat"
    );
    assert!(s.finish_cancelled(&running.id, "w", 3_300).await.unwrap());
    assert_eq!(
        s.get(&running.id).await.unwrap().unwrap().status,
        JobStatus::Cancelled,
        "[cancel] finished by the worker"
    );
    assert!(
        !s.cancel("job_missing", 1).await.unwrap(),
        "[cancel] unknown job"
    );
}

async fn listing_counting_purging(s: &impl JobStore) {
    for i in 0..4u64 {
        s.enqueue(NewJob::new("a", format!("j{i}")), 1_000 + i)
            .await
            .unwrap();
    }
    let first = s
        .claim("w", 5_000, 1_000, accept_all())
        .await
        .unwrap()
        .unwrap();
    s.complete(&first.id, "w", result(), 5_100).await.unwrap();
    let c = s.counts().await.unwrap();
    assert_eq!(
        (c.queued, c.running, c.completed, c.dead, c.cancelled),
        (3, 0, 1, 0, 0),
        "[counts]"
    );
    let all = s.list(None, 100).await.unwrap();
    assert_eq!(
        all.iter().map(|j| j.input.as_str()).collect::<Vec<_>>(),
        vec!["j0", "j1", "j2", "j3"],
        "[list] oldest first"
    );
    assert_eq!(s.list(None, 2).await.unwrap().len(), 2, "[list] limit");
    assert_eq!(
        s.list(Some(JobStatus::Completed), 100).await.unwrap().len(),
        1,
        "[list] by status"
    );
    assert_eq!(
        s.purge(5_100).await.unwrap(),
        0,
        "[purge] cutoff is exclusive"
    );
    assert_eq!(
        s.purge(5_101).await.unwrap(),
        1,
        "[purge] removes finished jobs older than the cutoff"
    );
    assert_eq!(s.counts().await.unwrap().completed, 0);
    assert_eq!(
        s.counts().await.unwrap().queued,
        3,
        "[purge] never touches unfinished jobs"
    );
}

async fn identity_and_metadata_round_trip(s: &impl JobStore) {
    let alice = ruxiq_tools::Principal::anonymous()
        .subject("alice")
        .tenant("acme")
        .grant("reports:read");
    let j = s
        .enqueue(
            NewJob::new("a", "x")
                .principal(&alice)
                .meta("k", "v")
                .timeout_secs(9)
                .tenant("acme"),
            1_000,
        )
        .await
        .unwrap();
    let got = s.get(&j.id).await.unwrap().unwrap();
    assert_eq!(
        got.identity.as_ref().unwrap().subject.as_deref(),
        Some("alice"),
        "[identity]"
    );
    assert_eq!(
        got.identity.unwrap().permissions,
        vec!["reports:read".to_string()]
    );
    assert_eq!(
        (
            got.tenant.as_deref(),
            got.timeout_secs,
            got.metadata["k"].as_str()
        ),
        (Some("acme"), Some(9), Some("v")),
        "[fields]"
    );
}

trait ConcurrentClaims {
    async fn concurrent_claims_never_hand_out_a_job_twice(self);
}

impl<S: JobStore + 'static> ConcurrentClaims for Arc<S> {
    async fn concurrent_claims_never_hand_out_a_job_twice(self) {
        const JOBS: usize = 30;
        for i in 0..JOBS {
            self.enqueue(NewJob::new("a", format!("n{i}")), 1_000)
                .await
                .unwrap();
        }
        let mut tasks = vec![];
        for w in 0..6 {
            let s = self.clone();
            tasks.push(tokio::spawn(async move {
                let mut mine = vec![];
                while let Some(j) = s
                    .claim(&format!("w{w}"), 2_000, 60_000, accept_all())
                    .await
                    .unwrap()
                {
                    mine.push(j.id);
                }
                mine
            }));
        }
        let mut all: Vec<String> = vec![];
        for t in tasks {
            all.extend(t.await.unwrap());
        }
        let total = all.len();
        all.sort();
        all.dedup();
        assert_eq!(
            (total, all.len()),
            (JOBS, JOBS),
            "[concurrency] six workers claiming at once must receive every job exactly once"
        );
    }
}
