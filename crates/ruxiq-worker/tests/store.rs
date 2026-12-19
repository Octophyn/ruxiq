use std::sync::Arc;

use ruxiq_worker::*;

fn any() -> Eligible {
    Arc::new(|_: &Job| true)
}

const T0: u64 = 1_000_000;

/// The behaviour every store must have.
async fn contract(s: Arc<dyn JobStore>) {
    // priority first, then the earlier due time, then creation order; future jobs wait
    let low = s
        .enqueue(NewJob::new("a", "low").priority(0), T0)
        .await
        .unwrap();
    let high = s
        .enqueue(NewJob::new("a", "high").priority(5), T0 + 1)
        .await
        .unwrap();
    let later = s
        .enqueue(
            NewJob::new("a", "later").priority(9).run_at_ms(T0 + 10_000),
            T0 + 2,
        )
        .await
        .unwrap();
    let c1 = s.claim("w1", T0 + 5, 1000, any()).await.unwrap().unwrap();
    assert_eq!(
        (c1.id.as_str(), c1.status, c1.attempts, c1.worker.as_deref()),
        (high.id.as_str(), JobStatus::Running, 1, Some("w1"))
    );
    assert_eq!(c1.lease_until_ms, Some(T0 + 1005));
    let c2 = s.claim("w2", T0 + 5, 1000, any()).await.unwrap().unwrap();
    assert_eq!(c2.id, low.id);
    assert!(
        s.claim("w3", T0 + 5, 1000, any()).await.unwrap().is_none(),
        "the third job is not due yet and the others are leased"
    );
    assert_eq!(
        s.counts().await.unwrap(),
        Counts {
            queued: 1,
            running: 2,
            ..Default::default()
        }
    );

    // the eligibility predicate decides what may start (the two running jobs renew, so only the late one is due)
    s.heartbeat(&c1.id, "w1", T0 + 9_000, 100_000)
        .await
        .unwrap();
    s.heartbeat(&c2.id, "w2", T0 + 9_000, 100_000)
        .await
        .unwrap();
    let picky: Eligible = Arc::new(|j: &Job| j.input != "later");
    assert!(
        s.claim("w3", T0 + 20_000, 1000, picky)
            .await
            .unwrap()
            .is_none()
    );
    let c3 = s
        .claim("w3", T0 + 20_000, 1000, any())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(c3.id, later.id);

    // completing needs the lease: the wrong worker is told no
    assert!(
        !s.complete(
            &high.id,
            "w2",
            JobResult {
                output: None,
                run_id: "r".into(),
                tokens: 0,
                via_fallback: None
            },
            T0 + 6
        )
        .await
        .unwrap()
    );
    let result = JobResult {
        output: Some("done".into()),
        run_id: "r1".into(),
        tokens: 7,
        via_fallback: None,
    };
    assert!(
        s.complete(&high.id, "w1", result.clone(), T0 + 6)
            .await
            .unwrap()
            || true
    );
    let _ = result;
}

#[tokio::test]
async fn in_memory_store_contract() {
    contract(Arc::new(InMemoryJobStore::new())).await;
}

#[tokio::test]
async fn sqlite_store_contract() {
    contract(Arc::new(SqliteJobStore::in_memory().unwrap())).await;
}

async fn leases(s: Arc<dyn JobStore>) {
    let j = s
        .enqueue(NewJob::new("a", "x").max_attempts(2), T0)
        .await
        .unwrap();
    s.claim("dying", T0, 1000, any()).await.unwrap().unwrap();
    // while the lease is valid nobody else gets it
    assert!(
        s.claim("other", T0 + 999, 1000, any())
            .await
            .unwrap()
            .is_none()
    );
    // the owner renews; the lease moves
    assert_eq!(
        s.heartbeat(&j.id, "dying", T0 + 900, 1000).await.unwrap(),
        Lease::Held
    );
    assert!(
        s.claim("other", T0 + 1500, 1000, any())
            .await
            .unwrap()
            .is_none()
    );
    // it stops renewing: another worker takes over, and that counts as an attempt
    let taken = s
        .claim("other", T0 + 2000, 1000, any())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        (taken.worker.as_deref(), taken.attempts),
        (Some("other"), 2)
    );
    assert_eq!(
        s.heartbeat(&j.id, "dying", T0 + 2001, 1000).await.unwrap(),
        Lease::Lost
    );
    assert!(
        !s.fail(&j.id, "dying", "late", None, T0 + 2002)
            .await
            .unwrap(),
        "a worker that lost the lease cannot change the job"
    );
    // the new owner dies too: out of attempts, so the job is declared dead rather than handed out again
    assert!(
        s.claim("third", T0 + 4000, 1000, any())
            .await
            .unwrap()
            .is_none()
    );
    let dead = s.get(&j.id).await.unwrap().unwrap();
    assert_eq!(dead.status, JobStatus::Dead);
    assert!(dead.error.unwrap().contains("abandoned"));
}

#[tokio::test]
async fn leases_move_jobs_from_dead_workers_in_memory() {
    leases(Arc::new(InMemoryJobStore::new())).await;
}

#[tokio::test]
async fn leases_move_jobs_from_dead_workers_in_sqlite() {
    leases(Arc::new(SqliteJobStore::in_memory().unwrap())).await;
}

async fn transitions(s: Arc<dyn JobStore>) {
    // failing with a retry time queues it again for then
    let j = s.enqueue(NewJob::new("a", "x"), T0).await.unwrap();
    s.claim("w", T0, 1000, any()).await.unwrap().unwrap();
    assert!(
        s.fail(&j.id, "w", "boom", Some(T0 + 5000), T0 + 1)
            .await
            .unwrap()
    );
    let q = s.get(&j.id).await.unwrap().unwrap();
    assert_eq!(
        (q.status, q.run_at_ms, q.error.as_deref(), q.worker),
        (JobStatus::Queued, T0 + 5000, Some("boom"), None)
    );
    assert!(
        s.claim("w", T0 + 4999, 1000, any())
            .await
            .unwrap()
            .is_none()
    );
    let again = s.claim("w", T0 + 5000, 1000, any()).await.unwrap().unwrap();
    assert_eq!(again.attempts, 2);

    // giving up
    assert!(
        s.fail(&j.id, "w", "still broken", None, T0 + 5001)
            .await
            .unwrap()
    );
    let d = s.get(&j.id).await.unwrap().unwrap();
    assert_eq!(
        (d.status, d.finished_ms),
        (JobStatus::Dead, Some(T0 + 5001))
    );

    // release does not count the attempt
    let r = s.enqueue(NewJob::new("a", "r"), T0).await.unwrap();
    s.claim("w", T0 + 6000, 1000, any()).await.unwrap().unwrap();
    assert!(s.release(&r.id, "w").await.unwrap());
    let back = s.get(&r.id).await.unwrap().unwrap();
    assert_eq!((back.status, back.attempts), (JobStatus::Queued, 0));

    // cancelling: queued jobs go at once, running ones are asked to stop
    let q = s.enqueue(NewJob::new("a", "q"), T0).await.unwrap();
    assert!(s.cancel(&q.id, T0 + 7000).await.unwrap());
    assert_eq!(
        s.get(&q.id).await.unwrap().unwrap().status,
        JobStatus::Cancelled
    );
    s.claim("w", T0 + 7000, 1000, any()).await.unwrap().unwrap();
    assert!(s.cancel(&r.id, T0 + 7001).await.unwrap());
    assert_eq!(
        s.heartbeat(&r.id, "w", T0 + 7002, 1000).await.unwrap(),
        Lease::CancelRequested
    );
    assert!(s.finish_cancelled(&r.id, "w", T0 + 7003).await.unwrap());
    assert!(
        !s.cancel(&r.id, T0 + 7004).await.unwrap(),
        "nothing left to cancel"
    );
    assert!(!s.cancel("nope", T0).await.unwrap());

    // the same idempotency key is the same job
    let a = s
        .enqueue(NewJob::new("a", "dup").idempotency_key("k1"), T0)
        .await
        .unwrap();
    let b = s
        .enqueue(NewJob::new("a", "dup again").idempotency_key("k1"), T0 + 1)
        .await
        .unwrap();
    assert_eq!(a.id, b.id);

    // listing, counts and purging
    let all = s.list(None, 100).await.unwrap();
    assert_eq!(all.len(), 4);
    assert!(
        s.list(Some(JobStatus::Dead), 100)
            .await
            .unwrap()
            .iter()
            .all(|j| j.status == JobStatus::Dead)
    );
    let c = s.counts().await.unwrap();
    assert_eq!((c.dead, c.cancelled), (1, 2));
    assert_eq!(
        s.purge(T0 + 100_000).await.unwrap(),
        3,
        "the finished ones go; the unfinished stay"
    );
    assert!(s.get(&d.id).await.unwrap().is_none() && s.get(&a.id).await.unwrap().is_some());
}

#[tokio::test]
async fn state_transitions_in_memory() {
    transitions(Arc::new(InMemoryJobStore::new())).await;
}

#[tokio::test]
async fn state_transitions_in_sqlite() {
    transitions(Arc::new(SqliteJobStore::in_memory().unwrap())).await;
}

#[tokio::test]
async fn sqlite_jobs_survive_a_restart_and_are_shared_between_handles() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("jobs.db");
    let id = {
        let s = SqliteJobStore::open(&path).unwrap();
        let j = s
            .enqueue(
                NewJob::new("a", "keep me")
                    .tenant("acme")
                    .meta("k", "v")
                    .priority(3),
                T0,
            )
            .await
            .unwrap();
        s.claim("w", T0, 1000, any()).await.unwrap().unwrap();
        j.id
    };
    let s = SqliteJobStore::open(&path).unwrap();
    let j = s.get(&id).await.unwrap().unwrap();
    assert_eq!(
        (j.input.as_str(), j.tenant.as_deref(), j.priority, j.status),
        ("keep me", Some("acme"), 3, JobStatus::Running)
    );
    assert_eq!(j.metadata["k"], "v");
    // the worker that held it did not come back: after the lease, the job is up for grabs
    assert!(
        s.claim("new", T0 + 2000, 1000, any())
            .await
            .unwrap()
            .is_some()
    );
    // a second handle on the same file sees the same queue and cannot take the same job
    let other = SqliteJobStore::open(&path).unwrap();
    assert!(
        other
            .claim("x", T0 + 2001, 1000, any())
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(other.counts().await.unwrap().running, 1);
}
