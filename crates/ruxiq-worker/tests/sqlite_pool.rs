//! The pool on a real SQLite file with the real clock: durability and sharing between pools.
use std::sync::Arc;
use std::time::Duration;

use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_worker::*;

fn agent(tag: &'static str) -> Arc<Agent> {
    Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(
            (0..100)
                .map(|i| Reply::text(format!("{tag} {i}")))
                .collect(),
        )))
        .build()
        .unwrap(),
    )
}

#[tokio::test]
async fn two_pools_sharing_a_file_run_every_job_exactly_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("queue.db");
    let store_a: Arc<dyn JobStore> = Arc::new(SqliteJobStore::open(&path).unwrap());
    let store_b: Arc<dyn JobStore> = Arc::new(SqliteJobStore::open(&path).unwrap());
    let a = WorkerPool::builder(store_a)
        .workers(2)
        .poll_interval(Duration::from_millis(20))
        .agent("w", agent("a"))
        .start()
        .unwrap();
    let b = WorkerPool::builder(store_b)
        .workers(2)
        .poll_interval(Duration::from_millis(20))
        .agent("w", agent("b"))
        .start()
        .unwrap();
    let mut ids = vec![];
    for i in 0..12 {
        ids.push(
            a.enqueue(NewJob::new("w", format!("job {i}")))
                .await
                .unwrap()
                .id,
        );
    }
    for id in &ids {
        let j = a.wait(id, Duration::from_secs(20)).await.unwrap();
        assert_eq!(
            (j.status, j.attempts),
            (JobStatus::Completed, 1),
            "{}",
            j.input
        );
    }
    let (sa, sb) = (a.stats().completed, b.stats().completed);
    assert_eq!(sa + sb, 12, "no job ran twice");
    a.shutdown(Duration::from_secs(1)).await;
    b.shutdown(Duration::from_secs(1)).await;
}

#[tokio::test]
async fn queued_work_survives_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("queue.db");
    let id = {
        let store: Arc<dyn JobStore> = Arc::new(SqliteJobStore::open(&path).unwrap());
        // no pool is started: the process "dies" with the job still queued
        let now = SystemClock.now_ms();
        store
            .enqueue(NewJob::new("w", "remember me").tenant("acme"), now)
            .await
            .unwrap()
            .id
    };
    let store: Arc<dyn JobStore> = Arc::new(SqliteJobStore::open(&path).unwrap());
    let pool = WorkerPool::builder(store)
        .workers(1)
        .poll_interval(Duration::from_millis(20))
        .agent("w", agent("after restart"))
        .start()
        .unwrap();
    let j = pool.wait(&id, Duration::from_secs(10)).await.unwrap();
    assert_eq!(j.status, JobStatus::Completed);
    assert!(
        j.result
            .unwrap()
            .output
            .unwrap()
            .starts_with("after restart")
    );
    pool.shutdown(Duration::from_secs(1)).await;
}
