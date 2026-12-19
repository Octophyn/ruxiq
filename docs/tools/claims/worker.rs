//! Claims made by modules/worker.md.
use std::sync::Arc;
use std::time::Duration;

use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_worker::*;

#[test]
fn backoff_defaults_and_growth() {
    let b = Backoff::default();
    assert_eq!((b.base, b.factor, b.max), (Duration::from_secs(1), 2.0, Duration::from_secs(300)));
    assert_eq!(b.delay(1), Duration::from_secs(1));
    assert_eq!(b.delay(2), Duration::from_secs(2));
    assert_eq!(b.delay(3), Duration::from_secs(4));
    assert_eq!(b.delay(20), Duration::from_secs(300), "capped");
}

#[test]
fn new_job_defaults() {
    let j = NewJob::new("a", "x");
    assert_eq!((j.priority, j.max_attempts), (0, 3));
    assert_eq!(NewJob::new("a", "x").max_attempts(0).max_attempts, 1, "never below one attempt");
}

#[test]
fn cron_is_five_fields_in_utc_with_names_ranges_steps() {
    let c = Cron::parse("0 9 * * mon-fri").unwrap();
    // 2025-06-06 is a Friday, 2025-06-07 Saturday, 2025-06-09 Monday
    let fri_8 = utc_ms(2025, 6, 6, 8, 0);
    assert_eq!(c.next_after(fri_8), Some(utc_ms(2025, 6, 6, 9, 0)));
    let fri_9 = utc_ms(2025, 6, 6, 9, 0);
    assert_eq!(c.next_after(fri_9), Some(utc_ms(2025, 6, 9, 9, 0)), "strictly after, skips the weekend");
    let step = Cron::parse("*/15 * * * *").unwrap();
    assert_eq!(step.next_after(utc_ms(2025, 1, 1, 0, 0)), Some(utc_ms(2025, 1, 1, 0, 15)));
    let list = Cron::parse("0,30 12 1 jan *").unwrap();
    assert_eq!(list.next_after(utc_ms(2025, 1, 1, 12, 0)), Some(utc_ms(2025, 1, 1, 12, 30)));
    assert!(Cron::parse("* * * *").is_err(), "four fields");
    assert!(Cron::parse("61 * * * *").is_err());
}

#[test]
fn intervals_are_aligned_to_the_epoch() {
    let s = Schedule::every(Duration::from_secs(900)).unwrap();
    assert_eq!(s.next_after(0), Some(900_000));
    assert_eq!(s.next_after(899_999), Some(900_000));
    assert_eq!(s.next_after(900_000), Some(1_800_000), "strictly after");
    assert!(Schedule::every(Duration::ZERO).is_err());
}

fn agent(replies: Vec<Reply>) -> Arc<Agent> {
    Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(replies))).build().unwrap())
}

#[tokio::test]
async fn idempotency_key_returns_the_existing_job_and_dead_letters_are_listed() {
    let pool = WorkerPool::builder(Arc::new(InMemoryJobStore::new()))
        .agent("ok", agent(vec![Reply::text("done")]))
        .workers(1)
        .poll_interval(Duration::from_millis(10))
        .start()
        .unwrap();
    let a = pool.enqueue(NewJob::new("ok", "x").idempotency_key("k1")).await.unwrap();
    let b = pool.enqueue(NewJob::new("ok", "y").idempotency_key("k1")).await.unwrap();
    assert_eq!(a.id, b.id);
    let done = pool.wait(&a.id, Duration::from_secs(5)).await.unwrap();
    assert_eq!(done.status, JobStatus::Completed);
    assert_eq!(done.result.unwrap().output.as_deref(), Some("done"));

    // unknown agent: fails at once and is dead-lettered without retries
    // the pool refuses to enqueue for an agent it does not run…
    assert!(matches!(pool.enqueue(NewJob::new("ghost", "x")).await, Err(QueueError::Setup(_))));
    // …and a job for an unknown agent that reaches the store another way is left queued for a pool that runs that agent
    let other = pool.store().enqueue(NewJob::new("ghost", "x"), pool.now_ms()).await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(pool.get(&other.id).await.unwrap().unwrap().status, JobStatus::Queued);
    // a failing known agent: the model has no replies left, so the run fails and is retried until attempts run out
    let dead = pool.enqueue(NewJob::new("ok", "again").max_attempts(1)).await.unwrap();
    let d = pool.wait(&dead.id, Duration::from_secs(5)).await.unwrap();
    assert_eq!(d.status, JobStatus::Dead);
    assert_eq!(d.attempts, 1);
    assert_eq!(pool.store().list(Some(JobStatus::Dead), 10).await.unwrap().len(), 1);
    let counts = pool.store().counts().await.unwrap();
    assert_eq!((counts.completed, counts.dead, counts.queued), (1, 1, 1));
    let rep = pool.shutdown(Duration::from_secs(1)).await;
    assert_eq!(rep.released, 0);
}

#[tokio::test]
async fn an_approval_needing_run_fails_the_job_permanently() {
    use ruxiq_tools::{FnTool, NoArgs, Risk, ToolError};
    use serde_json::json;
    let a = Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::call("danger", json!({}))])))
            .tool(Arc::new(FnTool::new("danger", "d", |_: NoArgs| async move { Ok::<_, ToolError>("x") }).risk(Risk::Dangerous)))
            .build()
            .unwrap(),
    );
    let pool = WorkerPool::builder(Arc::new(InMemoryJobStore::new())).agent("a", a).poll_interval(Duration::from_millis(10)).start().unwrap();
    let j = pool.enqueue(NewJob::new("a", "x").max_attempts(5)).await.unwrap();
    let d = pool.wait(&j.id, Duration::from_secs(5)).await.unwrap();
    assert_eq!((d.status, d.attempts), (JobStatus::Dead, 1));
    assert!(d.error.unwrap().contains("approval"));
}

#[tokio::test]
async fn sqlite_store_survives_reopening() {
    let path = std::env::temp_dir().join(format!("jobs-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let id = {
        let s = Arc::new(SqliteJobStore::open(&path).unwrap());
        let pool = WorkerPool::builder(s).agent("a", agent(vec![])).workers(1).start().unwrap();
        pool.pause();
        let j = pool.enqueue(NewJob::new("a", "later").tenant("acme")).await.unwrap();
        j.id
    };
    let s2 = SqliteJobStore::open(&path).unwrap();
    let j = s2.get(&id).await.unwrap().expect("the job survived the restart");
    assert_eq!((j.status, j.tenant.as_deref()), (JobStatus::Queued, Some("acme")));
}
