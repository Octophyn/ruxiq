use std::sync::{Arc, Mutex};
use std::time::Duration;

use ruxiq_agent::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use tokio::sync::mpsc;

fn agent(n: usize) -> (Arc<Agent>, Arc<ScriptedLlm>) {
    let llm = Arc::new(ScriptedLlm::new(
        (0..n).map(|i| Reply::text(format!("done {i}"))).collect(),
    ));
    (Arc::new(Agent::builder(llm.clone()).build().unwrap()), llm)
}

#[tokio::test]
async fn background_run_completes() {
    let (a, _) = agent(1);
    let h = a.spawn("go", RunOptions::default());
    assert!(h.wait().await.unwrap().is_completed());
}

#[tokio::test]
async fn background_run_can_be_cancelled() {
    let (a, _) = agent(1);
    let ctl = RunControl::new();
    ctl.cancel();
    let h = a.spawn("go", RunOptions::new().control(ctl));
    assert_eq!(h.wait().await.unwrap().status, RunStatus::Cancelled);
}

#[tokio::test]
async fn batch_runs_everything_and_isolates_failures() {
    let (a, llm) = agent(3); // a fourth run finds the script exhausted
    let inputs: Vec<String> = (0..4).map(|i| format!("task {i}")).collect();
    let out = a.run_batch(inputs, 2, RunOptions::default()).await;
    assert_eq!(out.len(), 4);
    let done = out
        .iter()
        .filter(|r| r.as_ref().unwrap().is_completed())
        .count();
    let failed = out
        .iter()
        .filter(|r| matches!(r.as_ref().unwrap().status, RunStatus::Failed { .. }))
        .count();
    assert_eq!((done, failed), (3, 1));
    assert_eq!(llm.calls(), 4);
}

#[tokio::test(start_paused = true)]
async fn scheduled_job_runs_repeatedly_then_stops() {
    let (a, _) = agent(3);
    let seen = Arc::new(Mutex::new(vec![]));
    let s = seen.clone();
    let start = tokio::time::Instant::now();
    let job = a.schedule(
        Schedule::every(Duration::from_secs(60)).max_runs(3),
        |n| format!("tick {n}"),
        move |r| s.lock().unwrap().push(r.unwrap().output.unwrap()),
    );
    assert_eq!(job.join().await, 3);
    assert_eq!(seen.lock().unwrap().len(), 3);
    assert!(start.elapsed() >= Duration::from_secs(120));
}

#[tokio::test(start_paused = true)]
async fn one_off_job_waits_for_its_delay() {
    let (a, _) = agent(1);
    let start = tokio::time::Instant::now();
    let job = a.schedule(
        Schedule::once_after(Duration::from_secs(30)),
        |_| "later".into(),
        |_| {},
    );
    assert_eq!(job.join().await, 1);
    assert!(start.elapsed() >= Duration::from_secs(30));
}

#[tokio::test(start_paused = true)]
async fn a_job_can_be_stopped() {
    let (a, _) = agent(10);
    let job = a.schedule(
        Schedule::every(Duration::from_secs(3600)),
        |_| "x".into(),
        |_| {},
    );
    tokio::time::sleep(Duration::from_secs(10)).await;
    job.stop();
    assert!(job.join().await <= 1);
}

#[tokio::test]
async fn events_trigger_runs_and_irrelevant_ones_are_ignored() {
    let (a, _) = agent(2);
    let (tx, rx) = mpsc::channel(8);
    let seen = Arc::new(Mutex::new(0));
    let s = seen.clone();
    let job = a.on_events(
        rx,
        |e: &str| e.starts_with("alert:").then(|| e.to_string()),
        2,
        move |r| {
            assert!(r.unwrap().is_completed());
            *s.lock().unwrap() += 1;
        },
    );
    for e in ["alert: disk full", "noise", "alert: cpu hot"] {
        tx.send(e).await.unwrap();
    }
    drop(tx);
    assert_eq!(job.join().await, 2);
    assert_eq!(*seen.lock().unwrap(), 2);
}
