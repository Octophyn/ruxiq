use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, Risk, ToolError};
use ruxiq_worker::*;
use serde_json::json;

const EPOCH: u64 = 1_700_000_000_000;

fn clock() -> Arc<dyn Clock> {
    Arc::new(TokioClock::starting_at(EPOCH))
}

fn store() -> Arc<InMemoryJobStore> {
    Arc::new(InMemoryJobStore::new())
}

/// Asks for the `work` tool, then answers once it has a result. It keeps no state, so concurrent jobs cannot disturb each other.
struct WorkThenAnswer {
    answer: &'static str,
}

#[async_trait::async_trait]
impl ruxiq_models::llm::LLM for WorkThenAnswer {
    fn provider(&self) -> &str {
        "test"
    }
    fn model(&self) -> &str {
        "work-then-answer"
    }
    async fn run(
        &self,
        prompt: ruxiq_models::prompt::Prompt,
    ) -> std::result::Result<ruxiq_models::response::ChatResponse, ruxiq_models::error::ModelError>
    {
        let after_tool = prompt
            .history
            .last()
            .is_some_and(|m| m.role == ruxiq_models::prompt::Role::Tool);
        let (text, calls) = if after_tool {
            (self.answer.to_string(), vec![])
        } else {
            (
                String::new(),
                vec![ruxiq_models::tool::ToolCall::new("", "work", json!({}))],
            )
        };
        Ok(
            ruxiq_models::response::ChatResponse::new(text, "work-then-answer")
                .with_tool_calls(calls),
        )
    }
    async fn stream(
        &self,
        prompt: ruxiq_models::prompt::Prompt,
    ) -> std::result::Result<ruxiq_models::response::ChatStream, ruxiq_models::error::ModelError>
    {
        let r = self.run(prompt).await?;
        Ok(Box::pin(futures_util::stream::iter(vec![Ok(
            ruxiq_models::response::StreamChunk::done(Some(r.usage))
                .with_tool_calls(r.tool_calls)
                .with_text(r.text),
        )])))
    }
    async fn run_json(
        &self,
        prompt: ruxiq_models::prompt::Prompt,
        _: serde_json::Value,
    ) -> std::result::Result<ruxiq_models::response::ChatResponse, ruxiq_models::error::ModelError>
    {
        self.run(prompt).await
    }
}
/// An agent whose every run calls a tool that takes `work` (in paused time) and then answers.
fn busy_agent(
    work: Duration,
    live: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
    _runs: usize,
) -> Arc<Agent> {
    let tool = Arc::new(
        FnTool::new("work", "Takes a while", move |_: NoArgs| {
            let (live, peak) = (live.clone(), peak.clone());
            async move {
                let now = live.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                tokio::time::sleep(work).await;
                live.fetch_sub(1, Ordering::SeqCst);
                Ok::<_, ToolError>("worked")
            }
        })
        .timeout(Duration::from_secs(7200)),
    );
    Arc::new(
        Agent::builder(Arc::new(WorkThenAnswer { answer: "finished" }))
            .tool(tool)
            .build()
            .unwrap(),
    )
}

fn quick(text: &str) -> Arc<Agent> {
    Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(
            (0..50).map(|_| Reply::text(text)).collect(),
        )))
        .build()
        .unwrap(),
    )
}

fn failing() -> Arc<Agent> {
    Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(vec![])))
            .build()
            .unwrap(),
    )
}

#[tokio::test(start_paused = true)]
async fn jobs_run_concurrently_up_to_the_worker_count_and_results_are_kept() {
    let (live, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .workers(2)
        .agent(
            "a",
            busy_agent(Duration::from_secs(10), live, peak.clone(), 3),
        )
        .start()
        .unwrap();
    let ids: Vec<_> = futures_util_join(&pool, 3).await;
    for id in &ids {
        let j = pool.wait(id, Duration::from_secs(120)).await.unwrap();
        assert_eq!(j.status, JobStatus::Completed);
        assert!(
            j.result
                .as_ref()
                .unwrap()
                .output
                .as_deref()
                .unwrap()
                .starts_with("finished")
        );
        assert_eq!(j.attempts, 1);
    }
    assert_eq!(
        peak.load(Ordering::SeqCst),
        2,
        "never more than the workers at once"
    );
    assert_eq!(pool.stats().completed, 3);
    assert!(
        pool.enqueue(NewJob::new("nobody", "x"))
            .await
            .unwrap_err()
            .to_string()
            .contains("no agent `nobody`")
    );
}

async fn futures_util_join(pool: &WorkerPool, n: usize) -> Vec<String> {
    let mut ids = vec![];
    for i in 0..n {
        ids.push(
            pool.enqueue(NewJob::new("a", format!("task {i}")))
                .await
                .unwrap()
                .id,
        );
    }
    ids
}

#[tokio::test(start_paused = true)]
async fn higher_priority_jobs_start_first() {
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .workers(1)
        .agent("a", quick("ok"))
        .start()
        .unwrap();
    pool.pause();
    let mut events = pool.subscribe();
    let low = pool
        .enqueue(NewJob::new("a", "low").priority(0))
        .await
        .unwrap();
    let high = pool
        .enqueue(NewJob::new("a", "high").priority(10))
        .await
        .unwrap();
    let mid = pool
        .enqueue(NewJob::new("a", "mid").priority(5))
        .await
        .unwrap();
    pool.resume();
    for j in [&low, &high, &mid] {
        pool.wait(&j.id, Duration::from_secs(30)).await.unwrap();
    }
    let mut order = vec![];
    while let Ok(e) = events.try_recv() {
        if matches!(e.kind, EventKind::Started { .. }) {
            order.push(e.job_id);
        }
    }
    assert_eq!(order, vec![high.id, mid.id, low.id]);
}

#[tokio::test(start_paused = true)]
async fn failures_are_retried_with_growing_delays_then_succeed() {
    let llm = Arc::new(
        ScriptedLlm::new(vec![])
            .then_fail("model down")
            .then_fail("model down")
            .then(Reply::text("finally")),
    );
    // no retry inside the agent, so each failure reaches the pool
    let agent = Arc::new(
        Agent::builder(llm)
            .configure(|c| c.model_retries = 0)
            .build()
            .unwrap(),
    );
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .workers(1)
        .backoff(Backoff {
            base: Duration::from_secs(10),
            factor: 3.0,
            max: Duration::from_secs(600),
        })
        .agent("a", agent)
        .start()
        .unwrap();
    let mut events = pool.subscribe();
    let t0 = pool.now_ms();
    let job = pool
        .enqueue(NewJob::new("a", "x").max_attempts(5))
        .await
        .unwrap();
    let done = pool.wait(&job.id, Duration::from_secs(600)).await.unwrap();
    assert_eq!((done.status, done.attempts), (JobStatus::Completed, 3));
    assert_eq!(done.result.unwrap().output.as_deref(), Some("finally"));
    // waits of 10 s and then 30 s
    assert!(pool.now_ms() - t0 >= 40_000, "{} ms", pool.now_ms() - t0);
    let mut retries = vec![];
    while let Ok(e) = events.try_recv() {
        if let EventKind::Retrying { at_ms, error } = e.kind {
            retries.push((at_ms - t0, error));
        }
    }
    assert_eq!(retries.len(), 2);
    assert!(
        retries[0].0 >= 10_000 && retries[1].0 >= 40_000 - 100,
        "{retries:?}"
    );
    assert!(retries[0].1.contains("model down"));
    assert_eq!(pool.stats().retried, 2);
}

#[tokio::test(start_paused = true)]
async fn exhausted_jobs_are_dead_lettered_and_reported() {
    let dead_seen = Arc::new(Mutex::new(vec![]));
    let d = dead_seen.clone();
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .workers(1)
        .backoff(Backoff {
            base: Duration::from_secs(1),
            factor: 1.0,
            max: Duration::from_secs(1),
        })
        .agent("a", failing())
        .on_dead(move |j| d.lock().unwrap().push((j.id.clone(), j.error.clone())))
        .start()
        .unwrap();
    let job = pool
        .enqueue(NewJob::new("a", "doomed").max_attempts(2))
        .await
        .unwrap();
    let done = pool.wait(&job.id, Duration::from_secs(60)).await.unwrap();
    assert_eq!((done.status, done.attempts), (JobStatus::Dead, 2));
    assert!(
        done.error
            .as_deref()
            .unwrap()
            .contains("ran out of replies"),
        "{:?}",
        done.error
    );
    assert_eq!(dead_seen.lock().unwrap().len(), 1);
    assert_eq!(dead_seen.lock().unwrap()[0].0, job.id);
    assert_eq!(pool.stats().dead, 1);
}

#[tokio::test(start_paused = true)]
async fn a_fallback_agent_gets_one_try_when_the_primary_gives_up() {
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .workers(1)
        .backoff(Backoff {
            base: Duration::from_secs(1),
            factor: 1.0,
            max: Duration::from_secs(1),
        })
        .agent("fancy", failing())
        .agent("simple", quick("simple answer"))
        .fallback("fancy", "simple")
        .start()
        .unwrap();
    let job = pool
        .enqueue(NewJob::new("fancy", "x").max_attempts(2))
        .await
        .unwrap();
    let done = pool.wait(&job.id, Duration::from_secs(60)).await.unwrap();
    assert_eq!(done.status, JobStatus::Completed);
    let r = done.result.unwrap();
    assert_eq!(
        (r.output.as_deref(), r.via_fallback.as_deref()),
        (Some("simple answer"), Some("simple"))
    );
    assert_eq!(pool.stats().fallbacks, 1);
    assert!(
        WorkerPool::builder(store())
            .agent("a", quick("x"))
            .fallback("a", "ghost")
            .start()
            .is_err()
    );
}

#[tokio::test(start_paused = true)]
async fn jobs_that_need_a_person_die_at_once_instead_of_retrying() {
    let tool = Arc::new(
        FnTool::new("wipe", "Deletes", |_: NoArgs| async move {
            Ok::<_, ToolError>("done")
        })
        .risk(Risk::Dangerous),
    );
    let agent = Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(vec![
            Reply::call("wipe", json!({})),
            Reply::text("never"),
        ])))
        .tool(tool)
        .build()
        .unwrap(),
    );
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .agent("a", agent)
        .start()
        .unwrap();
    let job = pool
        .enqueue(NewJob::new("a", "clean").max_attempts(5))
        .await
        .unwrap();
    let done = pool.wait(&job.id, Duration::from_secs(30)).await.unwrap();
    assert_eq!((done.status, done.attempts), (JobStatus::Dead, 1));
    assert!(done.error.unwrap().contains("approval"));
}

#[tokio::test(start_paused = true)]
async fn one_tenant_cannot_take_every_worker() {
    let (live, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .workers(4)
        .per_tenant_limit(2)
        .agent(
            "a",
            busy_agent(Duration::from_secs(20), live, peak.clone(), 6),
        )
        .start()
        .unwrap();
    let mut events = pool.subscribe();
    let mut ids = vec![];
    for i in 0..4 {
        ids.push(
            pool.enqueue(NewJob::new("a", format!("big {i}")).tenant("big-customer"))
                .await
                .unwrap()
                .id,
        );
    }
    let small = pool
        .enqueue(NewJob::new("a", "small").tenant("small-customer"))
        .await
        .unwrap();
    ids.push(small.id.clone());
    tokio::time::sleep(Duration::from_secs(1)).await;
    // two of the big customer's jobs run, and the small customer's job did not have to wait behind the other two
    assert_eq!(pool.stats().running_now, 3);
    assert_eq!(
        pool.get(&small.id).await.unwrap().unwrap().status,
        JobStatus::Running
    );
    for id in &ids {
        pool.wait(id, Duration::from_secs(300)).await.unwrap();
    }
    assert!(peak.load(Ordering::SeqCst) <= 3);
    let mut started = 0;
    while let Ok(e) = events.try_recv() {
        started += matches!(e.kind, EventKind::Started { .. }) as usize;
    }
    assert_eq!(started, 5);
}

#[tokio::test(start_paused = true)]
async fn start_rates_are_limited_per_agent() {
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .workers(4)
        .rate_limit("a", 0.5, 1)
        .agent("a", quick("ok"))
        .start()
        .unwrap();
    let mut events = pool.subscribe();
    let t0 = pool.now_ms();
    let ids = futures_util_join(&pool, 3).await;
    for id in &ids {
        pool.wait(id, Duration::from_secs(60)).await.unwrap();
    }
    let _ = &mut events;
    // one start per two seconds after the first
    assert!(pool.now_ms() - t0 >= 4_000, "{} ms", pool.now_ms() - t0);
    assert_eq!(pool.stats().completed, 3);
}

#[tokio::test(start_paused = true)]
async fn a_failing_agent_is_rested_without_burning_its_jobs_attempts() {
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .workers(2)
        .circuit_breaker(2, Duration::from_secs(60))
        .backoff(Backoff {
            base: Duration::from_secs(1),
            factor: 1.0,
            max: Duration::from_secs(1),
        })
        .agent("a", failing())
        .start()
        .unwrap();
    let mut ids = vec![];
    for i in 0..3 {
        ids.push(
            pool.enqueue(NewJob::new("a", format!("j{i}")).max_attempts(10))
                .await
                .unwrap()
                .id,
        );
    }
    tokio::time::sleep(Duration::from_secs(30)).await;
    let started = pool.stats().started;
    assert!(
        (2..=4).contains(&started),
        "the breaker should have stopped the attempts, but {started} started"
    );
    for id in &ids {
        assert_ne!(
            pool.get(id).await.unwrap().unwrap().status,
            JobStatus::Dead,
            "waiting out the cooldown is not failing"
        );
    }
    // after the cooldown it tries again
    tokio::time::sleep(Duration::from_secs(60)).await;
    assert!(pool.stats().started > started);
}

#[tokio::test(start_paused = true)]
async fn queued_and_running_jobs_can_be_cancelled() {
    let (live, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .workers(1)
        .agent("a", busy_agent(Duration::from_secs(3600), live, peak, 2))
        .start()
        .unwrap();
    let running = pool.enqueue(NewJob::new("a", "long")).await.unwrap();
    let waiting = pool.enqueue(NewJob::new("a", "queued")).await.unwrap();
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(pool.cancel(&waiting.id).await.unwrap());
    assert_eq!(
        pool.get(&waiting.id).await.unwrap().unwrap().status,
        JobStatus::Cancelled
    );
    assert!(pool.cancel(&running.id).await.unwrap());
    let done = pool
        .wait(&running.id, Duration::from_secs(60))
        .await
        .unwrap();
    assert_eq!(done.status, JobStatus::Cancelled);
    assert!(!pool.cancel(&running.id).await.unwrap());
    assert_eq!(pool.stats().cancelled, 1);
}

#[tokio::test(start_paused = true)]
async fn a_long_job_keeps_its_lease_and_runs_exactly_once() {
    let (live, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .workers(3)
        .lease(Duration::from_secs(30))
        .agent(
            "a",
            busy_agent(Duration::from_secs(300), live, peak.clone(), 3),
        )
        .start()
        .unwrap();
    let job = pool.enqueue(NewJob::new("a", "long")).await.unwrap();
    let done = pool.wait(&job.id, Duration::from_secs(1000)).await.unwrap();
    assert_eq!(
        (done.status, done.attempts),
        (JobStatus::Completed, 1),
        "ten lease periods passed but no other worker took it"
    );
    assert_eq!(peak.load(Ordering::SeqCst), 1);
}

#[tokio::test(start_paused = true)]
async fn jobs_left_by_a_dead_worker_are_picked_up_after_the_lease() {
    let s = store();
    let pool_store: Arc<dyn JobStore> = s.clone();
    let c = clock();
    let pool = WorkerPool::builder(pool_store)
        .clock(c.clone())
        .workers(1)
        .lease(Duration::from_secs(30))
        .agent("a", quick("recovered"))
        .start()
        .unwrap();
    // a worker from a process that crashed took this job and never reported back
    pool.pause();
    let job = s
        .enqueue(NewJob::new("a", "orphan").max_attempts(3), c.now_ms())
        .await
        .unwrap();
    let eligible: Eligible = Arc::new(|_: &Job| true);
    s.claim("crashed-process", c.now_ms(), 30_000, eligible)
        .await
        .unwrap()
        .unwrap();
    pool.resume();
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(
        pool.get(&job.id).await.unwrap().unwrap().status,
        JobStatus::Running,
        "the dead worker's lease has not run out yet"
    );
    let done = pool.wait(&job.id, Duration::from_secs(120)).await.unwrap();
    assert_eq!((done.status, done.attempts), (JobStatus::Completed, 2));
    assert_eq!(done.result.unwrap().output.as_deref(), Some("recovered"));
}

#[tokio::test(start_paused = true)]
async fn shutdown_lets_short_jobs_finish_and_hands_back_the_rest() {
    let s = store();
    let (live, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let slow = busy_agent(Duration::from_secs(3600), live.clone(), peak.clone(), 2);
    let fast = busy_agent(Duration::from_secs(2), live, peak, 2);
    let pool = WorkerPool::builder(s.clone())
        .clock(clock())
        .workers(2)
        .agent("slow", slow)
        .agent("fast", fast)
        .start()
        .unwrap();
    let long = pool.enqueue(NewJob::new("slow", "long")).await.unwrap();
    let short = pool.enqueue(NewJob::new("fast", "short")).await.unwrap();
    tokio::time::sleep(Duration::from_secs(1)).await;
    let report = pool.shutdown(Duration::from_secs(10)).await;
    assert_eq!(
        report,
        ShutdownReport {
            finished: 1,
            released: 1
        }
    );
    assert_eq!(
        pool.get(&short.id).await.unwrap().unwrap().status,
        JobStatus::Completed
    );
    let back = pool.get(&long.id).await.unwrap().unwrap();
    assert_eq!(
        (back.status, back.attempts),
        (JobStatus::Queued, 0),
        "handed back without using up an attempt"
    );
    assert_eq!(pool.stats().released, 1);

    // the next process finishes it
    let pool2 = WorkerPool::builder(s.clone())
        .clock(clock())
        .workers(1)
        .agent("slow", quick("picked up"))
        .start()
        .unwrap();
    let done = pool2.wait(&long.id, Duration::from_secs(60)).await.unwrap();
    assert_eq!(done.result.unwrap().output.as_deref(), Some("picked up"));
    // a stopped pool takes no more work
    let late = pool
        .store()
        .enqueue(NewJob::new("fast", "late"), 0)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(
        pool.get(&late.id).await.unwrap().unwrap().status,
        JobStatus::Queued
    );
}

#[tokio::test(start_paused = true)]
async fn pausing_stops_new_work_only() {
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .workers(2)
        .agent("a", quick("ok"))
        .start()
        .unwrap();
    pool.pause();
    assert!(pool.is_paused());
    let job = pool.enqueue(NewJob::new("a", "x")).await.unwrap();
    tokio::time::sleep(Duration::from_secs(10)).await;
    assert_eq!(
        pool.get(&job.id).await.unwrap().unwrap().status,
        JobStatus::Queued
    );
    pool.resume();
    assert_eq!(
        pool.wait(&job.id, Duration::from_secs(10))
            .await
            .unwrap()
            .status,
        JobStatus::Completed
    );
}

#[tokio::test(start_paused = true)]
async fn job_timeouts_stop_runaway_runs() {
    // every model reply asks for the one-hour tool, so every attempt runs away
    let tool = Arc::new(
        FnTool::new("work", "Takes forever", |_: NoArgs| async move {
            tokio::time::sleep(Duration::from_secs(3600)).await;
            Ok::<_, ToolError>("worked")
        })
        .timeout(Duration::from_secs(7200)),
    );
    let agent = Arc::new(
        Agent::builder(Arc::new(WorkThenAnswer { answer: "never" }))
            .tool(tool)
            .build()
            .unwrap(),
    );
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .workers(1)
        .backoff(Backoff {
            base: Duration::from_secs(1),
            factor: 1.0,
            max: Duration::from_secs(1),
        })
        .agent("a", agent)
        .start()
        .unwrap();
    let job = pool
        .enqueue(NewJob::new("a", "slow").timeout_secs(60).max_attempts(2))
        .await
        .unwrap();
    let done = pool.wait(&job.id, Duration::from_secs(600)).await.unwrap();
    assert_eq!((done.status, done.attempts), (JobStatus::Dead, 2));
    assert!(done.error.unwrap().contains("timed out after 60 s"));
}

#[tokio::test(start_paused = true)]
async fn the_agent_acts_for_the_jobs_tenant() {
    let seen = Arc::new(Mutex::new(None));
    let s = seen.clone();
    let tool = Arc::new(FnTool::with_context(
        "whoami",
        "Reports the caller",
        move |ctx: ruxiq_tools::ToolContext, _: NoArgs| {
            let s = s.clone();
            async move {
                *s.lock().unwrap() = Some((
                    ctx.principal.tenant.clone(),
                    ctx.metadata.get("job_id").cloned(),
                ));
                Ok::<_, ToolError>("ok")
            }
        },
    ));
    let agent = Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(vec![
            Reply::call("whoami", json!({})),
            Reply::text("done"),
        ])))
        .tool(tool)
        .build()
        .unwrap(),
    );
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .agent("a", agent)
        .start()
        .unwrap();
    let job = pool
        .enqueue(NewJob::new("a", "who").tenant("acme"))
        .await
        .unwrap();
    pool.wait(&job.id, Duration::from_secs(30)).await.unwrap();
    assert_eq!(
        *seen.lock().unwrap(),
        Some((Some("acme".to_string()), Some(json!(job.id))))
    );
}

#[tokio::test(start_paused = true)]
async fn a_job_can_carry_the_identity_and_permissions_of_its_submitter() {
    let seen = Arc::new(Mutex::new(None));
    let s = seen.clone();
    let tool = Arc::new(
        FnTool::with_context(
            "secret",
            "Needs a permission",
            move |ctx: ruxiq_tools::ToolContext, _: NoArgs| {
                let s = s.clone();
                async move {
                    *s.lock().unwrap() =
                        Some((ctx.principal.subject.clone(), ctx.principal.tenant.clone()));
                    Ok::<_, ToolError>("ok")
                }
            },
        )
        .permission("reports:read"),
    );
    let agent = |replies| {
        Arc::new(
            Agent::builder(Arc::new(ScriptedLlm::new(replies)))
                .tool(tool.clone())
                .build()
                .unwrap(),
        )
    };
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .agent(
            "a",
            agent(vec![Reply::call("secret", json!({})), Reply::text("done")]),
        )
        .agent(
            "b",
            agent(vec![Reply::call("secret", json!({})), Reply::text("done")]),
        )
        .start()
        .unwrap();

    // with the submitter's identity the permissioned tool runs as that user
    let alice = ruxiq_tools::Principal::anonymous()
        .subject("alice")
        .tenant("acme")
        .grant("reports:read");
    let job = pool
        .enqueue(NewJob::new("a", "go").principal(&alice))
        .await
        .unwrap();
    assert_eq!(job.tenant.as_deref(), Some("acme"));
    let done = pool.wait(&job.id, Duration::from_secs(30)).await.unwrap();
    assert_eq!(done.status, JobStatus::Completed);
    assert_eq!(
        *seen.lock().unwrap(),
        Some((Some("alice".to_string()), Some("acme".to_string())))
    );

    // without it the job is an anonymous caller of its tenant and the tool is refused
    *seen.lock().unwrap() = None;
    let job = pool
        .enqueue(NewJob::new("b", "go").tenant("acme"))
        .await
        .unwrap();
    pool.wait(&job.id, Duration::from_secs(30)).await.unwrap();
    assert_eq!(*seen.lock().unwrap(), None, "the tool must not have run");
}

#[tokio::test(start_paused = true)]
async fn a_long_fallback_run_keeps_the_lease_and_runs_once() {
    let (live, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .workers(3)
        .lease(Duration::from_secs(30))
        .agent("fancy", failing())
        .agent(
            "slow",
            busy_agent(Duration::from_secs(300), live, peak.clone(), 3),
        )
        .fallback("fancy", "slow")
        .start()
        .unwrap();
    let job = pool
        .enqueue(NewJob::new("fancy", "x").max_attempts(1))
        .await
        .unwrap();
    let done = pool.wait(&job.id, Duration::from_secs(2000)).await.unwrap();
    assert_eq!(done.status, JobStatus::Completed, "{:?}", done.error);
    assert_eq!(done.result.unwrap().via_fallback.as_deref(), Some("slow"));
    assert_eq!(
        peak.load(Ordering::SeqCst),
        1,
        "the lease lapsed during the fallback run and another worker ran the job again"
    );
    assert_eq!(done.attempts, 1);
}

#[tokio::test(start_paused = true)]
async fn a_fallback_run_can_be_cancelled() {
    let (live, peak) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let pool = WorkerPool::builder(store())
        .clock(clock())
        .workers(1)
        .lease(Duration::from_secs(30))
        .agent("fancy", failing())
        .agent(
            "slow",
            busy_agent(Duration::from_secs(300), live.clone(), peak, 1),
        )
        .fallback("fancy", "slow")
        .start()
        .unwrap();
    let job = pool
        .enqueue(NewJob::new("fancy", "x").max_attempts(1))
        .await
        .unwrap();
    while live.load(Ordering::SeqCst) == 0 {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(pool.cancel(&job.id).await.unwrap());
    let done = pool.wait(&job.id, Duration::from_secs(120)).await.unwrap();
    assert_eq!(done.status, JobStatus::Cancelled);
}
