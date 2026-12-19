use std::sync::Arc;
use std::time::Duration;

use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_worker::*;

fn next(expr: &str, after: u64) -> u64 {
    Cron::parse(expr).unwrap().next_after(after).unwrap()
}

#[test]
fn cron_finds_the_next_matching_minute() {
    let t = |y, mo, d, h, mi| utc_ms(y, mo, d, h, mi);
    // every quarter hour
    assert_eq!(
        next("*/15 * * * *", t(2025, 3, 10, 10, 7)),
        t(2025, 3, 10, 10, 15)
    );
    assert_eq!(
        next("*/15 * * * *", t(2025, 3, 10, 10, 45)),
        t(2025, 3, 10, 11, 0),
        "strictly after: 10:45 itself does not count"
    );
    // weekdays at nine (2025-01-10 is a Friday)
    assert_eq!(
        next("0 9 * * mon-fri", t(2025, 1, 10, 9, 0)),
        t(2025, 1, 13, 9, 0)
    );
    assert_eq!(
        next("0 9 * * 1-5", t(2025, 1, 10, 8, 59)),
        t(2025, 1, 10, 9, 0)
    );
    // month and year rollover
    assert_eq!(
        next("30 23 31 12 *", t(2025, 1, 1, 0, 0)),
        t(2025, 12, 31, 23, 30)
    );
    assert_eq!(next("0 0 1 1 *", t(2025, 6, 1, 0, 0)), t(2026, 1, 1, 0, 0));
    // a leap day only exists every fourth year
    assert_eq!(
        next("30 2 29 2 *", t(2025, 1, 1, 0, 0)),
        t(2028, 2, 29, 2, 30)
    );
    // day-of-month OR day-of-week when both are given: the 13th, and every Friday
    let mut at = t(2025, 1, 1, 0, 0);
    let mut days = vec![];
    for _ in 0..4 {
        at = next("0 0 13 * fri", at);
        days.push(at);
    }
    assert_eq!(
        days,
        vec![
            t(2025, 1, 3, 0, 0),
            t(2025, 1, 10, 0, 0),
            t(2025, 1, 13, 0, 0),
            t(2025, 1, 17, 0, 0)
        ]
    );
    // lists, ranges with steps, names, shorthands
    assert_eq!(
        next("0,30 8-10/2 * * *", t(2025, 5, 5, 8, 30)),
        t(2025, 5, 5, 10, 0)
    );
    assert_eq!(
        next("0 12 * jun,jul *", t(2025, 1, 1, 0, 0)),
        t(2025, 6, 1, 12, 0)
    );
    assert_eq!(next("@daily", t(2025, 2, 28, 5, 0)), t(2025, 3, 1, 0, 0));
    assert_eq!(next("@hourly", t(2025, 2, 28, 5, 0)), t(2025, 2, 28, 6, 0));
    assert_eq!(
        next("@weekly", t(2025, 1, 1, 0, 0)),
        t(2025, 1, 5, 0, 0),
        "Sunday"
    );
    assert_eq!(
        next("0 0 * * 7", t(2025, 1, 1, 0, 0)),
        t(2025, 1, 5, 0, 0),
        "7 is Sunday too"
    );
    assert_eq!(
        next("5/20 * * * *", t(2025, 1, 1, 0, 0)),
        t(2025, 1, 1, 0, 5)
    );
    assert_eq!(utc_ms(1970, 1, 1, 0, 0), 0);
}

#[test]
fn bad_expressions_say_what_is_wrong() {
    for (expr, needle) in [
        ("* * * *", "5 fields"),
        ("61 * * * *", "outside 0-59"),
        ("* 24 * * *", "outside 0-23"),
        ("* * 0 * *", "outside 1-31"),
        ("* * * 13 *", "outside 1-12"),
        ("*/0 * * * *", "step of 0"),
        ("a * * * *", "not a valid value"),
        ("5-2 * * * *", "outside"),
        ("*/x * * * *", "not a number"),
    ] {
        let e = Cron::parse(expr).unwrap_err().to_string();
        assert!(e.contains(needle), "{expr}: {e}");
    }
    assert!(Schedule::every(Duration::from_millis(10)).is_err());
}

const EPOCH: u64 = 1_700_000_000_000;

fn clock() -> Arc<dyn Clock> {
    Arc::new(TokioClock::starting_at(EPOCH))
}

fn pool(store: Arc<InMemoryJobStore>) -> WorkerPool {
    let agent = Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(
            (0..50)
                .map(|i| Reply::text(format!("report {i}")))
                .collect(),
        )))
        .build()
        .unwrap(),
    );
    WorkerPool::builder(store)
        .clock(clock())
        .workers(2)
        .agent("reporter", agent)
        .start()
        .unwrap()
}

#[tokio::test(start_paused = true)]
async fn a_schedule_puts_jobs_on_the_queue_at_the_right_times() {
    let store = Arc::new(InMemoryJobStore::new());
    let pool = pool(store.clone());
    let sched = Scheduler::new(store.clone())
        .clock(clock())
        .add(
            "tick",
            Schedule::every(Duration::from_secs(10)).unwrap(),
            NewJob::new("reporter", "make the report").tenant("acme"),
        )
        .start();
    tokio::time::sleep(Duration::from_secs(35)).await;
    sched.stop().await;
    let jobs = store.list(None, 100).await.unwrap();
    assert_eq!(jobs.len(), 3, "35 seconds hold three ten-second boundaries");
    // each occurrence knows which schedule and which moment it was for, and ran
    for j in &jobs {
        assert_eq!(j.metadata["schedule"], "tick");
        assert_eq!(j.run_at_ms % 10_000, 0, "aligned to the interval");
        assert_eq!(j.tenant.as_deref(), Some("acme"));
        assert_eq!(
            pool.wait(&j.id, Duration::from_secs(30))
                .await
                .unwrap()
                .status,
            JobStatus::Completed
        );
    }
    let times: Vec<u64> = jobs.iter().map(|j| j.run_at_ms).collect();
    assert_eq!(times[1] - times[0], 10_000);
    assert_eq!(times[2] - times[1], 10_000);
}

#[tokio::test(start_paused = true)]
async fn several_schedulers_on_one_queue_enqueue_each_occurrence_once() {
    let store = Arc::new(InMemoryJobStore::new());
    let make = |store: Arc<InMemoryJobStore>| {
        Scheduler::new(store)
            .clock(clock())
            .add(
                "nightly",
                Schedule::every(Duration::from_secs(10)).unwrap(),
                NewJob::new("reporter", "x"),
            )
            .start()
    };
    let (a, b, c) = (
        make(store.clone()),
        make(store.clone()),
        make(store.clone()),
    );
    tokio::time::sleep(Duration::from_secs(35)).await;
    for s in [a, b, c] {
        s.stop().await;
    }
    assert_eq!(
        store.counts().await.unwrap().queued,
        3,
        "three processes, three occurrences"
    );
}

#[tokio::test(start_paused = true)]
async fn an_occurrence_can_be_skipped_while_the_last_one_is_unfinished() {
    let store = Arc::new(InMemoryJobStore::new()); // no pool: nothing ever finishes
    let sched = Scheduler::new(store.clone())
        .clock(clock())
        .add_no_overlap(
            "slow",
            Schedule::every(Duration::from_secs(10)).unwrap(),
            NewJob::new("reporter", "x"),
        )
        .start();
    tokio::time::sleep(Duration::from_secs(55)).await;
    sched.stop().await;
    assert_eq!(
        store.counts().await.unwrap().queued,
        1,
        "one is waiting; the later occurrences were skipped"
    );
}

#[tokio::test(start_paused = true)]
async fn cron_schedules_fire_on_their_minutes() {
    let store = Arc::new(InMemoryJobStore::new());
    // the test clock starts at a round figure; find the next two multiples of 5 minutes ourselves
    let first = next("*/5 * * * *", EPOCH);
    let sched = Scheduler::new(store.clone())
        .clock(clock())
        .add(
            "five",
            Schedule::cron("*/5 * * * *").unwrap(),
            NewJob::new("reporter", "x"),
        )
        .start();
    tokio::time::sleep(Duration::from_millis(first - EPOCH + 5 * 60_000 + 1_000)).await;
    sched.stop().await;
    let times: Vec<u64> = store
        .list(None, 10)
        .await
        .unwrap()
        .iter()
        .map(|j| j.run_at_ms)
        .collect();
    assert_eq!(times, vec![first, first + 300_000]);
}

/// Tokio time plus an offset the test can step.
struct Stepped {
    inner: TokioClock,
    offset: std::sync::atomic::AtomicI64,
}

impl Clock for Stepped {
    fn now_ms(&self) -> u64 {
        (self.inner.now_ms() as i64 + self.offset.load(std::sync::atomic::Ordering::SeqCst)) as u64
    }
}

#[tokio::test(start_paused = true)]
async fn a_clock_stepped_back_does_not_stall_the_schedule() {
    let store = Arc::new(InMemoryJobStore::new());
    let clock = Arc::new(Stepped {
        inner: TokioClock::starting_at(EPOCH),
        offset: Default::default(),
    });
    let sched = Scheduler::new(store.clone())
        .clock(clock.clone())
        .add(
            "tick",
            Schedule::every(Duration::from_secs(10)).unwrap(),
            NewJob::new("reporter", "make the report"),
        )
        .start();
    tokio::time::sleep(Duration::from_secs(25)).await;
    assert_eq!(store.list(None, 100).await.unwrap().len(), 2);
    // an NTP correction steps the clock back an hour
    clock
        .offset
        .store(-3_600_000, std::sync::atomic::Ordering::SeqCst);
    tokio::time::sleep(Duration::from_secs(30)).await;
    sched.stop().await;
    assert_eq!(
        store.list(None, 100).await.unwrap().len(),
        5,
        "the schedule keeps firing on the new clock instead of waiting an hour"
    );
}
