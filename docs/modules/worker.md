# `ruxiq-worker` — durable job queue, worker pool and scheduler

Run agents **in the background, reliably**: enqueue jobs, have a pool of workers execute them with leases (so a crashed worker's job is picked up by another), retries with
backoff, a dead-letter state, per-tenant fairness, rate limits, circuit breakers, fallbacks, cron schedules, and graceful shutdown. Jobs survive restarts when stored in SQLite,
and several processes can share one store.

- Crate: `ruxiq-worker` · umbrella feature: `worker`
- Depends on: `ruxiq-agent`; `rusqlite` (bundled) with the default feature `sqlite`, which provides `SqliteJobStore`. Turn it off (`default-features = false`) if you only use `InMemoryJobStore` or PostgreSQL.
- CLI: `ruxiq worker`, `ruxiq enqueue`, `ruxiq jobs` (see `cli.md`); config: `queue:` (see `config.md`)
- **Delivery guarantee: at-least-once.** A job interrupted by a crash or lease expiry runs again. Make agent tools idempotent, or use idempotency keys with the systems they touch.

## Contents

1. [Concepts](#concepts)
2. [Quick start](#quick-start)
3. [Jobs](#jobs)
4. [The pool](#the-pool)
5. [Leases and crash recovery](#leases-and-crash-recovery)
6. [Retries, backoff, dead letters, fallbacks](#retries-backoff-dead-letters-fallbacks)
7. [Fairness and protection: tenant limits, rate limits, circuit breaker](#fairness-and-protection)
8. [Scheduling: cron and intervals](#scheduling-cron-and-intervals)
9. [Observing and controlling](#observing-and-controlling)
10. [Shutdown](#shutdown)
11. [Stores and testing](#stores-and-testing)
12. [Errors](#errors)
13. [Production notes](#production-notes)

## Concepts

| Term | Meaning |
|---|---|
| `NewJob` | What to run: agent name, input text, priority, time, attempts, tenant, idempotency key, timeout, metadata. |
| `Job` | A stored job with `status` (`Queued`, `Running`, `Completed`, `Dead`, `Cancelled`), attempts, worker, lease, result/error. |
| `JobStore` | Where jobs live; every operation is atomic and a job is claimed by **at most one worker at a time**. `InMemoryJobStore`, `SqliteJobStore`. |
| `WorkerPool` | N workers that claim jobs and run them on named agents. |
| `Scheduler` | Puts recurring jobs on the queue at the right moments. |

```text
 enqueue ─► [ Queued ] ─claim(lease)─► [ Running ] ─► [ Completed ]
               ▲   │                       │  fail (attempts left)  → Queued again after backoff
               │   └─ cancel ─► Cancelled  │  fail (no attempts)    → Dead  (dead-letter; on_dead callback)
               └── lease expired / worker crashed: another worker claims it
```

## Quick start

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_worker::{NewJob, SqliteJobStore, WorkerPool};

let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("report done")]))).build()?);
let store = Arc::new(SqliteJobStore::open("jobs.db")?);          // share this file between processes

let pool = WorkerPool::builder(store)
    .agent("reporter", agent)
    .workers(4)
    .start()?;                                                   // call inside a Tokio runtime

let job = pool.enqueue(NewJob::new("reporter", "Build the weekly report").tenant("acme").max_attempts(3)).await?;
let done = pool.wait(&job.id, Duration::from_secs(60)).await?;
println!("{:?}: {:?}", done.status, done.result.as_ref().and_then(|r| r.output.as_deref()));

let report = pool.shutdown(Duration::from_secs(30)).await;       // graceful
println!("{} finished, {} released back to the queue", report.finished, report.released);
```

## Jobs

`NewJob::new(agent, input)` plus:

| Builder | Meaning |
|---|---|
| `.priority(i32)` | Higher runs first (default 0); ties by creation order. |
| `.run_at_ms(epoch_ms)` | Not before this time (delayed jobs). |
| `.max_attempts(n)` | Total attempts including the first (default 3; 1 = never retry). |
| `.tenant(t)` | For fairness limits and tenant context. |
| `.idempotency_key(k)` | Enqueueing the same key again returns the **existing job** instead of adding one — safe retries of the enqueue call itself. |
| `.timeout_secs(s)` | Stop the run after this long (overrides the pool default). |
| `.principal(&Principal)` | Run as this identity (subject, tenant, permissions); see *Identity* below. |
| `.meta(k, v)` | Metadata passed to the run (`ToolContext::metadata`), plus `job_id`. |

`JobResult { output, run_id, tokens, via_fallback }` is stored on completed jobs. `Job.error` holds the last failure.

**Identity:** by default a job runs as `Principal::anonymous()` — with `.tenant(t)` when the job has a tenant. To run as the user (or service) that submitted it, use `NewJob::principal(&principal)`: it stores the principal's subject, tenant (also used for fairness limits) and permissions with the job, and the worker's agent runs tools as exactly that identity. Only enqueue identities your own code has authenticated — the queue trusts what is written to it. `JobIdentity` is the stored form. Jobs enqueued without it (including every job from `ruxiq enqueue`, which takes only `--tenant`) run as an anonymous caller of their tenant and can use only tools that require no permission, so for those carry what you need (user id, record ids) in the input or `meta` and let trusted tools resolve authority themselves.

## The pool

`WorkerPool::builder(store)` then:

| Builder | Default | Meaning |
|---|---|---|
| `.agent(name, Arc<Agent>)` | — | Agents jobs may name. `pool.enqueue` for any other agent is refused (`QueueError::Setup`); a job for an agent this pool does not run (written by another process sharing the store) is **left queued** for a pool that does — it is never claimed or failed here. |
| `.workers(n)` | 4 | Jobs running at once. |
| `.poll_interval(d)` | 200 ms | How often idle workers look for work (they are also woken by enqueues in the same process). |
| `.lease(d)` | 30 s | See below. |
| `.backoff(Backoff { base, factor, max })` | 1 s × 2ⁿ, max 5 min | Wait before the next attempt. |
| `.per_tenant_limit(n)` | none | At most `n` jobs of one tenant at once. |
| `.rate_limit(agent, per_second, burst)` | none | Cap job *starts* per agent. |
| `.circuit_breaker(threshold, cooldown)` | off | After `threshold` consecutive failures, an agent's jobs wait `cooldown`. |
| `.fallback(primary, fallback)` | none | When `primary`'s job runs out of attempts, try once with `fallback`. |
| `.default_timeout(d)` | none | Stop any job running longer than this. |
| `.on_dead(\|job\| …)` | none | Called for every job that dies. |
| `.clock(Arc<dyn Clock>)` | system | Inject time for tests. |

`WorkerPool` methods: `enqueue`, `get`, `wait(id, timeout)`, `cancel(id)`, `subscribe()` (events), `stats()`, `pause()` / `resume()` / `is_paused()`, `store()`, `now_ms()`, `shutdown(grace)`.

## Leases and crash recovery

A claimed job carries a **lease** (default 30 s) that its worker renews (heartbeat) every third of it. If the worker dies, the lease expires and another worker claims the job and runs it again; a worker that wakes up *after* losing its lease discovers it on its next
heartbeat and stops (the `Lease` result tells it). Choose the lease longer than your worst-case pause (GC, network blip) but short enough to recover quickly. Jobs that ran when the process was killed are therefore not lost — and may run **twice**, hence the idempotency advice above.

## Retries, backoff, dead letters, fallbacks

- A failing run (model error, tool failure that ends the run `Failed`, timeout, panic) is retried after `Backoff::delay(attempts)` until `max_attempts`; then the job is **Dead** and `on_dead` fires. Only a `Completed` run completes the job. `Failed` and other stops are retried; runs that end `waiting_approval` (a background job cannot wait for a person) or `limit_reached` fail **permanently** with a message saying so.
- Permanent problems (approval needed, limit reached) skip retries.
- **Fallback agent:** `.fallback("primary", "cheap")` gives a job one final attempt with another agent (`JobResult::via_fallback` records it). The fallback runs on the same worker under the same lease (renewed as usual), so no other worker takes the job meanwhile, and `cancel`, timeouts and `shutdown` reach it like any run. Useful for "premium model down → local model".
- Inspect dead jobs: `store.list(Some(JobStatus::Dead), 50)`; re-enqueue after fixing the cause; `store.purge(finished_before_ms)` removes old finished jobs.

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_worker::{Backoff, InMemoryJobStore, JobStatus, WorkerPool};

let a = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).build()?);
let pool = WorkerPool::builder(Arc::new(InMemoryJobStore::new()))
    .agent("primary", a.clone())
    .agent("cheap", a)
    .fallback("primary", "cheap")
    .backoff(Backoff { base: Duration::from_secs(2), factor: 3.0, max: Duration::from_secs(600) })
    .on_dead(|job| eprintln!("job {} for {} died: {:?}", job.id, job.agent, job.error))
    .start()?;
let dead = pool.store().list(Some(JobStatus::Dead), 20).await?;
println!("{} dead jobs", dead.len());
```

## Fairness and protection

- **Per-tenant limit** stops one customer from occupying every worker (`per_tenant_limit(3)` with 8 workers).
- **Rate limit** per agent smooths calls to a quota-limited model: `rate_limit("support", 2.0, 5)`.
- **Circuit breaker** stops hammering a failing dependency: after 5 consecutive failures of an agent, its jobs wait the cooldown, then probe again.
- Throttled jobs stay `Queued` and are skipped in favour of eligible ones — no head-of-line blocking, however long the refused backlog: the stores page through every due job in claim order (checked by `conformance::job_store`).

## Scheduling: cron and intervals

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_worker::{InMemoryJobStore, NewJob, Schedule, Scheduler};

let store = Arc::new(InMemoryJobStore::new());
let scheduler = Scheduler::new(store)
    .add("digest", Schedule::cron("0 9 * * mon-fri")?, NewJob::new("reporter", "Daily digest").tenant("acme"))
    .add_no_overlap("sync", Schedule::every(Duration::from_secs(900))?, NewJob::new("syncer", "Sync accounts"))   // skip an occurrence while the previous is queued/running
    .start();
// ... on shutdown:
scheduler.stop().await;
```

- **Cron** is five fields (`minute hour day-of-month month day-of-week`), **UTC**, supporting `*`, numbers, ranges `a-b`, steps `*/n` and `a-b/n`, lists, and `jan`/`mon` names. `Cron::parse`, `next_after(ms)`.
- **Intervals** are aligned to the epoch, so every process computes the same moments.
- **Several scheduler processes are safe**: each occurrence uses a deterministic idempotency key, so the store keeps one job per (schedule, moment). Run the scheduler in every instance for availability.
- Missed occurrences while the whole fleet was down are not back-filled; if you need that, enqueue catch-up jobs yourself.
- Clock steps are handled: a jump forward (a suspended host) skips the missed occurrences rather than enqueueing a burst; a step back (an NTP correction) re-aims at the next occurrence on the new clock instead of stalling until the old one comes round.

## Observing and controlling

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_worker::{EventKind, InMemoryJobStore, WorkerPool};

let pool = WorkerPool::builder(Arc::new(InMemoryJobStore::new()))
    .agent("a", Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).build()?))
    .start()?;

let mut events = pool.subscribe();
tokio::spawn(async move {
    while let Ok(e) = events.recv().await {
        match e.kind {
            EventKind::Started { attempt } => println!("{} started (attempt {attempt})", e.job_id),
            EventKind::Retrying { at_ms, error } => println!("{} retrying at {at_ms}: {error}", e.job_id),
            EventKind::Dead { error } => eprintln!("{} DEAD: {error}", e.job_id),
            other => println!("{} {:?}", e.job_id, other),
        }
    }
});

let s = pool.stats();   // started, completed, retried, dead, cancelled, released, fallbacks, running_now
println!("{} running, {} dead", s.running_now, s.dead);
let counts = pool.store().counts().await?;                // queued / running / completed / dead / cancelled
println!("{counts:?}");
pool.pause();    // stop taking new jobs (running ones finish): drain before a deploy, or degrade deliberately
pool.resume();
pool.cancel("job_id").await?;   // queued → cancelled at once; running → stopped at its next heartbeat
```

Export `stats()` and `counts()` as metrics (queue depth and oldest-queued age are the numbers to alert on).

## Shutdown

`pool.shutdown(grace)`: stop claiming, let running jobs finish for up to `grace`, then stop the rest and **release** their jobs back to the queue (so another worker retries them without waiting for the lease). `ShutdownReport { finished, released, … }`. Call it on SIGTERM with a grace shorter than your orchestrator's kill timeout.

## Stores and testing

| Store | Use |
|---|---|
| `InMemoryJobStore` | Tests, single-process work that may be lost. |
| `SqliteJobStore::open(path)` | Durable; many processes **on one host** may share one file (each claim is a transaction). Good to thousands of jobs/minute. `in_memory()` for tests. |
| `PostgresStore` (`ruxiq-store-postgres`) | Many workers on many hosts over one database (`FOR UPDATE SKIP LOCKED` claims). See `store-postgres.md`. |

Implement `JobStore` (enqueue with idempotency, claim with an eligibility predicate, heartbeat, complete, fail, release, cancel, get, list, counts, purge) for other databases; the public state-transition functions `ruxiq_worker::ops` define the semantics, and `ruxiq_testkit::conformance::job_store` is the behaviour suite every store must pass (it runs against the in-memory, SQLite and Postgres stores).

Time is injectable: `.clock(Arc::new(TokioClock::starting_at(1_700_000_000_000)))` follows Tokio's paused clock, so tests of backoff, leases and schedules run instantly with `#[tokio::test(start_paused = true)]`.

## Errors

`QueueError`: `Store(msg)`, `NotFound(id)`, `Schedule(msg)` (bad cron/interval), `Setup(msg)` (no agents, zero workers), `Timeout` (`wait` expired — the job may still finish).

## Production notes

- **Idempotent work.** At-least-once is the contract. Give side-effecting tools idempotency keys derived from `job_id` (available in run metadata).
- **Approvals and queues don't mix.** A run that stops `waiting_approval` fails the job permanently; avoid approval-requiring tools on queue agents, or use `ruxiq-workflow` for approval-bearing processes (it persists and resumes).
- **Size leases and timeouts together**: `default_timeout` < your orchestrator's patience; `lease` > worst-case stall; both well under any job's legitimate duration only if jobs heartbeat (they do, automatically).
- **Dead-letter hygiene**: alert on `on_dead`, review dead jobs, purge old finished ones on a schedule.
- **Scale horizontally** by running more processes against the same store; use `per_tenant_limit` and `rate_limit` to protect shared quotas.
- **Back-pressure**: bound enqueue rate at the producer (check `counts().queued`), because an unbounded queue just moves the outage.
- **Backups**: a SQLite jobs file is state — put it on durable storage and back it up, or accept losing queued work.
