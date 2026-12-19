//! Background jobs: a queue of agent runs processed by a pool of workers, with retries, per-tenant fairness and
//! graceful shutdown.
//!
//! ```text
//! cargo run -p ruxiq --example worker --features worker
//! ```
//!
//! `InMemoryJobStore` keeps this self-contained; `SqliteJobStore` (included with the `worker` feature) or
//! `PostgresStore` let several processes share one queue and survive crashes (leases return a dead worker's jobs).

use std::time::Duration;

use ruxiq::prelude::*;
use ruxiq::worker::{InMemoryJobStore, NewJob, WorkerPool};
use ruxiq_testkit::{Reply, ScriptedLlm};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(vec![
            Reply::text("report ready");
            10
        ])))
        .name("reporter")
        .build()?,
    );

    let pool = WorkerPool::builder(Arc::new(InMemoryJobStore::new()))
        .agent("reporter", agent)
        .workers(4)
        .start()?;

    let mut jobs = Vec::new();
    for (tenant, week) in [("acme", 1), ("acme", 2), ("globex", 1)] {
        let job = NewJob::new("reporter", format!("Weekly report {week}"))
            .tenant(tenant)
            .max_attempts(3); // failed runs are retried with backoff, then dead-lettered
        jobs.push(pool.enqueue(job).await?);
    }
    for job in &jobs {
        let done = pool.wait(&job.id, Duration::from_secs(10)).await?;
        let output = done
            .result
            .as_ref()
            .and_then(|r| r.output.as_deref())
            .unwrap_or_default();
        println!("{} {:?}: {output}", job.id, done.status);
    }

    let report = pool.shutdown(Duration::from_secs(5)).await; // finishes running jobs, releases the rest
    println!(
        "{} finished, {} released back to the queue",
        report.finished, report.released
    );
    Ok(())
}
