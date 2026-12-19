use async_trait::async_trait;
use ruxiq_worker::{
    Counts, Eligible, Job, JobResult, JobStatus, JobStore, Lease, NewJob, QueueError, new_job, ops,
};
use tokio_postgres::Transaction;
use tokio_postgres::types::Json;

use crate::PostgresStore;

type Result<T> = std::result::Result<T, QueueError>;

fn err(e: impl crate::Describe) -> QueueError {
    QueueError::Store(e.describe())
}

fn status_str(s: JobStatus) -> &'static str {
    s.as_str()
}

/// The time the job next needs attention: when it may start, or when its lease ends.
fn due(j: &Job) -> i64 {
    (match j.status {
        JobStatus::Running => j.lease_until_ms.unwrap_or(0),
        _ => j.run_at_ms,
    }) as i64
}

/// Writes the job's current state back (the row must exist or be inserted by `INSERT`).
async fn update(tx: &Transaction<'_>, j: &Job) -> Result<()> {
    tx.execute(
        "UPDATE ruxiq_jobs SET status = $2, priority = $3, due_ms = $4, finished_ms = $5, data = $6 WHERE id = $1",
        &[&j.id, &status_str(j.status), &j.priority, &due(j), &j.finished_ms.map(|t| t as i64), &Json(j)],
    )
    .await
    .map_err(err)?;
    Ok(())
}

/// Locks one job row for the rest of the transaction (waiting if another worker has it) and applies `f`.
async fn modify<T>(
    c: &mut deadpool_postgres::Object,
    id: &str,
    f: impl FnOnce(&mut Job) -> (bool, T),
    missing: T,
) -> Result<T> {
    let tx = c.transaction().await.map_err(err)?;
    let Some(row) = tx
        .query_opt(
            "SELECT data FROM ruxiq_jobs WHERE id = $1 FOR UPDATE",
            &[&id],
        )
        .await
        .map_err(err)?
    else {
        return Ok(missing);
    };
    let mut j: Job = row.get::<_, Json<Job>>(0).0;
    let (changed, out) = f(&mut j);
    if changed {
        update(&tx, &j).await?;
    }
    tx.commit().await.map_err(err)?;
    Ok(out)
}

#[async_trait]
impl JobStore for PostgresStore {
    async fn enqueue(&self, new: NewJob, now_ms: u64) -> Result<Job> {
        let mut c = self.client().await.map_err(err)?;
        let tx = c.transaction().await.map_err(err)?;
        let job = new_job(new, now_ms);
        let inserted = tx
            .query_opt(
                "INSERT INTO ruxiq_jobs (id, status, priority, due_ms, created_ms, finished_ms, idem, data) VALUES ($1, $2, $3, $4, $5, NULL, $6, $7)
                 ON CONFLICT (idem) DO NOTHING RETURNING id",
                &[&job.id, &status_str(job.status), &job.priority, &due(&job), &(job.created_ms as i64), &job.idempotency_key, &Json(&job)],
            )
            .await
            .map_err(err)?;
        let out = if inserted.is_some() {
            job
        } else {
            // the idempotency key already exists: return that job
            let key = job.idempotency_key.clone();
            let row = tx
                .query_one("SELECT data FROM ruxiq_jobs WHERE idem = $1", &[&key])
                .await
                .map_err(err)?;
            row.get::<_, Json<Job>>(0).0
        };
        tx.commit().await.map_err(err)?;
        Ok(out)
    }

    async fn claim(
        &self,
        worker: &str,
        now_ms: u64,
        lease_ms: u64,
        eligible: Eligible,
    ) -> Result<Option<Job>> {
        let mut c = self.client().await.map_err(err)?;
        // candidates, best first, a page at a time and without locking anything: refused jobs at the
        // front (a tenant at its limit, an agent this pool lacks) must not hide claimable ones behind them
        let mut after: Option<(i32, i64, i64, i64)> = None;
        loop {
            let (p, d, cr, o) = match after {
                Some((p, d, cr, o)) => (Some(p), d, cr, o),
                None => (None, 0, 0, 0),
            };
            let page: Vec<(i32, i64, i64, i64, String)> = c
                .query(
                    "SELECT priority, due_ms, created_ms, ord, id FROM ruxiq_jobs
                     WHERE status IN ('queued', 'running') AND due_ms <= $1
                       AND ($2::int IS NULL OR priority < $2
                            OR (priority = $2 AND (due_ms, created_ms, ord) > ($3, $4, $5)))
                     ORDER BY priority DESC, due_ms ASC, created_ms ASC, ord ASC LIMIT 200",
                    &[&(now_ms as i64), &p, &d, &cr, &o],
                )
                .await
                .map_err(err)?
                .into_iter()
                .map(|r| (r.get(0), r.get(1), r.get(2), r.get(3), r.get(4)))
                .collect();
            let Some(last) = page.last() else {
                return Ok(None);
            };
            after = Some((last.0, last.1, last.2, last.3));
            for (.., id) in page {
                let tx = c.transaction().await.map_err(err)?;
                // another worker holding the row means it is being claimed: move on to the next candidate
                let Some(row) = tx
                    .query_opt(
                        "SELECT data FROM ruxiq_jobs WHERE id = $1 FOR UPDATE SKIP LOCKED",
                        &[&id],
                    )
                    .await
                    .map_err(err)?
                else {
                    continue;
                };
                let mut j: Job = row.get::<_, Json<Job>>(0).0;
                if !ops::is_due(&j, now_ms) {
                    continue; // changed since the candidate list was read
                }
                match ops::try_claim(&mut j, worker, now_ms, lease_ms, eligible.as_ref()) {
                    Some(true) => {
                        update(&tx, &j).await?;
                        tx.commit().await.map_err(err)?;
                        return Ok(Some(j));
                    }
                    Some(false) => {
                        update(&tx, &j).await?;
                        tx.commit().await.map_err(err)?;
                    }
                    None => {}
                }
            }
        }
    }

    async fn heartbeat(&self, id: &str, worker: &str, now_ms: u64, lease_ms: u64) -> Result<Lease> {
        let mut c = self.client().await.map_err(err)?;
        modify(
            &mut c,
            id,
            |j| {
                let l = ops::heartbeat(j, worker, now_ms, lease_ms);
                (l != Lease::Lost, l)
            },
            Lease::Lost,
        )
        .await
    }

    async fn complete(
        &self,
        id: &str,
        worker: &str,
        result: JobResult,
        now_ms: u64,
    ) -> Result<bool> {
        let mut c = self.client().await.map_err(err)?;
        modify(
            &mut c,
            id,
            |j| {
                let ok = ops::complete(j, worker, result, now_ms);
                (ok, ok)
            },
            false,
        )
        .await
    }

    async fn fail(
        &self,
        id: &str,
        worker: &str,
        error: &str,
        retry_at_ms: Option<u64>,
        now_ms: u64,
    ) -> Result<bool> {
        let mut c = self.client().await.map_err(err)?;
        modify(
            &mut c,
            id,
            |j| {
                let ok = ops::fail(j, worker, error, retry_at_ms, now_ms);
                (ok, ok)
            },
            false,
        )
        .await
    }

    async fn release(&self, id: &str, worker: &str) -> Result<bool> {
        let mut c = self.client().await.map_err(err)?;
        modify(
            &mut c,
            id,
            |j| {
                let ok = ops::release(j, worker);
                (ok, ok)
            },
            false,
        )
        .await
    }

    async fn finish_cancelled(&self, id: &str, worker: &str, now_ms: u64) -> Result<bool> {
        let mut c = self.client().await.map_err(err)?;
        modify(
            &mut c,
            id,
            |j| {
                let ok = ops::finish_cancelled(j, worker, now_ms);
                (ok, ok)
            },
            false,
        )
        .await
    }

    async fn cancel(&self, id: &str, now_ms: u64) -> Result<bool> {
        let mut c = self.client().await.map_err(err)?;
        modify(
            &mut c,
            id,
            |j| {
                let ok = ops::cancel(j, now_ms);
                (ok, ok)
            },
            false,
        )
        .await
    }

    async fn get(&self, id: &str) -> Result<Option<Job>> {
        let c = self.client().await.map_err(err)?;
        let row = c
            .query_opt("SELECT data FROM ruxiq_jobs WHERE id = $1", &[&id])
            .await
            .map_err(err)?;
        Ok(row.map(|r| r.get::<_, Json<Job>>(0).0))
    }

    async fn list(&self, status: Option<JobStatus>, limit: usize) -> Result<Vec<Job>> {
        let c = self.client().await.map_err(err)?;
        let status = status.map(status_str);
        let rows = c
            .query(
                "SELECT data FROM ruxiq_jobs WHERE ($1::text IS NULL OR status = $1) ORDER BY created_ms ASC, ord ASC LIMIT $2",
                &[&status, &(limit as i64)],
            )
            .await
            .map_err(err)?;
        Ok(rows
            .into_iter()
            .map(|r| r.get::<_, Json<Job>>(0).0)
            .collect())
    }

    async fn counts(&self) -> Result<Counts> {
        let c = self.client().await.map_err(err)?;
        let mut out = Counts::default();
        for r in c
            .query(
                "SELECT status, count(*) FROM ruxiq_jobs GROUP BY status",
                &[],
            )
            .await
            .map_err(err)?
        {
            let (s, n): (String, i64) = (r.get(0), r.get(1));
            match s.as_str() {
                "queued" => out.queued = n as usize,
                "running" => out.running = n as usize,
                "completed" => out.completed = n as usize,
                "dead" => out.dead = n as usize,
                "cancelled" => out.cancelled = n as usize,
                _ => {}
            }
        }
        Ok(out)
    }

    async fn purge(&self, finished_before_ms: u64) -> Result<usize> {
        let c = self.client().await.map_err(err)?;
        Ok(c.execute(
            "DELETE FROM ruxiq_jobs WHERE finished_ms IS NOT NULL AND finished_ms < $1",
            &[&(finished_before_ms as i64)],
        )
        .await
        .map_err(err)? as usize)
    }
}
