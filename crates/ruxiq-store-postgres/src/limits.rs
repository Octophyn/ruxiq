use std::time::Duration;

use async_trait::async_trait;
use ruxiq_tools::RateLimit;
use ruxiq_tools::limit::{Admission, BreakerConfig, LimitError, Outcome, RateLimitBackend};

use crate::{Describe, PgError, PostgresStore};

fn err(e: tokio_postgres::Error) -> LimitError {
    LimitError::new(e.describe())
}

fn secs(d: Duration) -> f64 {
    d.as_secs_f64()
}

/// How long a refused trial call is told to wait while another one is in flight.
const TRIAL_BUSY: Duration = Duration::from_millis(100);

/// Token buckets and circuit breakers shared by every process using the database. Times come from the database's
/// clock, so hosts with skewed clocks agree.
#[async_trait]
impl RateLimitBackend for PostgresStore {
    async fn acquire(&self, key: &str, limit: RateLimit) -> Result<Admission, LimitError> {
        let burst = f64::from(limit.burst.max(1));
        let rate = limit.per_second.max(1e-6);
        let mut c = self.client().await.map_err(LimitError::new)?;
        let tx = c.transaction().await.map_err(err)?;
        tx.execute(
            "INSERT INTO ruxiq_rate_buckets (key, tokens, at) VALUES ($1, $2, clock_timestamp()) ON CONFLICT (key) DO NOTHING",
            &[&key, &burst],
        )
        .await
        .map_err(err)?;
        let row = tx
            .query_one(
                "SELECT tokens, extract(epoch FROM clock_timestamp())::float8, extract(epoch FROM at)::float8
                 FROM ruxiq_rate_buckets WHERE key = $1 FOR UPDATE",
                &[&key],
            )
            .await
            .map_err(err)?;
        let (tokens, now, at): (f64, f64, f64) = (row.get(0), row.get(1), row.get(2));
        let mut tokens = (tokens + (now - at).max(0.0) * rate).min(burst);
        let admission = if tokens >= 1.0 {
            tokens -= 1.0;
            Admission::Granted
        } else {
            Admission::Wait(Duration::from_secs_f64((1.0 - tokens) / rate))
        };
        tx.execute(
            "UPDATE ruxiq_rate_buckets SET tokens = $2, at = to_timestamp($3) WHERE key = $1",
            &[&key, &tokens, &now],
        )
        .await
        .map_err(err)?;
        tx.commit().await.map_err(err)?;
        Ok(admission)
    }

    async fn breaker_allow(
        &self,
        key: &str,
        config: BreakerConfig,
    ) -> Result<Admission, LimitError> {
        let cooldown = secs(config.cooldown);
        let select = "SELECT extract(epoch FROM clock_timestamp() - opened_at)::float8,
                             extract(epoch FROM trial_until - clock_timestamp())::float8
                      FROM ruxiq_breakers WHERE key = $1";
        let c = self.client().await.map_err(LimitError::new)?;
        // the common case, a closed circuit, needs no lock
        let Some(row) = c.query_opt(select, &[&key]).await.map_err(err)? else {
            return Ok(Admission::Granted);
        };
        let Some(open_for) = row.get::<_, Option<f64>>(0) else {
            return Ok(Admission::Granted);
        };
        if open_for < cooldown {
            return Ok(Admission::Wait(Duration::from_secs_f64(
                cooldown - open_for,
            )));
        }
        drop(c);
        let mut c = self.client().await.map_err(LimitError::new)?;
        let tx = c.transaction().await.map_err(err)?;
        let row = tx
            .query_opt(&format!("{select} FOR UPDATE"), &[&key])
            .await
            .map_err(err)?;
        let admission = match row {
            None => Admission::Granted,
            Some(row) => match (row.get::<_, Option<f64>>(0), row.get::<_, Option<f64>>(1)) {
                (None, _) => Admission::Granted,
                (Some(open), _) if open < cooldown => {
                    Admission::Wait(Duration::from_secs_f64(cooldown - open))
                }
                // another process is making the trial call
                (Some(_), Some(left)) if left > 0.0 => Admission::Wait(TRIAL_BUSY),
                (Some(_), _) => {
                    tx.execute(
                        "UPDATE ruxiq_breakers SET trial_until = clock_timestamp() + make_interval(secs => $2) WHERE key = $1",
                        &[&key, &cooldown],
                    )
                    .await
                    .map_err(err)?;
                    Admission::Granted
                }
            },
        };
        tx.commit().await.map_err(err)?;
        Ok(admission)
    }

    async fn breaker_record(
        &self,
        key: &str,
        outcome: Outcome,
        config: BreakerConfig,
    ) -> Result<(), LimitError> {
        let c = self.client().await.map_err(LimitError::new)?;
        match outcome {
            Outcome::Success => {
                c.execute("DELETE FROM ruxiq_breakers WHERE key = $1", &[&key])
                    .await
                    .map_err(err)?;
            }
            Outcome::Neutral => {
                c.execute(
                    "UPDATE ruxiq_breakers SET trial_until = NULL WHERE key = $1",
                    &[&key],
                )
                .await
                .map_err(err)?;
            }
            Outcome::Failure => {
                let threshold = config.threshold.max(1) as i32;
                c.execute(
                    "INSERT INTO ruxiq_breakers (key, failures, opened_at, trial_until)
                     VALUES ($1, 1, CASE WHEN 1 >= $2 THEN clock_timestamp() END, NULL)
                     ON CONFLICT (key) DO UPDATE SET
                         failures = ruxiq_breakers.failures + 1,
                         opened_at = CASE WHEN ruxiq_breakers.trial_until IS NOT NULL OR ruxiq_breakers.failures + 1 >= $2
                                          THEN clock_timestamp() ELSE ruxiq_breakers.opened_at END,
                         trial_until = NULL",
                    &[&key, &threshold],
                )
                .await
                .map_err(err)?;
            }
        }
        Ok(())
    }
}

impl PostgresStore {
    /// Removes rate-limit buckets untouched for `idle` (an idle bucket is full again, so forgetting it changes
    /// nothing once `idle` exceeds `burst / per_second`). Returns how many. Run it from a periodic task.
    pub async fn purge_rate_limits(&self, idle: Duration) -> Result<u64, PgError> {
        let c = self.client().await.map_err(PgError::Database)?;
        Ok(c.execute(
            "DELETE FROM ruxiq_rate_buckets WHERE at < clock_timestamp() - make_interval(secs => $1)",
            &[&secs(idle)],
        )
        .await?)
    }
}
