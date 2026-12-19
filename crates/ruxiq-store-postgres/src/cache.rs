use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_cache::{Cache, CacheStats};
use serde_json::Value;
use tokio_postgres::types::Json;

use crate::PostgresStore;

/// The database's clock in milliseconds, so every host agrees on what has expired.
pub(crate) const DB_NOW_MS: &str = "(extract(epoch from clock_timestamp()) * 1000)::bigint";

#[derive(Default)]
pub(crate) struct Counters {
    hits: AtomicU64,
    misses: AtomicU64,
    inserts: AtomicU64,
    expired: AtomicU64,
}

#[async_trait]
impl Cache for PostgresStore {
    async fn get(&self, key: &str) -> Option<Value> {
        let v = self.read(key).await;
        match &v {
            Some(_) => self.stats.hits.fetch_add(1, Ordering::Relaxed),
            None => self.stats.misses.fetch_add(1, Ordering::Relaxed),
        };
        v
    }

    async fn peek(&self, key: &str) -> Option<Value> {
        self.read(key).await
    }

    async fn put(&self, key: &str, value: Value, ttl: Option<Duration>) {
        // a cache failing must never fail the request: log and carry on
        let result = async {
            let c = self.client().await?;
            let ttl_ms: Option<i64> = ttl.map(|t| t.as_millis().min(i64::MAX as u128 / 2) as i64);
            c.execute(
                &format!(
                    "INSERT INTO ruxiq_cache (key, value, expires_ms) VALUES ($1, $2, CASE WHEN $3::bigint IS NULL THEN NULL ELSE {DB_NOW_MS} + $3::bigint END)
                     ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, expires_ms = EXCLUDED.expires_ms"
                ),
                &[&key, &Json(&value), &ttl_ms],
            )
            .await
            .map_err(|e| crate::Describe::describe(&e))
        }
        .await;
        match result {
            Ok(_) => {
                self.stats.inserts.fetch_add(1, Ordering::Relaxed);
            }
            Err(e) => tracing::warn!(error = %e, "cache write failed"),
        }
    }

    async fn invalidate(&self, key: &str) -> bool {
        let result = async {
            let c = self.client().await?;
            c.execute(&format!("DELETE FROM ruxiq_cache WHERE key = $1 AND (expires_ms IS NULL OR expires_ms > {DB_NOW_MS})"), &[&key]).await.map_err(|e| crate::Describe::describe(&e))
        }
        .await;
        result.map(|n| n > 0).unwrap_or_else(|e| {
            tracing::warn!(error = %e, "cache invalidate failed");
            false
        })
    }

    async fn invalidate_prefix(&self, prefix: &str) -> usize {
        let result = async {
            let c = self.client().await?;
            // `starts_with` takes the prefix literally (no LIKE wildcards)
            c.execute(&format!("DELETE FROM ruxiq_cache WHERE starts_with(key, $1) AND (expires_ms IS NULL OR expires_ms > {DB_NOW_MS})"), &[&prefix]).await.map_err(|e| crate::Describe::describe(&e))
        }
        .await;
        result.map(|n| n as usize).unwrap_or_else(|e| {
            tracing::warn!(error = %e, "cache invalidate_prefix failed");
            0
        })
    }

    fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.stats.hits.load(Ordering::Relaxed),
            misses: self.stats.misses.load(Ordering::Relaxed),
            inserts: self.stats.inserts.load(Ordering::Relaxed),
            evictions: 0,
            expired: self.stats.expired.load(Ordering::Relaxed),
            entries: 0,
        }
    }
}

impl PostgresStore {
    /// Reads a live entry; a failure is a miss. Expired rows found on the way are dropped.
    async fn read(&self, key: &str) -> Option<Value> {
        let result = async {
            let c = self.client().await?;
            let row = c
                .query_opt(&format!("SELECT value, (expires_ms IS NOT NULL AND expires_ms <= {DB_NOW_MS}) AS dead FROM ruxiq_cache WHERE key = $1"), &[&key])
                .await
                .map_err(|e| crate::Describe::describe(&e))?;
            let Some(row) = row else { return Ok(None) };
            if row.get::<_, bool>(1) {
                self.stats.expired.fetch_add(1, Ordering::Relaxed);
                let _ = c.execute(&format!("DELETE FROM ruxiq_cache WHERE key = $1 AND expires_ms IS NOT NULL AND expires_ms <= {DB_NOW_MS}"), &[&key]).await;
                return Ok(None);
            }
            Ok::<_, String>(Some(row.get::<_, Json<Value>>(0).0))
        }
        .await;
        result.unwrap_or_else(|e| {
            tracing::warn!(error = %e, "cache read failed");
            None
        })
    }
}
