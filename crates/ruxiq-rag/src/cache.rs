//! Caching of retrieval results.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;

use crate::error::Result;
use crate::model::{Hit, sha256_hex};
use crate::retrieve::{Query, Retriever};
use crate::temporal::{Clock, SystemClock};

struct Entry {
    hits: Vec<Hit>,
    stored_at: i64,
    last_used: u64,
}

#[derive(Default)]
struct State {
    entries: HashMap<String, Entry>,
    tick: u64,
}

/// Hit/miss counters of a [`CachedRetriever`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetrievalCacheStats {
    /// Searches served from the cache.
    pub hits: u64,
    /// Searches passed to the inner retriever.
    pub misses: u64,
}

impl RetrievalCacheStats {
    /// Share of searches served from the cache, 0 when none were made.
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Remembers recent results so repeated questions skip embedding, search and reranking.
///
/// The key covers everything that can change the answer: the query text, the
/// requested depth and score floor, the metadata filter, the conversation
/// history and **who is asking** (tenant and principals), so one user's cached
/// results are never served to another. Only successful, non-empty results are
/// cached by default.
///
/// Entries expire after `ttl`, and [`invalidate`](Self::invalidate) clears
/// everything; call it after ingestion if stale answers matter, since the
/// cache cannot tell that the index changed underneath it.
pub struct CachedRetriever {
    inner: Arc<dyn Retriever>,
    ttl: Duration,
    capacity: usize,
    cache_empty: bool,
    clock: Arc<dyn Clock>,
    state: Mutex<State>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl CachedRetriever {
    /// Caches up to `capacity` results of `inner` for `ttl`.
    pub fn new(inner: Arc<dyn Retriever>, ttl: Duration, capacity: usize) -> Self {
        Self {
            inner,
            ttl,
            capacity: capacity.max(1),
            cache_empty: false,
            clock: Arc::new(SystemClock),
            state: Mutex::default(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Also remember "nothing found" (off by default, since new documents may be about to arrive).
    pub fn cache_empty_results(mut self, cache: bool) -> Self {
        self.cache_empty = cache;
        self
    }

    /// Uses this clock instead of the system clock.
    pub fn clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Forgets every cached result, for example after ingesting.
    pub fn invalidate(&self) {
        if let Ok(mut s) = self.state.lock() {
            s.entries.clear();
        }
    }

    /// Results cached.
    pub fn len(&self) -> usize {
        self.state.lock().map(|s| s.entries.len()).unwrap_or(0)
    }

    /// Whether nothing is cached.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Hit and miss counters.
    pub fn stats(&self) -> RetrievalCacheStats {
        RetrievalCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
        }
    }

    fn key(query: &Query) -> String {
        let filter = query
            .filter
            .as_ref()
            .and_then(|f| serde_json::to_string(f).ok())
            .unwrap_or_default();
        let history: String = query
            .history
            .iter()
            .map(|m| format!("{:?}:{}\u{1f}", m.role, m.content))
            .collect();
        let access = query
            .access
            .as_ref()
            .map(|a| a.cache_key())
            .unwrap_or_default();
        sha256_hex(&[
            query.text.as_bytes(),
            &(query.top_k as u64).to_le_bytes(),
            &query
                .min_score
                .map(f32::to_bits)
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
            filter.as_bytes(),
            history.as_bytes(),
            access.as_bytes(),
        ])
    }
}

#[async_trait]
impl Retriever for CachedRetriever {
    fn name(&self) -> &str {
        self.inner.name()
    }

    async fn retrieve(&self, query: &Query) -> Result<Vec<Hit>> {
        let key = Self::key(query);
        let now = self.clock.now();
        if let Ok(mut state) = self.state.lock() {
            state.tick += 1;
            let tick = state.tick;
            let fresh = state
                .entries
                .get_mut(&key)
                .filter(|e| now - e.stored_at < self.ttl.as_secs() as i64);
            if let Some(entry) = fresh {
                entry.last_used = tick;
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(entry.hits.clone());
            }
            state.entries.remove(&key);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);

        let hits = self.inner.retrieve(query).await?;
        if (self.cache_empty || !hits.is_empty())
            && let Ok(mut state) = self.state.lock()
        {
            state.tick += 1;
            let tick = state.tick;
            state.entries.insert(
                key,
                Entry {
                    hits: hits.clone(),
                    stored_at: now,
                    last_used: tick,
                },
            );
            while state.entries.len() > self.capacity {
                let Some(oldest) = state
                    .entries
                    .iter()
                    .min_by_key(|(_, e)| e.last_used)
                    .map(|(k, _)| k.clone())
                else {
                    break;
                };
                state.entries.remove(&oldest);
            }
        }
        Ok(hits)
    }
}
