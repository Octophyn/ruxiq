use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use serde::Serialize;
use serde_json::Value;
use tokio::time::Instant;

/// Counters for one cache.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct CacheStats {
    /// Lookups that found a live entry.
    pub hits: u64,
    /// Lookups that found nothing (or only an expired entry).
    pub misses: u64,
    /// Entries written.
    pub inserts: u64,
    /// Entries dropped to stay within the size limit.
    pub evictions: u64,
    /// Entries dropped because their time to live had passed.
    pub expired: u64,
    /// Entries held now.
    pub entries: usize,
}

impl CacheStats {
    /// Hits as a share of all lookups, 0 to 1 (0 before the first lookup).
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// A store of JSON values with expiry. Implement it for Redis or a database;
/// [`MemoryCache`] is provided.
///
/// Implementors must guarantee:
/// - `get` returns the value last `put` (exactly) until its `ttl` passes; `None` means no expiry.
/// - `invalidate` returns `true` only when something was removed; `invalidate_prefix` matches the prefix literally
///   (no wildcards: `%` and `_` are ordinary characters) and returns how many entries it removed.
/// - `stats` counts each `get` as a hit or a miss; `peek` is not counted.
/// - Methods cannot fail: a backend error should behave like a miss (or a no-op for writes), so a cache outage
///   never breaks the caller. Keys are shared by concurrent callers.
///
/// `peek` defaults to calling `get`, which counts towards the stats; override it to keep them exact.
///
/// Check an implementation with `ruxiq_testkit::conformance::cache`.
#[async_trait]
pub trait Cache: Send + Sync {
    /// The live value under `key`, if any.
    async fn get(&self, key: &str) -> Option<Value>;
    /// Like `get` but not counted as a hit or miss; used to re-check after waiting for another caller.
    async fn peek(&self, key: &str) -> Option<Value> {
        self.get(key).await
    }
    /// Stores `value` under `key`, replacing what was there; `ttl` of `None` keeps it until evicted.
    async fn put(&self, key: &str, value: Value, ttl: Option<Duration>);
    /// Removes `key`; true if there was an entry.
    async fn invalidate(&self, key: &str) -> bool;
    /// Removes every entry whose key starts with `prefix` (a layer, tenant or user). Returns how many.
    async fn invalidate_prefix(&self, prefix: &str) -> usize;
    /// Counters since the cache was created.
    fn stats(&self) -> CacheStats;
}

struct Entry {
    value: Value,
    expires: Option<Instant>,
    last_used: u64,
}

/// An in-process cache with a size limit (least recently used goes first) and per-entry expiry.
pub struct MemoryCache {
    entries: Mutex<HashMap<String, Entry>>,
    max_entries: usize,
    tick: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    inserts: AtomicU64,
    evictions: AtomicU64,
    expired: AtomicU64,
}

impl MemoryCache {
    /// A cache holding at most `max_entries` entries; the least recently used are evicted first.
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            max_entries: max_entries.max(1),
            tick: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            inserts: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            expired: AtomicU64::new(0),
        }
    }

    fn next_tick(&self) -> u64 {
        self.tick.fetch_add(1, Ordering::Relaxed)
    }

    fn evict_if_full(&self, e: &mut HashMap<String, Entry>) {
        if e.len() < self.max_entries {
            return;
        }
        let now = Instant::now();
        let before = e.len();
        e.retain(|_, x| x.expires.is_none_or(|t| t > now));
        self.expired
            .fetch_add((before - e.len()) as u64, Ordering::Relaxed);
        while e.len() >= self.max_entries {
            let Some(oldest) = e
                .iter()
                .min_by_key(|(_, x)| x.last_used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            e.remove(&oldest);
            self.evictions.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[async_trait]
impl Cache for MemoryCache {
    async fn get(&self, key: &str) -> Option<Value> {
        let mut e = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        match e.get_mut(key) {
            Some(x) if x.expires.is_none_or(|t| t > now) => {
                x.last_used = self.next_tick();
                self.hits.fetch_add(1, Ordering::Relaxed);
                Some(x.value.clone())
            }
            Some(_) => {
                e.remove(key);
                self.expired.fetch_add(1, Ordering::Relaxed);
                self.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
            None => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    async fn peek(&self, key: &str) -> Option<Value> {
        let e = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        e.get(key)
            .filter(|x| x.expires.is_none_or(|t| t > Instant::now()))
            .map(|x| x.value.clone())
    }

    async fn put(&self, key: &str, value: Value, ttl: Option<Duration>) {
        let mut e = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if !e.contains_key(key) {
            self.evict_if_full(&mut e);
        }
        e.insert(
            key.to_string(),
            Entry {
                value,
                expires: ttl.map(|t| Instant::now() + t),
                last_used: self.next_tick(),
            },
        );
        self.inserts.fetch_add(1, Ordering::Relaxed);
    }

    async fn invalidate(&self, key: &str) -> bool {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key)
            .is_some()
    }

    async fn invalidate_prefix(&self, prefix: &str) -> usize {
        let mut e = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let before = e.len();
        e.retain(|k, _| !k.starts_with(prefix));
        before - e.len()
    }

    fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            inserts: self.inserts.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            expired: self.expired.load(Ordering::Relaxed),
            entries: self.entries.lock().unwrap_or_else(|e| e.into_inner()).len(),
        }
    }
}

/// Makes identical concurrent requests share one computation: the first computes, the rest wait
/// and read its result from the cache.
#[derive(Default)]
pub struct Flight {
    locks: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

impl Flight {
    /// No computations in progress.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `(value, from_cache)`. A failed computation is not cached; the next caller tries again.
    pub async fn get_or_compute<E, F, Fut>(
        &self,
        cache: &dyn Cache,
        key: &str,
        ttl: Option<Duration>,
        compute: F,
    ) -> Result<(Value, bool), E>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Value, E>>,
    {
        if let Some(v) = cache.get(key).await {
            return Ok((v, true));
        }
        let lock = self
            .locks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key.to_string())
            .or_default()
            .clone();
        let guard = lock.lock().await;
        if let Some(v) = cache.peek(key).await {
            drop(guard);
            self.release(key, lock);
            return Ok((v, true));
        }
        let result = compute().await;
        if let Ok(v) = &result {
            cache.put(key, v.clone(), ttl).await;
        }
        drop(guard);
        self.release(key, lock);
        result.map(|v| (v, false))
    }

    fn release(&self, key: &str, lock: Arc<tokio::sync::Mutex<()>>) {
        drop(lock);
        let mut locks = self.locks.lock().unwrap_or_else(|e| e.into_inner());
        // forget the lock once nobody else holds or waits on it
        if locks.get(key).is_some_and(|l| Arc::strong_count(l) == 1) {
            locks.remove(key);
        }
    }
}
