use std::time::Duration;

const BOUNDS_MS: [u64; 12] = [
    5, 10, 25, 50, 100, 250, 500, 1_000, 2_500, 5_000, 10_000, 60_000,
];

/// Latencies in fixed buckets, cheap to update and to export.
#[derive(Debug, Clone, Default)]
pub struct Histogram {
    buckets: [u64; BOUNDS_MS.len() + 1],
    count: u64,
    sum_ms: u64,
    max_ms: u64,
}

impl Histogram {
    /// Records one duration.
    pub fn observe(&mut self, d: Duration) {
        self.observe_ms(d.as_millis() as u64);
    }

    /// Records one duration given in milliseconds.
    pub fn observe_ms(&mut self, ms: u64) {
        let i = BOUNDS_MS
            .iter()
            .position(|b| ms <= *b)
            .unwrap_or(BOUNDS_MS.len());
        self.buckets[i] += 1;
        self.count += 1;
        self.sum_ms += ms;
        self.max_ms = self.max_ms.max(ms);
    }

    /// Values recorded.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Sum of the values recorded, in milliseconds.
    pub fn sum_ms(&self) -> u64 {
        self.sum_ms
    }

    /// Largest value recorded, in milliseconds.
    pub fn max_ms(&self) -> u64 {
        self.max_ms
    }

    /// Mean in milliseconds; `None` before the first value.
    pub fn mean_ms(&self) -> Option<f64> {
        (self.count > 0).then(|| self.sum_ms as f64 / self.count as f64)
    }

    /// Upper bound of the bucket holding the `q`-th quantile (0..=1); the observed max for the overflow bucket.
    pub fn quantile_ms(&self, q: f64) -> Option<u64> {
        if self.count == 0 {
            return None;
        }
        let target = ((self.count as f64) * q.clamp(0.0, 1.0)).ceil().max(1.0) as u64;
        let mut seen = 0;
        for (i, n) in self.buckets.iter().enumerate() {
            seen += n;
            if seen >= target {
                return Some(BOUNDS_MS.get(i).copied().unwrap_or(self.max_ms));
            }
        }
        Some(self.max_ms)
    }

    /// `(upper bound in ms or None for +Inf, cumulative count)` pairs.
    pub fn cumulative(&self) -> Vec<(Option<u64>, u64)> {
        let mut seen = 0;
        self.buckets
            .iter()
            .enumerate()
            .map(|(i, n)| {
                seen += n;
                (BOUNDS_MS.get(i).copied(), seen)
            })
            .collect()
    }
}
