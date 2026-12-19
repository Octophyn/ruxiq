//! Time-aware retrieval: prefer recent content, and answer "as of" a past date.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde_json::Value;

use crate::error::Result;
use crate::model::Hit;
use crate::retrieve::{Query, Retriever};

/// Source of "now", injectable so recency behaviour is testable.
pub trait Clock: Send + Sync {
    /// Seconds since the Unix epoch.
    fn now(&self) -> i64;
}

/// The system clock.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    }
}

/// A clock stopped at this Unix time; for tests.
#[derive(Debug, Clone, Copy)]
pub struct FixedClock(pub i64);

impl Clock for FixedClock {
    fn now(&self) -> i64 {
        self.0
    }
}

/// Days since 1970-01-01 for a proleptic Gregorian date (Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 => 29,
        _ => 28,
    }
}

fn utc_seconds(y: i64, mo: i64, d: i64, h: i64, mi: i64, s: i64) -> Option<i64> {
    let valid = (1..=12).contains(&mo)
        && d >= 1
        && d <= days_in_month(y, mo)
        && (0..24).contains(&h)
        && (0..60).contains(&mi)
        && (0..=60).contains(&s);
    valid.then(|| days_from_civil(y, mo, d) * 86_400 + h * 3600 + mi * 60 + s)
}

fn num(s: &str) -> Option<i64> {
    (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .then(|| s.parse().ok())
        .flatten()
}

/// `+HH:MM`, `-HHMM`, `+HH` or `Z` into seconds east of UTC.
fn zone_offset(z: &str) -> Option<i64> {
    if z.is_empty()
        || z.eq_ignore_ascii_case("z")
        || z.eq_ignore_ascii_case("gmt")
        || z.eq_ignore_ascii_case("utc")
    {
        return Some(0);
    }
    let sign = match z.as_bytes().first()? {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let digits: String = z[1..].chars().filter(|c| *c != ':').collect();
    let (h, m) = match digits.len() {
        2 => (num(&digits)?, 0),
        4 => (num(&digits[..2])?, num(&digits[2..])?),
        _ => return None,
    };
    Some(sign * (h * 3600 + m * 60))
}

fn parse_iso(s: &str) -> Option<i64> {
    let (date, time) = match s.split_once(['T', 't', ' ']) {
        Some((d, t)) => (d, Some(t)),
        None => (s, None),
    };
    let mut dp = date.split('-');
    let (y, mo, d) = (num(dp.next()?)?, num(dp.next()?)?, num(dp.next()?)?);
    if dp.next().is_some() {
        return None;
    }
    let (mut h, mut mi, mut sec, mut offset) = (0, 0, 0, 0);
    if let Some(t) = time {
        let split_at = t.find(['Z', 'z', '+', '-']).unwrap_or(t.len());
        let (clock, zone) = t.split_at(split_at);
        let mut cp = clock.split(':');
        h = num(cp.next()?)?;
        mi = num(cp.next()?)?;
        if let Some(sp) = cp.next() {
            sec = num(sp.split('.').next()?)?;
        }
        offset = zone_offset(zone)?;
    }
    utc_seconds(y, mo, d, h, mi, sec).map(|t| t - offset)
}

/// `Tue, 15 Nov 1994 08:12:31 GMT`, as found in `Last-Modified` headers.
fn parse_http_date(s: &str) -> Option<i64> {
    let rest = s.split_once(',').map_or(s, |(_, r)| r).trim();
    let mut parts = rest.split_whitespace();
    let d = num(parts.next()?)?;
    let month = parts.next()?;
    const MONTHS: [&str; 12] = [
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    ];
    let mo = MONTHS
        .iter()
        .position(|m| month.to_lowercase().starts_with(m))? as i64
        + 1;
    let y = num(parts.next()?)?;
    let mut tp = parts.next()?.split(':');
    let (h, mi, sec) = (
        num(tp.next()?)?,
        num(tp.next()?)?,
        num(tp.next().unwrap_or("0"))?,
    );
    let offset = zone_offset(parts.next().unwrap_or("GMT"))?;
    utc_seconds(y, mo, d, h, mi, sec).map(|t| t - offset)
}

/// Reads a timestamp from metadata as Unix seconds.
///
/// Accepts numbers (seconds, or milliseconds when implausibly large), digit
/// strings, ISO 8601 / RFC 3339 dates and date-times (`2024-03-01`,
/// `2024-03-01T10:00:00+02:00`; a missing zone means UTC) and HTTP dates.
pub fn parse_timestamp(value: &Value) -> Option<i64> {
    match value {
        Value::Number(n) => {
            let t = n.as_i64().or_else(|| n.as_f64().map(|f| f as i64))?;
            Some(if t.abs() > 100_000_000_000 {
                t / 1000
            } else {
                t
            })
        }
        Value::String(s) => {
            let s = s.trim();
            if let Some(n) = num(s) {
                return parse_timestamp(&Value::from(n));
            }
            parse_iso(s).or_else(|| parse_http_date(s))
        }
        _ => None,
    }
}

/// What to do with chunks that carry no usable timestamp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Undated {
    /// Keep them, treating their age as unknown (scored with `unknown_recency`).
    Keep,
    /// Drop them from the results.
    Drop,
}

/// Re-weights results by recency and can restrict them to a point or span in time.
///
/// Each score is multiplied by `(1 - w) + w * 0.5^(age / half_life)`: with
/// weight `w` = 0 nothing changes, with `w` = 1 a chunk one half-life old counts
/// half as much. "As of" queries drop everything dated after that moment and
/// measure age from it, so an old question gets the answer that was current then.
pub struct TemporalRetriever {
    inner: Arc<dyn Retriever>,
    field: String,
    half_life_secs: f64,
    weight: f32,
    unknown_recency: f32,
    undated: Undated,
    as_of: Option<i64>,
    not_before: Option<i64>,
    clock: Arc<dyn Clock>,
    candidate_multiplier: usize,
}

impl TemporalRetriever {
    /// `field` is the metadata key holding each chunk's timestamp (e.g. `modified`,
    /// `published_at`, `committed_at`); `half_life_days` is how fast relevance fades.
    pub fn new(inner: Arc<dyn Retriever>, field: impl Into<String>, half_life_days: f64) -> Self {
        Self {
            inner,
            field: field.into(),
            half_life_secs: half_life_days.max(1e-6) * 86_400.0,
            weight: 0.5,
            unknown_recency: 0.5,
            undated: Undated::Keep,
            as_of: None,
            not_before: None,
            clock: Arc::new(SystemClock),
            candidate_multiplier: 3,
        }
    }

    /// How much recency matters, 0 (ignore) to 1 (full decay). Default 0.5.
    pub fn recency_weight(mut self, weight: f32) -> Self {
        self.weight = weight.clamp(0.0, 1.0);
        self
    }

    /// Recency factor (0..=1) given to undated chunks when they are kept. Default 0.5.
    pub fn unknown_recency(mut self, factor: f32) -> Self {
        self.unknown_recency = factor.clamp(0.0, 1.0);
        self
    }

    /// What to do with chunks without a date.
    pub fn undated(mut self, policy: Undated) -> Self {
        self.undated = policy;
        self
    }

    /// Only chunks dated at or before this Unix time are returned, and age is measured from it.
    pub fn as_of(mut self, unix_secs: i64) -> Self {
        self.as_of = Some(unix_secs);
        self
    }

    /// Drop chunks dated before this Unix time.
    pub fn not_before(mut self, unix_secs: i64) -> Self {
        self.not_before = Some(unix_secs);
        self
    }

    /// Uses this clock instead of the system clock.
    pub fn clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Candidates fetched per requested hit before re-weighting (default 3).
    pub fn candidate_multiplier(mut self, n: usize) -> Self {
        self.candidate_multiplier = n.max(1);
        self
    }

    /// Like `retrieve`, but "as of" the given time for this call only.
    pub async fn retrieve_as_of(&self, query: &Query, unix_secs: i64) -> Result<Vec<Hit>> {
        self.run(query, Some(unix_secs)).await
    }

    async fn run(&self, query: &Query, as_of: Option<i64>) -> Result<Vec<Hit>> {
        let reference = as_of.unwrap_or_else(|| self.clock.now());
        let mut candidate_query = query.clone();
        candidate_query.top_k = query.top_k.saturating_mul(self.candidate_multiplier);
        candidate_query.min_score = None;

        let mut hits = Vec::new();
        for mut hit in self.inner.retrieve(&candidate_query).await? {
            let ts = hit
                .chunk
                .metadata
                .get(&self.field)
                .and_then(parse_timestamp);
            let recency = match ts {
                Some(t) => {
                    if as_of.is_some_and(|limit| t > limit)
                        || self.not_before.is_some_and(|floor| t < floor)
                    {
                        continue;
                    }
                    let age = (reference - t).max(0) as f64;
                    0.5f64.powf(age / self.half_life_secs) as f32
                }
                None if self.undated == Undated::Drop => continue,
                None => self.unknown_recency,
            };
            hit.score *= (1.0 - self.weight) + self.weight * recency;
            hits.push(hit);
        }
        hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.chunk.id.cmp(&b.chunk.id))
        });
        hits.retain(|h| query.min_score.is_none_or(|min| h.score >= min));
        hits.truncate(query.top_k);
        for (i, hit) in hits.iter_mut().enumerate() {
            hit.rank = i + 1;
            hit.retriever = "temporal".into();
        }
        Ok(hits)
    }
}

#[async_trait]
impl Retriever for TemporalRetriever {
    fn name(&self) -> &str {
        "temporal"
    }

    async fn retrieve(&self, query: &Query) -> Result<Vec<Hit>> {
        self.run(query, self.as_of).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Chunk, Metadata, Source, SourceKind, Span};
    use serde_json::json;

    #[test]
    fn parses_numbers_and_dates() {
        let p = |v: Value| parse_timestamp(&v);
        assert_eq!(p(json!(1709208000)), Some(1_709_208_000));
        assert_eq!(
            p(json!(1709208000123i64)),
            Some(1_709_208_000),
            "milliseconds are recognised"
        );
        assert_eq!(p(json!(1709208000.9)), Some(1_709_208_000));
        assert_eq!(p(json!("1709208000")), Some(1_709_208_000));
        assert_eq!(p(json!("2024-02-29T12:00:00Z")), Some(1_709_208_000));
        assert_eq!(
            p(json!("2024-02-29 12:00:00")),
            Some(1_709_208_000),
            "no zone means UTC"
        );
        assert_eq!(p(json!("2024-02-29T12:00:00.789Z")), Some(1_709_208_000));
        assert_eq!(p(json!("2023-03-01")), Some(1_677_628_800));
        assert_eq!(p(json!("2021-12-31T23:59:59Z")), Some(1_640_995_199));
        assert_eq!(p(json!("1999-01-01")), Some(915_148_800));
        assert_eq!(p(json!("2000-02-29")), Some(951_782_400));
        assert_eq!(p(json!("1970-01-01T00:00:00Z")), Some(0));
    }

    #[test]
    fn honours_time_zones_and_http_dates() {
        let p = |s: &str| parse_timestamp(&json!(s));
        assert_eq!(p("2024-06-01T10:00:00+02:00"), Some(1_717_228_800));
        assert_eq!(p("2024-06-01T10:00:00-05:30"), Some(1_717_255_800));
        assert_eq!(p("2024-06-01T10:00:00+0200"), Some(1_717_228_800));
        assert_eq!(p("Tue, 15 Nov 1994 08:12:31 GMT"), Some(784_887_151));
        assert_eq!(p("15 Nov 1994 08:12:31 +0000"), Some(784_887_151));
    }

    #[test]
    fn rejects_nonsense_and_impossible_dates() {
        for bad in [
            "",
            "yesterday",
            "2024-13-01",
            "2023-02-29",
            "2024-04-31",
            "2024-01-01T25:00:00Z",
            "2024-01-01T10:00:00+xx",
            "2024-1",
            "1-2-3-4",
        ] {
            assert_eq!(parse_timestamp(&json!(bad)), None, "{bad}");
        }
        assert_eq!(parse_timestamp(&json!(null)), None);
        assert_eq!(parse_timestamp(&json!(["2024-01-01"])), None);
        assert!(
            parse_timestamp(&json!("2024-02-29")).is_some(),
            "leap day is valid"
        );
    }

    struct Fixed(Vec<Hit>);

    #[async_trait]
    impl Retriever for Fixed {
        fn name(&self) -> &str {
            "fixed"
        }
        async fn retrieve(&self, q: &Query) -> Result<Vec<Hit>> {
            Ok(self.0.iter().take(q.top_k).cloned().collect())
        }
    }

    const DAY: i64 = 86_400;
    const NOW: i64 = 1_700_000_000;

    fn hit(id: &str, score: f32, ts: Option<Value>) -> Hit {
        let mut metadata = Metadata::new();
        if let Some(t) = ts {
            metadata.insert("published".into(), t);
        }
        Hit {
            chunk: Chunk {
                id: id.into(),
                doc_id: id.into(),
                source: Source::new(SourceKind::Memory, id),
                text: id.into(),
                ordinal: 0,
                span: Span { start: 0, end: 0 },
                parent_id: None,
                metadata,
                content_hash: id.into(),
            },
            score,
            retriever: "fixed".into(),
            rank: 1,
        }
    }

    fn retriever(hits: Vec<Hit>) -> TemporalRetriever {
        TemporalRetriever::new(Arc::new(Fixed(hits)), "published", 30.0)
            .clock(Arc::new(FixedClock(NOW)))
    }

    fn ids(hits: &[Hit]) -> Vec<&str> {
        hits.iter().map(|h| h.chunk.id.as_str()).collect()
    }

    #[tokio::test]
    async fn a_fresher_chunk_overtakes_a_slightly_better_stale_one() {
        let r = retriever(vec![
            hit("stale", 0.90, Some(json!(NOW - 365 * DAY))),
            hit("fresh", 0.80, Some(json!(NOW - DAY))),
        ])
        .recency_weight(0.7);
        let hits = r.retrieve(&Query::new("q").top_k(2)).await.unwrap();
        assert_eq!(ids(&hits), ["fresh", "stale"]);
        assert_eq!(hits[0].rank, 1);
        assert_eq!(hits[0].retriever, "temporal");
    }

    #[tokio::test]
    async fn the_decay_halves_at_one_half_life() {
        let r = retriever(vec![hit("a", 1.0, Some(json!(NOW - 30 * DAY)))]).recency_weight(1.0);
        let score = r.retrieve(&Query::new("q")).await.unwrap()[0].score;
        assert!((score - 0.5).abs() < 1e-5, "{score}");
        let none =
            retriever(vec![hit("a", 1.0, Some(json!(NOW - 3000 * DAY)))]).recency_weight(0.0);
        assert_eq!(
            none.retrieve(&Query::new("q")).await.unwrap()[0].score,
            1.0,
            "weight 0 ignores age"
        );
    }

    #[tokio::test]
    async fn as_of_drops_the_future_and_measures_age_from_that_moment() {
        let hits = vec![
            hit("old-policy", 0.8, Some(json!(NOW - 400 * DAY))),
            hit("new-policy", 0.9, Some(json!(NOW - 10 * DAY))),
        ];
        let r = retriever(hits);
        let then = NOW - 100 * DAY;
        let past = r
            .retrieve_as_of(&Query::new("q").top_k(5), then)
            .await
            .unwrap();
        assert_eq!(
            ids(&past),
            ["old-policy"],
            "the newer policy did not exist yet"
        );
        let now = r.retrieve(&Query::new("q").top_k(5)).await.unwrap();
        assert_eq!(ids(&now), ["new-policy", "old-policy"]);

        let fixed = retriever(vec![
            hit("old-policy", 0.8, Some(json!(NOW - 400 * DAY))),
            hit("new-policy", 0.9, Some(json!(NOW - 10 * DAY))),
        ])
        .as_of(then);
        assert_eq!(
            ids(&fixed.retrieve(&Query::new("q").top_k(5)).await.unwrap()),
            ["old-policy"]
        );
    }

    #[tokio::test]
    async fn not_before_bounds_the_other_end() {
        let r = retriever(vec![
            hit("old", 1.0, Some(json!(NOW - 400 * DAY))),
            hit("new", 1.0, Some(json!(NOW - DAY))),
        ])
        .not_before(NOW - 100 * DAY);
        assert_eq!(
            ids(&r.retrieve(&Query::new("q").top_k(5)).await.unwrap()),
            ["new"]
        );
    }

    #[tokio::test]
    async fn undated_chunks_are_kept_at_a_neutral_weight_or_dropped() {
        let hits = || {
            vec![
                hit("undated", 1.0, None),
                hit("brand-new", 1.0, Some(json!(NOW))),
                hit("ancient", 1.0, Some(json!(NOW - 5000 * DAY))),
            ]
        };
        let keep = retriever(hits())
            .recency_weight(1.0)
            .retrieve(&Query::new("q").top_k(5))
            .await
            .unwrap();
        assert_eq!(ids(&keep), ["brand-new", "undated", "ancient"]);
        let drop = retriever(hits())
            .undated(Undated::Drop)
            .retrieve(&Query::new("q").top_k(5))
            .await
            .unwrap();
        assert!(!ids(&drop).contains(&"undated"));
        let garbage =
            retriever(vec![hit("g", 1.0, Some(json!("not a date")))]).undated(Undated::Drop);
        assert!(
            garbage.retrieve(&Query::new("q")).await.unwrap().is_empty(),
            "unparseable counts as undated"
        );
    }

    #[tokio::test]
    async fn future_dated_chunks_are_not_penalised_and_iso_strings_work() {
        let r =
            retriever(vec![hit("scheduled", 1.0, Some(json!("2099-01-01")))]).recency_weight(1.0);
        assert!((r.retrieve(&Query::new("q")).await.unwrap()[0].score - 1.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn min_score_and_top_k_apply_after_reweighting() {
        let r = retriever(vec![
            hit("a", 1.0, Some(json!(NOW - 300 * DAY))),
            hit("b", 1.0, Some(json!(NOW))),
        ])
        .recency_weight(1.0);
        assert_eq!(
            r.retrieve(&Query::new("q").top_k(1)).await.unwrap().len(),
            1
        );
        assert_eq!(
            ids(&r
                .retrieve(&Query::new("q").top_k(5).min_score(0.5))
                .await
                .unwrap()),
            ["b"]
        );
    }
}
