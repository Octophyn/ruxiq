use crate::error::{QueueError, Result};

/// A cron schedule in UTC: five fields (`minute hour day-of-month month day-of-week`), each `*`, a number, a range
/// `a-b`, a step `*/n` or `a-b/n`, or a comma-separated list; month and weekday names (`jan`, `mon`) work; day of week
/// is 0–6 from Sunday (7 also means Sunday). When both day fields are restricted a day matches if *either* does,
/// as in standard cron. Shorthands: `@hourly @daily @midnight @weekly @monthly @yearly`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cron {
    minutes: u64,
    hours: u32,
    dom: u32,
    months: u16,
    dow: u8,
    dom_star: bool,
    dow_star: bool,
}

fn name_value(s: &str, names: &[&str], base: u32) -> Option<u32> {
    let l = s.to_ascii_lowercase();
    names.iter().position(|n| *n == l).map(|i| i as u32 + base)
}

/// One field into a bit set; returns the set and whether it was unrestricted (`*`).
fn field(text: &str, min: u32, max: u32, names: &[&str], name_base: u32) -> Result<(u64, bool)> {
    let bad = |m: &str| QueueError::Schedule(format!("`{text}`: {m}"));
    let mut set = 0u64;
    let mut star = false;
    for part in text.split(',') {
        let (range, step) = match part.split_once('/') {
            Some((r, s)) => (
                r,
                s.parse::<u32>()
                    .map_err(|_| bad("the step is not a number"))?,
            ),
            None => (part, 1),
        };
        if step == 0 {
            return Err(bad("a step of 0"));
        }
        let value = |v: &str| {
            v.parse::<u32>()
                .ok()
                .or_else(|| name_value(v, names, name_base))
                .ok_or_else(|| bad(&format!("`{v}` is not a valid value")))
        };
        let (lo, hi) = if range == "*" || range == "?" {
            if part.split_once('/').is_none() {
                star = true;
            }
            (min, max)
        } else if let Some((a, b)) = range.split_once('-') {
            (value(a)?, value(b)?)
        } else {
            let v = value(range)?;
            // "5/15" means from 5 to the end in steps of 15
            (v, if part.contains('/') { max } else { v })
        };
        let (lo, hi) = if max == 6 && min == 0 && hi == 7 {
            (lo, 7)
        } else {
            (lo, hi)
        };
        if lo < min || hi > max.max(if max == 6 { 7 } else { max }) || lo > hi {
            return Err(bad(&format!("outside {min}-{max}")));
        }
        let mut v = lo;
        while v <= hi {
            // day of week 7 is Sunday
            set |= 1u64 << if max == 6 && v == 7 { 0 } else { v };
            v += step;
        }
    }
    Ok((set, star))
}

impl Cron {
    /// Parses a five-field cron expression (minute hour day-of-month month day-of-week).
    pub fn parse(text: &str) -> Result<Self> {
        let t = text.trim();
        let expanded = match t {
            "@hourly" => "0 * * * *",
            "@daily" | "@midnight" => "0 0 * * *",
            "@weekly" => "0 0 * * 0",
            "@monthly" => "0 0 1 * *",
            "@yearly" | "@annually" => "0 0 1 1 *",
            other => other,
        };
        let f: Vec<&str> = expanded.split_whitespace().collect();
        if f.len() != 5 {
            return Err(QueueError::Schedule(format!(
                "`{text}` should have 5 fields (minute hour day-of-month month day-of-week), it has {}",
                f.len()
            )));
        }
        let (minutes, _) = field(f[0], 0, 59, &[], 0)?;
        let (hours, _) = field(f[1], 0, 23, &[], 0)?;
        let (dom, dom_star) = field(f[2], 1, 31, &[], 0)?;
        let (months, _) = field(
            f[3],
            1,
            12,
            &[
                "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
            ],
            1,
        )?;
        let (dow, dow_star) = field(
            f[4],
            0,
            6,
            &["sun", "mon", "tue", "wed", "thu", "fri", "sat"],
            0,
        )?;
        Ok(Self {
            minutes,
            hours: hours as u32,
            dom: dom as u32,
            months: months as u16,
            dow: dow as u8,
            dom_star,
            dow_star,
        })
    }

    fn day_matches(&self, dom: u32, weekday: u32) -> bool {
        let (d, w) = (self.dom >> dom & 1 == 1, self.dow >> weekday & 1 == 1);
        match (self.dom_star, self.dow_star) {
            (true, true) => true,
            (true, false) => w,
            (false, true) => d,
            (false, false) => d || w,
        }
    }

    /// The first matching minute strictly after `after_ms` (milliseconds since the epoch, UTC), as milliseconds.
    pub fn next_after(&self, after_ms: u64) -> Option<u64> {
        let mut t = after_ms / 60_000 + 1; // minutes since the epoch
        for _ in 0..200_000 {
            let (days, minute_of_day) = ((t / 1440) as i64, (t % 1440) as u32);
            let (y, m, d) = civil_from_days(days);
            if y > 2200 {
                return None;
            }
            if self.months >> m & 1 == 0 {
                let (ny, nm) = if m == 12 { (y + 1, 1) } else { (y, m + 1) };
                t = days_from_civil(ny, nm, 1) as u64 * 1440;
                continue;
            }
            let weekday = ((days + 4).rem_euclid(7)) as u32; // 1970-01-01 was a Thursday
            if !self.day_matches(d, weekday) {
                t = (days as u64 + 1) * 1440;
                continue;
            }
            let (h, min) = (minute_of_day / 60, minute_of_day % 60);
            if self.hours >> h & 1 == 0 {
                t = days as u64 * 1440 + (h as u64 + 1) * 60;
                continue;
            }
            if self.minutes >> min & 1 == 0 {
                t += 1;
                continue;
            }
            return Some(t * 60_000);
        }
        None
    }
}

/// Days since 1970-01-01 to (year, month 1–12, day 1–31).
pub(crate) fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// (year, month, day) to days since 1970-01-01.
pub(crate) fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = if m > 2 { m - 3 } else { m + 9 } as i64;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Milliseconds since the epoch for a UTC date and time.
pub fn utc_ms(year: i64, month: u32, day: u32, hour: u32, minute: u32) -> u64 {
    (days_from_civil(year, month, day) as u64 * 1440 + hour as u64 * 60 + minute as u64) * 60_000
}
