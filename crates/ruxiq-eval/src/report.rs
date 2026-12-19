use std::collections::BTreeMap;
use std::fmt::Write;
use std::time::Duration;

use ruxiq_agent::RunReport;
use serde::{Deserialize, Serialize};

use crate::check::CheckResult;

/// The result of one check in one trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckOutcome {
    /// The check's label.
    pub name: String,
    /// What it found.
    #[serde(flatten)]
    pub result: CheckResult,
}

/// One attempt at one case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trial {
    /// Every check passed.
    pub passed: bool,
    /// Mean of the check scores.
    pub score: f64,
    /// How the run ended.
    pub status: String,
    /// Agent steps taken.
    pub steps: usize,
    /// Tokens used.
    pub tokens: u64,
    /// Tool calls made.
    pub tool_calls: usize,
    /// How long it took.
    pub elapsed_ms: u64,
    /// The agent's answer.
    pub output: String,
    /// Every check's result.
    pub checks: Vec<CheckOutcome>,
    /// Set when the agent could not even run.
    pub error: Option<String>,
}

impl Trial {
    pub(crate) fn errored(error: String, elapsed: Duration) -> Self {
        Self {
            passed: false,
            score: 0.0,
            status: "error".into(),
            steps: 0,
            tokens: 0,
            tool_calls: 0,
            elapsed_ms: elapsed.as_millis() as u64,
            output: String::new(),
            checks: vec![],
            error: Some(error),
        }
    }

    pub(crate) fn from_run(
        report: &RunReport,
        elapsed: Duration,
        checks: Vec<CheckOutcome>,
    ) -> Self {
        let score = if checks.is_empty() {
            1.0
        } else {
            checks.iter().map(|c| c.result.score).sum::<f64>() / checks.len() as f64
        };
        Self {
            passed: checks.iter().all(|c| c.result.passed),
            score,
            status: format!("{:?}", report.status)
                .split([' ', '{'])
                .next()
                .unwrap_or("")
                .to_lowercase(),
            steps: report.steps,
            tokens: report.usage.total_tokens,
            tool_calls: report.state.tool_calls,
            elapsed_ms: elapsed.as_millis() as u64,
            output: report.output.clone().unwrap_or_default(),
            checks,
            error: None,
        }
    }
}

/// Every trial of one case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseResult {
    /// The case's name.
    pub name: String,
    /// The case's tags.
    pub tags: Vec<String>,
    /// Each attempt.
    pub trials: Vec<Trial>,
    /// Share of trials that passed.
    pub pass_rate: f64,
    /// Every trial passed (reliable).
    pub passed: bool,
    /// Mean score over the trials.
    pub mean_score: f64,
}

impl CaseResult {
    pub(crate) fn new(name: String, tags: Vec<String>, trials: Vec<Trial>) -> Self {
        let n = trials.len().max(1) as f64;
        let pass_rate = trials.iter().filter(|t| t.passed).count() as f64 / n;
        let mean_score = trials.iter().map(|t| t.score).sum::<f64>() / n;
        Self {
            name,
            tags,
            passed: !trials.is_empty() && trials.iter().all(|t| t.passed),
            pass_rate,
            mean_score,
            trials,
        }
    }

    /// At least one trial passed (pass@k).
    pub fn any_passed(&self) -> bool {
        self.trials.iter().any(|t| t.passed)
    }

    /// Checks that failed, over every trial.
    pub fn failures(&self) -> Vec<&CheckOutcome> {
        self.trials
            .iter()
            .flat_map(|t| t.checks.iter())
            .filter(|c| !c.result.passed)
            .collect()
    }
}

/// Totals over every case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    /// Number of cases.
    pub cases: usize,
    /// Cases that passed every trial.
    pub passed: usize,
    /// Share of cases that passed.
    pub pass_rate: f64,
    /// Mean score over every trial.
    pub mean_score: f64,
    /// Mean agent steps per trial.
    pub mean_steps: f64,
    /// Mean tokens per trial.
    pub mean_tokens: f64,
    /// Tokens over every trial.
    pub total_tokens: u64,
    /// Median trial time.
    pub p50_ms: u64,
    /// 95th-percentile trial time.
    pub p95_ms: u64,
    /// Tokens spent per passing case: lower means cheaper successes.
    pub tokens_per_pass: Option<f64>,
}

/// The result of evaluating a list of cases.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    /// Each case's result.
    pub cases: Vec<CaseResult>,
    /// Totals.
    pub summary: Summary,
}

fn percentile(sorted: &[u64], q: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    sorted[((sorted.len() as f64 * q).ceil() as usize).clamp(1, sorted.len()) - 1]
}

impl EvalReport {
    pub(crate) fn new(cases: Vec<CaseResult>) -> Self {
        let trials: Vec<&Trial> = cases.iter().flat_map(|c| c.trials.iter()).collect();
        let n = trials.len().max(1) as f64;
        let mut lat: Vec<u64> = trials.iter().map(|t| t.elapsed_ms).collect();
        lat.sort_unstable();
        let passed = cases.iter().filter(|c| c.passed).count();
        let total_tokens: u64 = trials.iter().map(|t| t.tokens).sum();
        let summary = Summary {
            cases: cases.len(),
            passed,
            pass_rate: if cases.is_empty() {
                0.0
            } else {
                passed as f64 / cases.len() as f64
            },
            mean_score: trials.iter().map(|t| t.score).sum::<f64>() / n,
            mean_steps: trials.iter().map(|t| t.steps as f64).sum::<f64>() / n,
            mean_tokens: total_tokens as f64 / n,
            total_tokens,
            p50_ms: percentile(&lat, 0.5),
            p95_ms: percentile(&lat, 0.95),
            tokens_per_pass: (passed > 0).then(|| total_tokens as f64 / passed as f64),
        };
        Self { cases, summary }
    }

    /// Whether every case passed.
    pub fn all_passed(&self) -> bool {
        self.summary.passed == self.summary.cases
    }

    /// The report as pretty JSON, for saving as a baseline.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    /// Reads a report saved with [`to_json`](Self::to_json).
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Pass rates by tag.
    pub fn by_tag(&self) -> BTreeMap<String, (usize, usize)> {
        let mut m: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for c in &self.cases {
            for t in &c.tags {
                let e = m.entry(t.clone()).or_default();
                e.1 += 1;
                e.0 += c.passed as usize;
            }
        }
        m
    }

    /// A readable table with the reasons for each failure.
    pub fn render(&self) -> String {
        let mut out = String::new();
        for c in &self.cases {
            let mark = if c.passed { "PASS" } else { "FAIL" };
            let t = &c.trials[0];
            let _ = writeln!(
                out,
                "{mark}  {:<32} score {:.2}  {} steps  {} tokens  {} ms{}",
                c.name,
                c.mean_score,
                t.steps,
                t.tokens,
                t.elapsed_ms,
                if c.trials.len() > 1 {
                    format!("  ({:.0}% of {} runs)", c.pass_rate * 100.0, c.trials.len())
                } else {
                    String::new()
                }
            );
            if let Some(e) = c.trials.iter().find_map(|t| t.error.as_ref()) {
                let _ = writeln!(out, "      error: {e}");
            }
            for f in c.failures().into_iter().take(5) {
                let _ = writeln!(out, "      ✗ {} — {}", f.name, f.result.detail);
            }
        }
        let s = &self.summary;
        let _ = writeln!(
            out,
            "\n{}/{} cases passed ({:.0}%)  mean score {:.2}  mean {:.1} steps, {:.0} tokens  p50 {} ms  p95 {} ms",
            s.passed,
            s.cases,
            s.pass_rate * 100.0,
            s.mean_score,
            s.mean_steps,
            s.mean_tokens,
            s.p50_ms,
            s.p95_ms
        );
        out
    }

    /// How this report differs from an earlier one, case by case.
    pub fn compare(&self, baseline: &EvalReport) -> Comparison {
        let before: BTreeMap<&str, &CaseResult> = baseline
            .cases
            .iter()
            .map(|c| (c.name.as_str(), c))
            .collect();
        let mut cmp = Comparison {
            regressions: vec![],
            improvements: vec![],
            new_cases: vec![],
            pass_rate_delta: self.summary.pass_rate - baseline.summary.pass_rate,
            token_delta_pct: None,
        };
        for c in &self.cases {
            match before.get(c.name.as_str()) {
                None => cmp.new_cases.push(c.name.clone()),
                Some(b) if b.passed && !c.passed => cmp.regressions.push(c.name.clone()),
                Some(b) if !b.passed && c.passed => cmp.improvements.push(c.name.clone()),
                Some(b) if c.pass_rate + 1e-9 < b.pass_rate => cmp.regressions.push(c.name.clone()),
                Some(b) if c.pass_rate > b.pass_rate + 1e-9 => {
                    cmp.improvements.push(c.name.clone())
                }
                _ => {}
            }
        }
        if baseline.summary.mean_tokens > 0.0 {
            cmp.token_delta_pct = Some(
                (self.summary.mean_tokens - baseline.summary.mean_tokens)
                    / baseline.summary.mean_tokens
                    * 100.0,
            );
        }
        cmp
    }
}

/// Differences between two evaluation runs.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    /// Cases that used to pass (or pass more often) and now do not.
    pub regressions: Vec<String>,
    /// Cases that now pass, or pass more often.
    pub improvements: Vec<String>,
    /// Cases not in the baseline.
    pub new_cases: Vec<String>,
    /// Change in the pass rate, from -1 to 1.
    pub pass_rate_delta: f64,
    /// Change in mean tokens per trial, as a percentage.
    pub token_delta_pct: Option<f64>,
}

impl Comparison {
    /// Whether any case got worse.
    pub fn has_regressions(&self) -> bool {
        !self.regressions.is_empty()
    }
}
