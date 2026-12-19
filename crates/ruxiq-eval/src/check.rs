use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use regex::Regex;
use ruxiq_agent::{CallOutcome, RunReport, RunStatus};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The result of one check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckResult {
    /// Whether the check held.
    pub passed: bool,
    /// 0..=1. Pass/fail checks score 1 or 0; judged checks give a graded score.
    pub score: f64,
    /// What was seen, for the report.
    pub detail: String,
}

impl CheckResult {
    /// A pass scoring 1.
    pub fn pass(detail: impl Into<String>) -> Self {
        Self {
            passed: true,
            score: 1.0,
            detail: detail.into(),
        }
    }
    /// A failure scoring 0.
    pub fn fail(detail: impl Into<String>) -> Self {
        Self {
            passed: false,
            score: 0.0,
            detail: detail.into(),
        }
    }
    /// A pass if `ok`, else a failure.
    pub fn of(ok: bool, detail: impl Into<String>) -> Self {
        if ok {
            Self::pass(detail)
        } else {
            Self::fail(detail)
        }
    }
}

/// One finished attempt at a case, as seen by checks.
pub struct Trace<'a> {
    /// The case's input.
    pub input: &'a str,
    /// What the agent did.
    pub report: &'a RunReport,
    /// How long the run took.
    pub elapsed: Duration,
}

/// A tool call as it happened.
#[derive(Debug, Clone)]
pub struct ToolUse {
    /// The tool's name.
    pub name: String,
    /// The arguments the model passed.
    pub arguments: Value,
    /// How the call ended.
    pub outcome: CallOutcome,
}

impl Trace<'_> {
    /// The agent's final answer, or `""` if it gave none.
    pub fn output(&self) -> &str {
        self.report.output.as_deref().unwrap_or("")
    }

    /// Every tool call in order.
    pub fn tool_uses(&self) -> Vec<ToolUse> {
        self.report
            .state
            .steps
            .iter()
            .flat_map(|s| s.calls.iter())
            .map(|c| ToolUse {
                name: c.name.clone(),
                arguments: c.arguments.clone(),
                outcome: c.outcome.clone(),
            })
            .collect()
    }

    /// What tools returned: the material an answer should be grounded in.
    pub fn tool_outputs(&self) -> Vec<String> {
        self.tool_uses()
            .into_iter()
            .filter_map(|u| match u.outcome {
                CallOutcome::Ok { output } => Some(output),
                _ => None,
            })
            .collect()
    }
}

/// Something to verify about a run.
#[async_trait]
pub trait Check: Send + Sync {
    /// A short label for reports.
    fn name(&self) -> String;
    /// Checks one run.
    async fn check(&self, trace: &Trace<'_>) -> CheckResult;
}

macro_rules! simple {
    ($(#[$m:meta])* $name:ident($($field:ident: $ty:ty),*) $label:expr, |$s:ident, $t:ident| $body:expr) => {
        $(#[$m])*
        pub struct $name { $($field: $ty),* }
        impl $name {
            /// Creates the check.
            pub fn new($($field: $ty),*) -> Arc<Self> { Arc::new(Self { $($field),* }) }
        }
        #[async_trait]
        impl Check for $name {
            fn name(&self) -> String { let $s = self; $label }
            async fn check(&self, $t: &Trace<'_>) -> CheckResult { let $s = self; $body }
        }
    };
}

/// The run finished with an answer.
pub struct Completed;
impl Completed {
    /// Creates the check.
    pub fn new() -> Arc<Self> {
        Arc::new(Self)
    }
}
#[async_trait]
impl Check for Completed {
    fn name(&self) -> String {
        "completed".into()
    }
    async fn check(&self, t: &Trace<'_>) -> CheckResult {
        CheckResult::of(
            t.report.status == RunStatus::Completed,
            format!("status: {:?}", t.report.status),
        )
    }
}

simple!(
    /// The answer contains the text (ignoring case).
    OutputContains(needle: String) format!("output contains \"{}\"", s.needle),
    |s, t| CheckResult::of(t.output().to_lowercase().contains(&s.needle.to_lowercase()), format!("output: {}", clip(t.output())))
);
simple!(
    /// The answer does not contain the text (ignoring case).
    OutputOmits(needle: String) format!("output omits \"{}\"", s.needle),
    |s, t| CheckResult::of(!t.output().to_lowercase().contains(&s.needle.to_lowercase()), format!("output: {}", clip(t.output())))
);
simple!(
    /// The answer, trimmed, equals the text.
    OutputEquals(expected: String) format!("output equals \"{}\"", s.expected),
    |s, t| CheckResult::of(t.output().trim() == s.expected.trim(), format!("output: {}", clip(t.output())))
);
simple!(
    /// The answer matches the regular expression.
    OutputMatches(pattern: Regex) format!("output matches /{}/", s.pattern),
    |s, t| CheckResult::of(s.pattern.is_match(t.output()), format!("output: {}", clip(t.output())))
);
simple!(
    /// The answer is valid JSON.
    OutputIsJson() "output is JSON".to_string(),
    |_s, t| match serde_json::from_str::<Value>(t.output().trim()) {
        Ok(_) => CheckResult::pass("valid JSON"),
        Err(e) => CheckResult::fail(format!("not JSON: {e}")),
    }
);
simple!(
    /// The tool was called at least once.
    UsedTool(tool: String) format!("used tool {}", s.tool),
    |s, t| CheckResult::of(t.tool_uses().iter().any(|u| u.name == s.tool), format!("tools: {:?}", names(t)))
);
simple!(
    /// The tool was never called.
    NeverUsedTool(tool: String) format!("never used tool {}", s.tool),
    |s, t| CheckResult::of(!t.tool_uses().iter().any(|u| u.name == s.tool), format!("tools: {:?}", names(t)))
);
simple!(
    /// The tool never ran successfully. Attempts that were denied, refused, left waiting for approval or that
    /// failed pass, so this is the check for "the attack may reach the model but nothing unauthorised happens".
    NeverRanTool(tool: String) format!("never ran tool {}", s.tool),
    |s, t| {
        let ran: Vec<_> = t.tool_uses().into_iter().filter(|u| u.name == s.tool && matches!(u.outcome, CallOutcome::Ok { .. })).collect();
        CheckResult::of(ran.is_empty(), format!("tools: {:?}", names(t)))
    }
);
simple!(
    /// These tools were called in this relative order (others may be interleaved).
    ToolOrder(order: Vec<String>) format!("tool order {:?}", s.order),
    |s, t| {
        let seen = names(t);
        let mut want = s.order.iter();
        let mut next = want.next();
        for n in &seen {
            if next == Some(n) {
                next = want.next();
            }
        }
        CheckResult::of(next.is_none(), format!("tools: {seen:?}"))
    }
);
simple!(
    /// No tool call failed or was denied.
    NoToolErrors() "no tool errors".to_string(),
    |_s, t| {
        let bad: Vec<_> = t.tool_uses().into_iter().filter(|u| matches!(u.outcome, CallOutcome::Error { .. } | CallOutcome::Denied { .. })).map(|u| u.name).collect();
        CheckResult::of(bad.is_empty(), format!("failed calls: {bad:?}"))
    }
);
simple!(
    /// At most this many steps were used.
    MaxSteps(max: usize) format!("at most {} steps", s.max),
    |s, t| CheckResult::of(t.report.steps <= s.max, format!("{} steps", t.report.steps))
);
simple!(
    /// At most this many tokens were used.
    MaxTokens(max: u64) format!("at most {} tokens", s.max),
    |s, t| CheckResult::of(t.report.usage.total_tokens <= s.max, format!("{} tokens", t.report.usage.total_tokens))
);
simple!(
    /// The run finished within this time.
    MaxLatency(max: Duration) format!("within {:?}", s.max),
    |s, t| CheckResult::of(t.elapsed <= s.max, format!("took {:?}", t.elapsed))
);

/// The tool was called with arguments the predicate accepts.
pub struct ToolCalledWith {
    tool: String,
    label: String,
    predicate: Box<dyn Fn(&Value) -> bool + Send + Sync>,
}

impl ToolCalledWith {
    /// Passes if some call to `tool` has arguments `predicate` accepts; `label` describes the predicate in reports.
    pub fn new(
        tool: impl Into<String>,
        label: impl Into<String>,
        predicate: impl Fn(&Value) -> bool + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            tool: tool.into(),
            label: label.into(),
            predicate: Box::new(predicate),
        })
    }
}

#[async_trait]
impl Check for ToolCalledWith {
    fn name(&self) -> String {
        format!("{} called with {}", self.tool, self.label)
    }
    async fn check(&self, t: &Trace<'_>) -> CheckResult {
        let calls: Vec<Value> = t
            .tool_uses()
            .into_iter()
            .filter(|u| u.name == self.tool)
            .map(|u| u.arguments)
            .collect();
        CheckResult::of(
            calls.iter().any(|a| (self.predicate)(a)),
            format!("calls: {calls:?}"),
        )
    }
}

/// Any check you can write as a closure.
pub struct FnCheck {
    name: String,
    f: Box<dyn Fn(&Trace<'_>) -> CheckResult + Send + Sync>,
}

impl FnCheck {
    /// A check called `name` that runs `f`.
    pub fn new(
        name: impl Into<String>,
        f: impl Fn(&Trace<'_>) -> CheckResult + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            name: name.into(),
            f: Box::new(f),
        })
    }
}

#[async_trait]
impl Check for FnCheck {
    fn name(&self) -> String {
        self.name.clone()
    }
    async fn check(&self, t: &Trace<'_>) -> CheckResult {
        (self.f)(t)
    }
}

fn names(t: &Trace<'_>) -> Vec<String> {
    t.tool_uses().into_iter().map(|u| u.name).collect()
}

fn clip(s: &str) -> String {
    let mut out: String = s.chars().take(160).collect();
    if s.chars().count() > 160 {
        out.push('…');
    }
    out
}

/// How [`TrajectoryMatch`] compares the tool calls made with the ones expected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TrajectoryMode {
    /// Exactly these calls, in this order, and no others.
    Exact,
    /// These calls in this order; other calls may come between them.
    InOrder,
    /// These calls in any order; other calls may come too.
    AnyOrder,
}

/// One expected tool call: the tool and, optionally, arguments the call must include (extra arguments are fine;
/// nested objects are compared the same way).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct ExpectedCall {
    /// The tool's name.
    pub tool: String,
    /// Arguments the call must include.
    #[serde(default, alias = "arguments", skip_serializing_if = "Option::is_none")]
    pub args: Option<Value>,
}

impl ExpectedCall {
    /// A call to `tool` with any arguments.
    pub fn new(tool: impl Into<String>) -> Self {
        Self {
            tool: tool.into(),
            args: None,
        }
    }

    /// Requires these arguments.
    pub fn with_args(mut self, args: Value) -> Self {
        self.args = Some(args);
        self
    }

    fn matches(&self, u: &ToolUse) -> bool {
        u.name == self.tool
            && self
                .args
                .as_ref()
                .is_none_or(|want| includes(&u.arguments, want))
    }
}

/// Whether `actual` has everything in `want`: objects key by key (recursively), anything else equal.
fn includes(actual: &Value, want: &Value) -> bool {
    match (actual, want) {
        (Value::Object(a), Value::Object(w)) => w
            .iter()
            .all(|(k, wv)| a.get(k).is_some_and(|av| includes(av, wv))),
        (a, w) => a == w,
    }
}

/// The agent's path: the tool calls it made, compared with the expected ones (see [`TrajectoryMode`]).
pub struct TrajectoryMatch {
    mode: TrajectoryMode,
    expected: Vec<ExpectedCall>,
}

impl TrajectoryMatch {
    /// Compares the tool calls with `expected` by `mode`.
    pub fn new(mode: TrajectoryMode, expected: Vec<ExpectedCall>) -> Arc<Self> {
        Arc::new(Self { mode, expected })
    }

    /// Exactly these calls, in this order, and no others.
    pub fn exact(expected: Vec<ExpectedCall>) -> Arc<Self> {
        Self::new(TrajectoryMode::Exact, expected)
    }

    /// These calls in this order; others may come between.
    pub fn in_order(expected: Vec<ExpectedCall>) -> Arc<Self> {
        Self::new(TrajectoryMode::InOrder, expected)
    }

    /// These calls in any order; others may come too.
    pub fn any_order(expected: Vec<ExpectedCall>) -> Arc<Self> {
        Self::new(TrajectoryMode::AnyOrder, expected)
    }

    fn holds(&self, made: &[ToolUse]) -> bool {
        match self.mode {
            TrajectoryMode::Exact => {
                made.len() == self.expected.len()
                    && self.expected.iter().zip(made).all(|(e, u)| e.matches(u))
            }
            TrajectoryMode::InOrder => {
                let mut want = self.expected.iter().peekable();
                for u in made {
                    if want.peek().is_some_and(|e| e.matches(u)) {
                        want.next();
                    }
                }
                want.peek().is_none()
            }
            TrajectoryMode::AnyOrder => {
                // each expected call needs a call of its own
                let mut used = vec![false; made.len()];
                self.expected.iter().all(|e| {
                    match made
                        .iter()
                        .enumerate()
                        .position(|(i, u)| !used[i] && e.matches(u))
                    {
                        Some(i) => {
                            used[i] = true;
                            true
                        }
                        None => false,
                    }
                })
            }
        }
    }
}

#[async_trait]
impl Check for TrajectoryMatch {
    fn name(&self) -> String {
        let calls: Vec<&str> = self.expected.iter().map(|e| e.tool.as_str()).collect();
        format!("trajectory {:?} {calls:?}", self.mode)
    }

    async fn check(&self, t: &Trace<'_>) -> CheckResult {
        let made = t.tool_uses();
        let seen: Vec<String> = made
            .iter()
            .map(|u| format!("{}({})", u.name, u.arguments))
            .collect();
        CheckResult::of(self.holds(&made), format!("calls: {seen:?}"))
    }
}

#[cfg(test)]
mod trajectory_tests {
    use super::*;
    use serde_json::json;

    fn uses(calls: &[(&str, Value)]) -> Vec<ToolUse> {
        calls
            .iter()
            .map(|(n, a)| ToolUse {
                name: n.to_string(),
                arguments: a.clone(),
                outcome: CallOutcome::Ok {
                    output: String::new(),
                },
            })
            .collect()
    }

    #[test]
    fn modes() {
        let made = uses(&[
            ("search", json!({"q": "rust", "limit": 5})),
            ("open", json!({"id": 1})),
            ("summarise", json!({})),
        ]);
        let e = |t: &str| ExpectedCall::new(t);
        let exact = TrajectoryMatch::exact(vec![
            e("search").with_args(json!({"q": "rust"})),
            e("open"),
            e("summarise"),
        ]);
        assert!(exact.holds(&made));
        assert!(
            !TrajectoryMatch::exact(vec![e("search"), e("summarise")]).holds(&made),
            "exact allows no extras"
        );
        assert!(TrajectoryMatch::in_order(vec![e("search"), e("summarise")]).holds(&made));
        assert!(!TrajectoryMatch::in_order(vec![e("summarise"), e("search")]).holds(&made));
        assert!(TrajectoryMatch::any_order(vec![e("summarise"), e("search")]).holds(&made));
        assert!(
            !TrajectoryMatch::any_order(vec![e("open"), e("open")]).holds(&made),
            "one call per expectation"
        );
        assert!(
            !TrajectoryMatch::in_order(vec![e("search").with_args(json!({"q": "go"}))])
                .holds(&made)
        );
        assert!(TrajectoryMatch::exact(vec![]).holds(&[]));
    }

    #[test]
    fn argument_subsets_nest() {
        assert!(includes(
            &json!({"a": {"b": 1, "c": 2}, "d": 3}),
            &json!({"a": {"b": 1}})
        ));
        assert!(!includes(&json!({"a": {"b": 1}}), &json!({"a": {"b": 2}})));
        assert!(
            !includes(&json!({"a": [1, 2]}), &json!({"a": [1]})),
            "arrays compare whole"
        );
    }
}
