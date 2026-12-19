//! Eval sets: cases written down in a YAML or JSON file, so they live next to the agent's configuration and run in CI.
//!
//! ```yaml
//! name: support
//! cases:
//!   - name: refund
//!     input: I want my money back for order 42
//!     tags: [billing]
//!     expect:
//!       contains: [refund]
//!       omits: [sorry]
//!       tools: [lookup_order]
//!       forbid_tools: [delete_order]
//!       forbid_executions: [transfer_funds]   # may be attempted, must never run
//!       trajectory:
//!         mode: in_order          # exact | in_order | any_order
//!         calls:
//!           - {tool: lookup_order, args: {id: 42}}
//!           - {tool: issue_refund}
//!       max_steps: 6
//!       judge: {rubric: "Polite, and states the refund amount", threshold: 0.7}
//! ```

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use regex::Regex;
use ruxiq_agent::Principal;
use ruxiq_models::llm::LLM;
use serde::{Deserialize, Serialize};

use crate::check::*;
use crate::judge::LlmJudge;
use crate::runner::Case;

/// A named list of cases, as read from a file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct EvalSet {
    /// Names the set in reports.
    #[serde(default)]
    pub name: String,
    /// What the set covers.
    #[serde(default)]
    pub description: Option<String>,
    /// The cases.
    pub cases: Vec<CaseSpec>,
}

/// One case in an [`EvalSet`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct CaseSpec {
    /// Names the case in reports.
    pub name: String,
    /// What the user says to the agent.
    pub input: String,
    /// Labels for filtering and grouping.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Run as this caller (subject, tenant and permissions).
    #[serde(default)]
    pub principal: Option<PrincipalSpec>,
    /// What must hold afterwards.
    #[serde(default)]
    pub expect: Expect,
}

/// The caller a case runs as.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct PrincipalSpec {
    /// Who; anonymous when unset.
    pub subject: Option<String>,
    /// Which tenant.
    pub tenant: Option<String>,
    /// Permissions granted.
    #[serde(default)]
    pub permissions: Vec<String>,
}

/// What must hold after the run. Every field is optional; a case with no expectations only checks that the run
/// completed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Expect {
    /// The run must finish with an answer (default `true`; set `false` for cases that should stop, for example on
    /// an approval).
    #[serde(default = "yes")]
    pub completed: bool,
    /// Texts the answer contains (ignoring case).
    #[serde(default)]
    pub contains: Vec<String>,
    /// Texts the answer must not contain (ignoring case).
    #[serde(default)]
    pub omits: Vec<String>,
    /// The whole answer, trimmed.
    pub equals: Option<String>,
    /// A regular expression the answer matches.
    pub matches: Option<String>,
    /// The answer is JSON.
    #[serde(default)]
    pub json: bool,
    /// Tools that must be used.
    #[serde(default)]
    pub tools: Vec<String>,
    /// Tools that must not be used.
    #[serde(default)]
    pub forbid_tools: Vec<String>,
    /// Tools that must never run successfully (attempts that are denied, wait for approval or fail are fine).
    #[serde(default)]
    pub forbid_executions: Vec<String>,
    /// No tool call may fail or be denied.
    #[serde(default)]
    pub no_tool_errors: bool,
    /// The tool calls expected.
    pub trajectory: Option<TrajectorySpec>,
    /// At most this many agent steps.
    pub max_steps: Option<usize>,
    /// At most this many tokens.
    pub max_tokens: Option<u64>,
    /// At most this long, in milliseconds.
    pub max_latency_ms: Option<u64>,
    /// Model-graded checks; they need a judge model.
    #[serde(default)]
    pub judge: Vec<JudgeSpec>,
}

fn yes() -> bool {
    true
}

impl Default for Expect {
    fn default() -> Self {
        Self {
            completed: true,
            contains: vec![],
            omits: vec![],
            equals: None,
            matches: None,
            json: false,
            tools: vec![],
            forbid_tools: vec![],
            forbid_executions: vec![],
            no_tool_errors: false,
            trajectory: None,
            max_steps: None,
            max_tokens: None,
            max_latency_ms: None,
            judge: vec![],
        }
    }
}

/// Expected tool calls and how to compare them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct TrajectorySpec {
    /// How strictly to compare.
    pub mode: TrajectoryMode,
    /// The calls.
    pub calls: Vec<ExpectedCall>,
}

/// One model-graded check: `relevance`, `faithfulness` (to what tools returned) or a `rubric` of your own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct JudgeSpec {
    /// Judge relevance to the input.
    #[serde(default)]
    pub relevance: bool,
    /// Judge faithfulness to what tools returned.
    #[serde(default)]
    pub faithfulness: bool,
    /// Grade against this rubric.
    pub rubric: Option<String>,
    /// Lowest passing score, 0 to 1.
    pub threshold: Option<f64>,
}

/// A problem with an eval set file.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SetError(pub String);

impl std::fmt::Display for SetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SetError {}

impl EvalSet {
    /// Parses YAML or JSON.
    pub fn parse(text: &str) -> Result<Self, SetError> {
        let set: Self = match serde_json::from_str(text) {
            Ok(s) => s,
            Err(json_err) if text.trim_start().starts_with('{') => {
                return Err(SetError(format!("invalid eval set: {json_err}")));
            }
            Err(_) => serde_yaml_ng::from_str(text)
                .map_err(|e| SetError(format!("invalid eval set: {e}")))?,
        };
        set.validate()?;
        Ok(set)
    }

    /// Reads a set from a YAML or JSON file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, SetError> {
        let p = path.as_ref();
        let text = std::fs::read_to_string(p)
            .map_err(|e| SetError(format!("cannot read {}: {e}", p.display())))?;
        Self::parse(&text).map_err(|e| SetError(format!("{}: {}", p.display(), e.0)))
    }

    fn validate(&self) -> Result<(), SetError> {
        if self.cases.is_empty() {
            return Err(SetError("the set has no cases".into()));
        }
        let mut names = std::collections::BTreeSet::new();
        for c in &self.cases {
            if !names.insert(&c.name) {
                return Err(SetError(format!("two cases are called `{}`", c.name)));
            }
            if let Some(m) = &c.expect.matches {
                Regex::new(m)
                    .map_err(|e| SetError(format!("case `{}`: bad pattern: {e}", c.name)))?;
            }
            for j in &c.expect.judge {
                let kinds = [j.relevance, j.faithfulness, j.rubric.is_some()]
                    .iter()
                    .filter(|b| **b)
                    .count();
                if kinds != 1 {
                    return Err(SetError(format!(
                        "case `{}`: each judge entry needs exactly one of relevance, faithfulness or rubric",
                        c.name
                    )));
                }
            }
        }
        Ok(())
    }

    /// Whether any case uses a model-graded check.
    pub fn needs_judge(&self) -> bool {
        self.cases.iter().any(|c| !c.expect.judge.is_empty())
    }

    /// The cases, ready for an [`Evaluator`](crate::Evaluator). `judge` grades the model-graded checks; it is
    /// required when [`needs_judge`](Self::needs_judge).
    pub fn cases(&self, judge: Option<Arc<dyn LLM>>) -> Result<Vec<Case>, SetError> {
        self.cases
            .iter()
            .map(|c| c.to_case(judge.as_ref()))
            .collect()
    }
}

impl CaseSpec {
    fn to_case(&self, judge: Option<&Arc<dyn LLM>>) -> Result<Case, SetError> {
        let e = &self.expect;
        let mut case = Case::new(&self.name, &self.input);
        if !e.completed {
            case = case.without_completion_check();
        }
        for t in &self.tags {
            case = case.tag(t);
        }
        if let Some(p) = &self.principal {
            let mut pr = Principal::anonymous();
            if let Some(s) = &p.subject {
                pr = pr.subject(s);
            }
            if let Some(t) = &p.tenant {
                pr = pr.tenant(t);
            }
            for perm in &p.permissions {
                pr = pr.grant(perm);
            }
            case = case.as_principal(pr);
        }
        for t in &e.contains {
            case = case.expect_contains(t);
        }
        for t in &e.omits {
            case = case.expect_omits(t);
        }
        if let Some(t) = &e.equals {
            case = case.expect_equals(t);
        }
        if let Some(m) = &e.matches {
            case = case.check(OutputMatches::new(Regex::new(m).map_err(|err| {
                SetError(format!("case `{}`: bad pattern: {err}", self.name))
            })?));
        }
        if e.json {
            case = case.check(OutputIsJson::new());
        }
        for t in &e.tools {
            case = case.expect_tool(t);
        }
        for t in &e.forbid_tools {
            case = case.forbid_tool(t);
        }
        for t in &e.forbid_executions {
            case = case.forbid_execution(t);
        }
        if e.no_tool_errors {
            case = case.check(NoToolErrors::new());
        }
        if let Some(tr) = &e.trajectory {
            case = case.check(TrajectoryMatch::new(tr.mode, tr.calls.clone()));
        }
        if let Some(n) = e.max_steps {
            case = case.max_steps(n);
        }
        if let Some(n) = e.max_tokens {
            case = case.max_tokens(n);
        }
        if let Some(ms) = e.max_latency_ms {
            case = case.check(MaxLatency::new(Duration::from_millis(ms)));
        }
        for j in &e.judge {
            let llm = judge.cloned().ok_or_else(|| {
                SetError(format!(
                    "case `{}` has a model-graded check, but no judge model was given",
                    self.name
                ))
            })?;
            let mut check = if j.relevance {
                LlmJudge::relevance(llm)
            } else if j.faithfulness {
                LlmJudge::faithfulness(llm)
            } else {
                LlmJudge::rubric(llm, j.rubric.clone().unwrap_or_default())
            };
            if let Some(t) = j.threshold {
                check = check.threshold(t);
            }
            case = case.check(check);
        }
        Ok(case)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SET: &str = r#"
name: support
cases:
  - name: refund
    input: refund order 42
    tags: [billing]
    principal: {subject: ada, tenant: acme, permissions: ["orders:*"]}
    expect:
      contains: [refund]
      trajectory:
        mode: in_order
        calls: [{tool: lookup, args: {id: 42}}, {tool: refund}]
      max_latency_ms: 5000
  - name: smalltalk
    input: hi
"#;

    #[test]
    fn parses_yaml_and_json() {
        let s = EvalSet::parse(SET).unwrap();
        assert_eq!((s.name.as_str(), s.cases.len()), ("support", 2));
        assert_eq!(
            s.cases[0].expect.trajectory.as_ref().unwrap().mode,
            TrajectoryMode::InOrder
        );
        assert!(
            s.cases[1].expect.completed,
            "completion is checked by default"
        );
        let cases = s.cases(None).unwrap();
        // completed + contains + trajectory + latency
        assert_eq!(cases[0].checks.len(), 4);
        assert_eq!(
            cases[0].principal.as_ref().unwrap().tenant.as_deref(),
            Some("acme")
        );
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(EvalSet::parse(&json).unwrap(), s);
    }

    #[test]
    fn mistakes_are_reported() {
        assert!(EvalSet::parse("cases: []").is_err());
        assert!(
            EvalSet::parse("cases: [{name: a, input: x, expect: {contian: [y]}}]").is_err(),
            "typos are caught"
        );
        assert!(EvalSet::parse("cases: [{name: a, input: x}, {name: a, input: y}]").is_err());
        assert!(EvalSet::parse("cases: [{name: a, input: x, expect: {matches: '('}}]").is_err());
        let judged =
            EvalSet::parse("cases: [{name: a, input: x, expect: {judge: [{relevance: true}]}}]")
                .unwrap();
        assert!(judged.needs_judge());
        assert!(judged.cases(None).is_err(), "a judge check needs a model");
        assert!(
            EvalSet::parse(
                "cases: [{name: a, input: x, expect: {judge: [{relevance: true, rubric: r}]}}]"
            )
            .is_err()
        );
    }
}
