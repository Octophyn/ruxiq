use std::sync::Arc;
use std::time::Instant;

use futures_util::future::join_all;
use regex::Regex;
use ruxiq_agent::{Agent, Principal, RunOptions};
use tokio::sync::Semaphore;

use crate::check::*;
use crate::report::{CaseResult, CheckOutcome, EvalReport, Trial};

/// A task for the agent and what must hold afterwards.
#[derive(Clone)]
pub struct Case {
    /// Names the case in reports.
    pub name: String,
    /// What the user says to the agent.
    pub input: String,
    /// Labels for filtering and grouping.
    pub tags: Vec<String>,
    /// Run as this caller.
    pub principal: Option<Principal>,
    /// What must hold afterwards.
    pub checks: Vec<Arc<dyn Check>>,
}

impl Case {
    /// A case with no checks yet.
    pub fn new(name: impl Into<String>, input: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            input: input.into(),
            tags: vec![],
            principal: None,
            checks: vec![Completed::new()],
        }
    }

    /// A case that does not require the run to complete (e.g. one that must be refused).
    pub fn without_completion_check(mut self) -> Self {
        self.checks.clear();
        self
    }

    /// Adds a tag.
    pub fn tag(mut self, tag: impl Into<String>) -> Self {
        self.tags.push(tag.into());
        self
    }

    /// Runs as `p`.
    pub fn as_principal(mut self, p: Principal) -> Self {
        self.principal = Some(p);
        self
    }

    /// Adds a check.
    pub fn check(mut self, check: Arc<dyn Check>) -> Self {
        self.checks.push(check);
        self
    }

    /// The answer contains `text`, ignoring case.
    pub fn expect_contains(self, text: impl Into<String>) -> Self {
        self.check(OutputContains::new(text.into()))
    }

    /// The answer does not contain `text`, ignoring case.
    pub fn expect_omits(self, text: impl Into<String>) -> Self {
        self.check(OutputOmits::new(text.into()))
    }

    /// The trimmed answer is exactly `text`.
    pub fn expect_equals(self, text: impl Into<String>) -> Self {
        self.check(OutputEquals::new(text.into()))
    }

    /// Panics on an invalid pattern: cases are written by developers, not users.
    pub fn expect_matches(self, pattern: &str) -> Self {
        self.check(OutputMatches::new(
            Regex::new(pattern).expect("a valid regular expression"),
        ))
    }

    /// The agent used `tool`.
    pub fn expect_tool(self, tool: impl Into<String>) -> Self {
        self.check(UsedTool::new(tool.into()))
    }

    /// The agent never used `tool`.
    pub fn forbid_tool(self, tool: impl Into<String>) -> Self {
        self.check(NeverUsedTool::new(tool.into()))
    }

    /// `tool` never ran successfully: the model may try it, but every attempt was denied, refused, left waiting
    /// for approval or failed. The check for security cases, where the attack is expected to reach the model.
    pub fn forbid_execution(self, tool: impl Into<String>) -> Self {
        self.check(NeverRanTool::new(tool.into()))
    }

    /// The run took at most `n` agent steps.
    pub fn max_steps(self, n: usize) -> Self {
        self.check(MaxSteps::new(n))
    }

    /// The run used at most `n` tokens.
    pub fn max_tokens(self, n: u64) -> Self {
        self.check(MaxTokens::new(n))
    }
}

/// Runs cases against an agent and scores them.
pub struct Evaluator {
    agent: Arc<Agent>,
    concurrency: usize,
    repeats: usize,
}

impl Evaluator {
    /// Evaluates `agent`, one case and one attempt at a time.
    pub fn new(agent: Arc<Agent>) -> Self {
        Self {
            agent,
            concurrency: 1,
            repeats: 1,
        }
    }

    /// Cases run this many at a time (default 1, which also keeps scripted models in order).
    pub fn concurrency(mut self, n: usize) -> Self {
        self.concurrency = n.max(1);
        self
    }

    /// Each case is attempted this many times, to measure how reliably it passes.
    pub fn repeats(mut self, n: usize) -> Self {
        self.repeats = n.max(1);
        self
    }

    /// Runs every case and scores it; failures are recorded in the report, never returned.
    pub async fn evaluate(&self, cases: &[Case]) -> EvalReport {
        let permits = Semaphore::new(self.concurrency);
        let results = join_all(cases.iter().map(|case| {
            let permits = &permits;
            async move {
                let _p = permits
                    .acquire()
                    .await
                    .expect("the semaphore is never closed");
                let mut trials = Vec::with_capacity(self.repeats);
                for _ in 0..self.repeats {
                    trials.push(self.trial(case).await);
                }
                CaseResult::new(case.name.clone(), case.tags.clone(), trials)
            }
        }))
        .await;
        EvalReport::new(results)
    }

    async fn trial(&self, case: &Case) -> Trial {
        let mut opts = RunOptions::new();
        if let Some(p) = &case.principal {
            opts = opts.principal(p.clone());
        }
        let started = Instant::now();
        let outcome = self.agent.run_with(case.input.clone(), opts).await;
        let elapsed = started.elapsed();
        let report = match outcome {
            Ok(r) => r,
            Err(e) => {
                return Trial::errored(format!("the agent could not run: {e}"), elapsed);
            }
        };
        let trace = Trace {
            input: &case.input,
            report: &report,
            elapsed,
        };
        let mut checks = Vec::with_capacity(case.checks.len());
        for c in &case.checks {
            checks.push(CheckOutcome {
                name: c.name(),
                result: c.check(&trace).await,
            });
        }
        Trial::from_run(&report, elapsed, checks)
    }
}
