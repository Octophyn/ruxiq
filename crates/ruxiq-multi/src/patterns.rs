//! Fixed ways of combining agents: supervisor, pipeline, mixture, council, debate.

use std::sync::{Arc, Mutex};

use futures_util::future::join_all;
use ruxiq_agent::{Agent, AgentBuilder, RunOptions, RunReport, RunStatus};
use ruxiq_models::response::TokenUsage;

use crate::agent_tool::AgentTool;
use crate::error::{MultiError, Result};

/// An agent a supervisor can delegate to.
#[derive(Clone)]
pub struct Worker {
    /// The tool name the supervisor calls it by.
    pub name: String,
    /// What it does and what input it expects, for the supervisor.
    pub description: String,
    /// The agent.
    pub agent: Arc<Agent>,
}

impl Worker {
    /// A worker called `name`.
    pub fn new(name: impl Into<String>, description: impl Into<String>, agent: Arc<Agent>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            agent,
        }
    }
}

/// Gives the builder's agent each worker as a tool, so it plans, delegates and combines the results.
/// Delegation is limited in depth, and the supervisor sees only what each worker answers.
pub fn supervise(builder: AgentBuilder, workers: &[Worker]) -> AgentBuilder {
    workers.iter().fold(builder, |b, w| {
        b.tool(Arc::new(AgentTool::new(
            w.name.clone(),
            w.description.clone(),
            w.agent.clone(),
        )))
    })
}

/// Who ran and what it cost, across every run of a pattern — failed ones included.
#[derive(Default)]
pub(crate) struct Tally {
    pub(crate) usage: TokenUsage,
    pub(crate) runs: Vec<(String, String)>,
}

impl Tally {
    pub(crate) fn record(&mut self, agent: &str, report: &RunReport) {
        self.usage.add(report.usage);
        self.runs.push((agent.to_string(), report.run_id.clone()));
    }
}

async fn answer(
    agent: &Agent,
    task: String,
    opts: &RunOptions,
    tally: &Mutex<Tally>,
) -> Result<RunReport> {
    let report = agent.run_with(task, opts.clone()).await?;
    tally
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .record(agent.name(), &report);
    if report.status != RunStatus::Completed {
        return Err(MultiError::Unfinished {
            agent: agent.name().to_string(),
            status: format!("{:?}", report.status),
        });
    }
    Ok(report)
}

/// The output of each stage and the last one.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PipelineReport {
    /// What each stage produced, in order.
    pub outputs: Vec<String>,
    /// The last stage's output.
    pub output: String,
    /// Model tokens across every run.
    pub usage: TokenUsage,
    /// `(agent name, run id)` of every run, in order: who did what.
    pub runs: Vec<(String, String)>,
}

/// Runs the agents in order; each gets the original task plus the previous stage's output.
pub async fn pipeline(
    stages: &[Arc<Agent>],
    task: &str,
    opts: RunOptions,
) -> Result<PipelineReport> {
    if stages.is_empty() {
        return Err(MultiError::Setup(
            "a pipeline needs at least one stage".into(),
        ));
    }
    let tally = Mutex::new(Tally::default());
    let mut outputs: Vec<String> = vec![];
    for (i, stage) in stages.iter().enumerate() {
        let input = match outputs.last() {
            None => task.to_string(),
            Some(prev) => format!(
                "Original task:\n{task}\n\nOutput of the previous stage (stage {i} of {}):\n{prev}\n\nDo your part and reply with your result.",
                stages.len()
            ),
        };
        outputs.push(
            answer(stage, input, &opts, &tally)
                .await?
                .output
                .unwrap_or_default(),
        );
    }
    let tally = tally.into_inner().unwrap_or_else(|e| e.into_inner());
    Ok(PipelineReport {
        output: outputs.last().cloned().unwrap_or_default(),
        outputs,
        usage: tally.usage,
        runs: tally.runs,
    })
}

/// What the members said and what the aggregator made of it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PanelReport {
    /// `(member name, answer)` for each member that answered.
    pub answers: Vec<(String, String)>,
    /// Members that failed, with why.
    pub failures: Vec<(String, String)>,
    /// The aggregator's combined answer.
    pub output: String,
    /// Model tokens across every run, failed members' included.
    pub usage: TokenUsage,
    /// `(agent name, run id)` of every run: who did what.
    pub runs: Vec<(String, String)>,
}

async fn panel(
    members: &[Arc<Agent>],
    chair: &Agent,
    task: &str,
    opts: &RunOptions,
    min_answers: usize,
    instruction: &str,
) -> Result<PanelReport> {
    if members.is_empty() {
        return Err(MultiError::Setup("at least one member is needed".into()));
    }
    let tally = Mutex::new(Tally::default());
    let results = join_all(
        members
            .iter()
            .map(|m| answer(m, task.to_string(), opts, &tally)),
    )
    .await;
    let (mut answers, mut failures) = (vec![], vec![]);
    for (m, r) in members.iter().zip(results) {
        match r {
            Ok(rep) => answers.push((m.name().to_string(), rep.output.unwrap_or_default())),
            Err(e) => failures.push((m.name().to_string(), e.to_string())),
        }
    }
    if answers.len() < min_answers.max(1) {
        return Err(MultiError::NoAnswers);
    }
    let listed = answers
        .iter()
        .enumerate()
        .map(|(i, (n, a))| format!("Answer {} (from {n}):\n{a}", i + 1))
        .collect::<Vec<_>>()
        .join("\n\n");
    let output = answer(
        chair,
        format!("Task:\n{task}\n\n{listed}\n\n{instruction}"),
        opts,
        &tally,
    )
    .await?
    .output
    .unwrap_or_default();
    let tally = tally.into_inner().unwrap_or_else(|e| e.into_inner());
    Ok(PanelReport {
        answers,
        failures,
        output,
        usage: tally.usage,
        runs: tally.runs,
    })
}

/// Mixture of agents: the proposers answer in parallel, then the aggregator writes one answer that
/// keeps the best of them. Needs `min_answers` successes (at least one).
pub async fn mixture_of_agents(
    proposers: &[Arc<Agent>],
    aggregator: &Agent,
    task: &str,
    min_answers: usize,
    opts: RunOptions,
) -> Result<PanelReport> {
    panel(proposers, aggregator, task, &opts, min_answers, "Combine these into one answer that is better than any single one. Resolve disagreements by reasoning, not by averaging. Reply with the final answer only.").await
}

/// A council: the members answer in parallel and the chair reports the majority view, noting dissent.
pub async fn council(
    members: &[Arc<Agent>],
    chair: &Agent,
    question: &str,
    min_answers: usize,
    opts: RunOptions,
) -> Result<PanelReport> {
    panel(members, chair, question, &opts, min_answers, "You chair this council. State the view most members agree on, and briefly note any significant dissent. Reply with the decision and the reasoning.").await
}

/// The exchange and the judge's ruling.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DebateReport {
    /// `(speaker, statement)` in order.
    pub transcript: Vec<(String, String)>,
    /// The judge's ruling.
    pub ruling: String,
    /// Model tokens across every run.
    pub usage: TokenUsage,
    /// `(agent name, run id)` of every run, in order: who did what.
    pub runs: Vec<(String, String)>,
}

/// Debate: the debaters take turns for `rounds` rounds, each seeing everything said so far; then the judge rules.
pub async fn debate(
    debaters: &[Arc<Agent>],
    judge: &Agent,
    topic: &str,
    rounds: usize,
    opts: RunOptions,
) -> Result<DebateReport> {
    if debaters.len() < 2 {
        return Err(MultiError::Setup(
            "a debate needs at least two debaters".into(),
        ));
    }
    let tally = Mutex::new(Tally::default());
    let mut transcript: Vec<(String, String)> = vec![];
    for round in 1..=rounds.max(1) {
        for d in debaters {
            let said = if transcript.is_empty() {
                "Nothing has been said yet.".to_string()
            } else {
                transcript
                    .iter()
                    .map(|(n, t)| format!("{n}: {t}"))
                    .collect::<Vec<_>>()
                    .join("\n\n")
            };
            let prompt = format!(
                "Debate topic: {topic}\n\nRound {round} of {rounds}. So far:\n{said}\n\nYou are {}. Make your strongest argument and answer the points made against yours. Be brief.",
                d.name()
            );
            transcript.push((
                d.name().to_string(),
                answer(d, prompt, &opts, &tally)
                    .await?
                    .output
                    .unwrap_or_default(),
            ));
        }
    }
    let all = transcript
        .iter()
        .map(|(n, t)| format!("{n}: {t}"))
        .collect::<Vec<_>>()
        .join("\n\n");
    let ruling = answer(judge, format!("Debate topic: {topic}\n\nThe debate:\n{all}\n\nRule on the topic. Give the verdict and the decisive reasons."), &opts, &tally).await?.output.unwrap_or_default();
    let tally = tally.into_inner().unwrap_or_else(|e| e.into_inner());
    Ok(DebateReport {
        transcript,
        ruling,
        usage: tally.usage,
        runs: tally.runs,
    })
}
