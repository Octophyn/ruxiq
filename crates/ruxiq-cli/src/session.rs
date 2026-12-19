//! Running an agent in the terminal: streaming output, approval prompts, conversations.

use std::io::{BufRead, Write};
use std::sync::Arc;

use futures_util::StreamExt;
use ruxiq_agent::{
    Agent, AgentEvent, CallOutcome, Decision, RunOptions, RunReport, RunState, RunStatus,
};

/// How output is shown.
#[derive(Clone, Copy, Default)]
pub struct Show {
    /// Print tool calls and results to stderr.
    pub verbose: bool,
    /// Keep the answer off stdout (`run --json` prints the report there instead).
    pub quiet: bool,
}

/// Answers to approval requests come from here.
pub struct Approvals<'a> {
    input: &'a mut dyn BufRead,
    /// Approve everything without asking.
    pub yes: bool,
}

impl<'a> Approvals<'a> {
    pub fn new(input: &'a mut dyn BufRead, yes: bool) -> Self {
        Self { input, yes }
    }

    fn ask(&mut self, tool: &str, args: &serde_json::Value, reason: &str) -> Decision {
        if self.yes {
            eprintln!("approved `{tool}` (--yes)");
            return Decision::Approve;
        }
        eprint!("\n`{tool}` wants to run with {args}\n  because: {reason}\nAllow? [y/N] ");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        match self.input.read_line(&mut line) {
            Ok(n) if n > 0 && matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes") => {
                Decision::Approve
            }
            // no answer (closed input) is a refusal
            _ => Decision::Deny {
                reason: "the user declined".into(),
            },
        }
    }
}

enum Start {
    New(String),
    Reply(RunState, String),
    Resume(RunState, Vec<(String, Decision)>),
}

async fn once(agent: &Arc<Agent>, start: Start, show: Show) -> Result<(RunReport, bool), String> {
    let opts = RunOptions::default();
    let mut run = match start {
        Start::New(i) => agent.stream(i, opts),
        Start::Reply(s, i) => agent.stream_reply(s, i, opts),
        Start::Resume(s, d) => agent.stream_resume(s, d, opts),
    };
    let mut streamed = false;
    while let Some(ev) = run.next().await {
        match ev {
            AgentEvent::TextDelta { delta, .. } if !show.quiet => {
                streamed = true;
                print!("{delta}");
                let _ = std::io::stdout().flush();
            }
            AgentEvent::ToolCallStarted {
                tool, arguments, ..
            } if show.verbose => eprintln!("→ {tool}({arguments})"),
            AgentEvent::ToolCallFinished {
                tool,
                outcome,
                duration_ms,
                ..
            } if show.verbose => {
                let what = match outcome {
                    CallOutcome::Ok { output } => format!(
                        "ok: {}",
                        output
                            .chars()
                            .take(120)
                            .collect::<String>()
                            .replace('\n', " ")
                    ),
                    CallOutcome::Error { message } => {
                        format!("error: {}", message.chars().take(120).collect::<String>())
                    }
                    CallOutcome::Denied { reason } => format!("denied: {reason}"),
                    CallOutcome::Skipped { reason } => format!("skipped: {reason}"),
                    CallOutcome::Pending => "pending".into(),
                    other => format!("{other:?}"),
                };
                eprintln!("← {tool} ({duration_ms} ms) {what}");
            }
            AgentEvent::Recovery { tool, action, .. } if show.verbose => {
                eprintln!("↻ {tool}: {action}")
            }
            _ => {}
        }
    }
    run.finish()
        .await
        .map(|r| (r, streamed))
        .map_err(|e| e.to_string())
}

/// Runs one turn to its end, asking about approvals as they come up. Prints the answer; returns the report.
pub async fn turn(
    agent: &Arc<Agent>,
    state: Option<RunState>,
    input: String,
    show: Show,
    approvals: &mut Approvals<'_>,
) -> Result<RunReport, String> {
    let start = match state {
        Some(s) if s.status == RunStatus::Completed => Start::Reply(s, input),
        _ => Start::New(input),
    };
    let (mut report, mut streamed) = once(agent, start, show).await?;
    while report.status == RunStatus::WaitingApproval {
        let decisions: Vec<(String, Decision)> = report
            .pending_approvals
            .iter()
            .map(|p| {
                (
                    p.call_id.clone(),
                    approvals.ask(&p.tool, &p.arguments, &p.reason),
                )
            })
            .collect();
        let (next, s) = once(agent, Start::Resume(report.state.clone(), decisions), show).await?;
        report = next;
        streamed |= s;
    }
    match (&report.status, &report.output) {
        (RunStatus::Completed, Some(_)) if show.quiet => {}
        (RunStatus::Completed, Some(text)) => {
            if streamed {
                println!();
            } else {
                println!("{text}");
            }
        }
        (status, _) => {
            if streamed {
                println!();
            }
            eprintln!("run ended: {}", describe(status));
        }
    }
    Ok(report)
}

pub fn describe(s: &RunStatus) -> String {
    match s {
        RunStatus::Failed { reason } => format!("failed — {reason}"),
        RunStatus::LimitReached { limit } => format!("hit the {limit:?} limit"),
        other => format!("{other:?}").to_lowercase(),
    }
}
