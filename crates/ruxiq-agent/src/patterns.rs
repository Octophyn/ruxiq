//! Higher-level behaviours built on the core loop: typed answers, planning and self-review.

use ruxiq_models::prompt::{Message, Prompt, PromptConfig};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;

use crate::agent::{Agent, RunOptions, RunReport};
use crate::error::{AgentError, Result};
use crate::state::RunStatus;

/// A plan and the run that carried it out.
#[derive(Debug, Clone)]
pub struct PlanReport {
    /// The plan's steps.
    pub plan: Vec<String>,
    /// How many plan steps were completed.
    pub completed_steps: usize,
    /// The last run; its status says whether the whole plan succeeded.
    pub report: RunReport,
}

/// A typed answer with the run that produced it.
#[derive(Debug, Clone)]
pub struct TypedReport<T> {
    /// The parsed answer.
    pub value: T,
    /// The run that produced it.
    pub report: RunReport,
}

/// Pulls a JSON value out of model text that may be fenced or surrounded by prose.
pub(crate) fn extract_json(text: &str) -> &str {
    let t = text.trim();
    let t = t
        .strip_prefix("```json")
        .or_else(|| t.strip_prefix("```"))
        .map(|r| r.trim_end().trim_end_matches("```").trim())
        .unwrap_or(t);
    let start = t.find(['{', '[']);
    let end = t.rfind(['}', ']']);
    match (start, end) {
        (Some(s), Some(e)) if e >= s => &t[s..=e],
        _ => t,
    }
}

impl Agent {
    /// One tool-less model call, outside any run.
    /// One model call outside a run (summaries, reviews, repairs, plans). Returns the text and the
    /// tokens it used, which the caller adds to the run it serves.
    pub(crate) async fn complete(
        &self,
        system: &str,
        user: String,
    ) -> Result<(String, ruxiq_models::response::TokenUsage)> {
        // timeout and retries applied here, as for steps of a run
        let pc = PromptConfig::builder()
            .system_prompt(system.to_string())
            .max_retries(0)
            .no_timeout();
        let prompt = Prompt::new("", pc.build()).with_history(vec![Message::user(user)]);
        let reply = ruxiq_models::reliability::with_retry(
            self.config.model_timeout,
            self.config.model_retries,
            || self.llm.run(prompt.clone()),
        )
        .await?;
        Ok((reply.text, reply.usage))
    }

    /// Runs the agent and parses its final answer as `T`. If the answer is not valid,
    /// the model is told what was wrong and asked again, up to `repairs` times.
    pub async fn run_typed<T>(
        &self,
        input: impl Into<String>,
        opts: RunOptions,
        repairs: usize,
    ) -> Result<TypedReport<T>>
    where
        T: DeserializeOwned + JsonSchema,
    {
        let schema = serde_json::to_string(&schemars::schema_for!(T)).unwrap_or_default();
        let ask = format!(
            "{}\n\nYour final answer must be only a JSON value matching this JSON Schema, with no other text:\n{schema}",
            input.into()
        );
        let mut report = self.run_with(ask, opts.clone()).await?;
        for attempt in 0..=repairs {
            if !report.is_completed() {
                return Err(AgentError::State(format!(
                    "the run did not complete: {:?}",
                    report.status
                )));
            }
            let text = report.output.clone().unwrap_or_default();
            match serde_json::from_str::<T>(extract_json(&text)) {
                Ok(value) => return Ok(TypedReport { value, report }),
                Err(e) if attempt == repairs => {
                    return Err(AgentError::State(format!(
                        "the answer is not valid after {attempt} repairs: {e}"
                    )));
                }
                Err(e) => {
                    report = self
                        .reply(
                            report.state,
                            format!("That answer could not be parsed ({e}). Reply again with only the corrected JSON."),
                            opts.clone(),
                        )
                        .await?;
                }
            }
        }
        unreachable!("the loop returns on its last iteration")
    }

    /// Asks the model for a short list of steps for `task`.
    pub async fn plan(&self, task: &str) -> Result<Vec<String>> {
        let (text, _) = self
            .complete(
                "You break tasks into a short ordered list of concrete steps. Reply with only a JSON array of strings, at most 8 steps.",
                format!("Task: {task}"),
            )
            .await?;
        let steps = match serde_json::from_str::<Vec<String>>(extract_json(&text)) {
            Ok(v) => v,
            // models that ignore the format still tend to number their lines
            Err(_) => text
                .lines()
                .map(|l| {
                    l.trim()
                        .trim_start_matches(|c: char| c.is_ascii_digit() || ".-*) ".contains(c))
                        .trim()
                })
                .filter(|l| !l.is_empty())
                .map(String::from)
                .collect(),
        };
        let steps: Vec<String> = steps
            .into_iter()
            .filter(|s| !s.trim().is_empty())
            .take(8)
            .collect();
        if steps.is_empty() {
            return Err(AgentError::State("the model produced no plan".into()));
        }
        Ok(steps)
    }

    /// Plans, then carries out each step in one continuing conversation. Stops at the first step that does not complete.
    pub async fn run_plan(&self, task: impl Into<String>, opts: RunOptions) -> Result<PlanReport> {
        let task = task.into();
        let plan = self.plan(&task).await?;
        let list = plan
            .iter()
            .enumerate()
            .map(|(i, s)| format!("{}. {s}", i + 1))
            .collect::<Vec<_>>()
            .join("\n");
        let mut report: Option<RunReport> = None;
        let mut completed = 0;
        for (i, step) in plan.iter().enumerate() {
            let last = i + 1 == plan.len();
            let msg = if i == 0 {
                format!("Task: {task}\n\nPlan:\n{list}\n\nCarry out step 1: {step}")
            } else {
                format!("Carry out step {}: {step}", i + 1)
            } + if last {
                "\nThis is the last step: finish with the final answer to the task."
            } else {
                "\nBriefly state the result of this step."
            };
            let r = match report.take() {
                None => self.run_with(msg, opts.clone()).await?,
                Some(prev) => self.reply(prev.state, msg, opts.clone()).await?,
            };
            let ok = r.status == RunStatus::Completed;
            report = Some(r);
            if !ok {
                break;
            }
            completed += 1;
        }
        Ok(PlanReport {
            plan,
            completed_steps: completed,
            report: report.expect("a plan has at least one step"),
        })
    }

    /// Runs the agent, has the model review its own answer, and revises up to `max_rounds` times
    /// until the review passes.
    pub async fn run_reflective(
        &self,
        input: impl Into<String>,
        opts: RunOptions,
        max_rounds: usize,
    ) -> Result<RunReport> {
        let task = input.into();
        let mut report = self.run_with(task.clone(), opts.clone()).await?;
        for _ in 0..max_rounds {
            let Some(answer) = report.output.clone().filter(|_| report.is_completed()) else {
                break;
            };
            let (review, used) = self
                .complete(
                    "You review answers. If the answer is correct and complete for the task, reply with exactly OK. Otherwise list the specific problems, briefly.",
                    format!("Task: {task}\n\nAnswer:\n{answer}"),
                )
                .await?;
            // the review is part of the run's cost and counts against its token budget
            report.usage.add(used);
            report.state.usage.add(used);
            if review.trim().trim_matches('.').eq_ignore_ascii_case("ok") {
                break;
            }
            report = self
                .reply(
                    report.state,
                    format!(
                        "A reviewer found problems with your answer:\n{review}\nRevise your answer."
                    ),
                    opts.clone(),
                )
                .await?;
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::extract_json;

    #[test]
    fn json_is_found_in_fences_and_prose() {
        assert_eq!(extract_json("```json\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(extract_json("Sure! [1,2] hope it helps"), "[1,2]");
        assert_eq!(extract_json("plain"), "plain");
    }
}
