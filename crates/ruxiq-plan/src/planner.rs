use std::collections::BTreeSet;
use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Message, Prompt, PromptConfig};
use serde::Deserialize;

use crate::error::{PlanError, Result};
use crate::plan::{Plan, Task};

/// What replanning needs to know.
#[derive(Debug, Clone)]
pub struct ReplanInput {
    /// The goal.
    pub goal: String,
    /// Finished tasks `(id, description, result)`: their work stands and need not be redone.
    pub completed: Vec<(String, String, String)>,
    /// The task that failed.
    pub failed: Task,
    /// Why it failed.
    pub error: String,
    /// Tasks that had not run yet.
    pub remaining: Vec<Task>,
}

impl ReplanInput {
    fn used_ids(&self) -> BTreeSet<String> {
        self.completed
            .iter()
            .map(|c| c.0.clone())
            .chain(std::iter::once(self.failed.id.clone()))
            .chain(self.remaining.iter().map(|t| t.id.clone()))
            .collect()
    }
}

/// Turns a goal into tasks, and repairs the plan when a task fails. No method has a default.
#[async_trait]
pub trait Planner: Send + Sync {
    /// Breaks a goal into a plan.
    async fn plan(&self, goal: &str) -> Result<Plan>;

    /// New tasks for the work still to do after a task failed. They may depend on finished tasks, and
    /// their ids must not repeat any id in `input`.
    async fn replan(&self, input: &ReplanInput) -> Result<Vec<Task>>;
}

/// Always returns the plan you give it. For fixed procedures and tests; it cannot replan.
pub struct StaticPlanner(pub Plan);

#[async_trait]
impl Planner for StaticPlanner {
    async fn plan(&self, _goal: &str) -> Result<Plan> {
        Ok(self.0.clone())
    }

    async fn replan(&self, _: &ReplanInput) -> Result<Vec<Task>> {
        Err(PlanError::Planner("a static plan cannot be revised".into()))
    }
}

/// Plans with a model: tasks with dependencies (so independent ones run in parallel), assignees chosen from
/// the workers you describe, estimates of tokens and time, and optional tasks that can be dropped to meet a
/// budget. The reply is validated; a plan with a cycle, an unknown dependency or an unknown assignee is sent back
/// to the model with the reason, up to `repairs` times.
pub struct LlmPlanner {
    llm: Arc<dyn LLM>,
    assignees: Vec<(String, String)>,
    max_tasks: usize,
    max_depth: usize,
    repairs: usize,
}

#[derive(Deserialize)]
struct Raw {
    tasks: Vec<Task>,
}

impl LlmPlanner {
    /// Plans with `llm`: at most 12 tasks, no hierarchy, one repair attempt for an unusable answer.
    pub fn new(llm: Arc<dyn LLM>) -> Self {
        Self {
            llm,
            assignees: vec![],
            max_tasks: 12,
            max_depth: 0,
            repairs: 1,
        }
    }

    /// A worker the planner may assign tasks to, with what it is good at.
    pub fn assignee(mut self, name: impl Into<String>, description: impl Into<String>) -> Self {
        self.assignees.push((name.into(), description.into()));
        self
    }

    /// Most tasks in a plan (default 12).
    pub fn max_tasks(mut self, n: usize) -> Self {
        self.max_tasks = n.max(1);
        self
    }

    /// Tasks the model marks `complex` are broken down again, up to this many levels (default 0: no expansion).
    pub fn hierarchical(mut self, depth: usize) -> Self {
        self.max_depth = depth;
        self
    }

    /// How often an unusable plan is sent back to the model with what was wrong (default 1).
    pub fn repairs(mut self, n: usize) -> Self {
        self.repairs = n;
        self
    }

    fn system(&self) -> String {
        let workers = if self.assignees.is_empty() {
            "There is a single general worker; leave `assignee` out.".to_string()
        } else {
            format!(
                "Assign each task to one of these workers (field `assignee`):\n{}",
                self.assignees
                    .iter()
                    .map(|(n, d)| format!("- {n}: {d}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            )
        };
        format!(
            "You are a planner. Break the goal into at most {} concrete tasks.\n{workers}\n\
             Reply with only JSON: {{\"tasks\": [{{\"id\": \"t1\", \"description\": \"...\", \"depends_on\": [\"...\"], \"assignee\": \"...\", \"est_tokens\": 2000, \"est_secs\": 20, \"optional\": false, \"priority\": 5, \"complex\": false}}]}}.\n\
             Rules: ids are unique; `depends_on` lists only tasks whose results this task needs, so independent tasks can run in parallel; \
             mark nice-to-have tasks `optional` with a `priority` from 1 (drop first) to 10; mark a task `complex` only if it is itself a project needing its own plan; \
             each description must be self-contained.",
            self.max_tasks
        )
    }

    async fn ask(&self, system: String, history: Vec<Message>) -> Result<String> {
        let prompt = Prompt::new(
            "",
            PromptConfig::builder()
                .system_prompt(system)
                .temperature(0.2)
                .build(),
        )
        .with_history(history);
        self.llm
            .run(prompt)
            .await
            .map(|r| r.text)
            .map_err(|e| PlanError::Planner(format!("the planning model failed: {e}")))
    }

    fn parse(&self, text: &str) -> std::result::Result<Vec<Task>, String> {
        let (start, end) = (text.find(['{', '[']), text.rfind(['}', ']']));
        let json = match (start, end) {
            (Some(s), Some(e)) if e >= s => &text[s..=e],
            _ => return Err("the reply contains no JSON".into()),
        };
        serde_json::from_str::<Raw>(json)
            .map(|r| r.tasks)
            .or_else(|_| serde_json::from_str::<Vec<Task>>(json))
            .map_err(|e| format!("the JSON does not match the format: {e}"))
    }

    /// Asks, validates, and asks again with the problem if it is wrong.
    async fn tasks(
        &self,
        system: String,
        request: String,
        goal: &str,
        satisfied: &BTreeSet<String>,
    ) -> Result<Vec<Task>> {
        let mut history = vec![Message::user(request)];
        let mut last_error = String::new();
        for _ in 0..=self.repairs {
            let reply = self.ask(system.clone(), history.clone()).await?;
            let checked = self.parse(&reply).and_then(|tasks| {
                let plan = Plan::new(goal, tasks);
                plan.validate_with(self.max_tasks, satisfied)
                    .map_err(|e| e.to_string())?;
                if !self.assignees.is_empty() {
                    for t in &plan.tasks {
                        if let Some(a) = &t.assignee
                            && !self.assignees.iter().any(|(n, _)| n == a)
                        {
                            return Err(format!(
                                "task `{}` is assigned to unknown worker `{a}`",
                                t.id
                            ));
                        }
                    }
                }
                Ok(plan.tasks)
            });
            match checked {
                Ok(tasks) => return Ok(tasks),
                Err(e) => {
                    history.push(Message::assistant(reply));
                    history.push(Message::user(format!(
                        "That plan was rejected: {e}. Reply again with corrected JSON only."
                    )));
                    last_error = e;
                }
            }
        }
        Err(PlanError::Planner(format!(
            "the model could not produce a valid plan: {last_error}"
        )))
    }

    /// Replaces each `complex` task with a plan of its own.
    async fn expand(&self, goal: &str, mut tasks: Vec<Task>, depth: usize) -> Result<Vec<Task>> {
        if depth >= self.max_depth {
            return Ok(tasks);
        }
        let mut i = 0;
        while i < tasks.len() {
            if !tasks[i].complex {
                i += 1;
                continue;
            }
            let parent = tasks.remove(i);
            let sub = self
                .tasks(
                    self.system(),
                    format!(
                        "Overall goal: {goal}\nBreak this task into subtasks:\n{}",
                        parent.description
                    ),
                    &parent.description,
                    &BTreeSet::new(),
                )
                .await?;
            let sub = Box::pin(self.expand(&parent.description, sub, depth + 1)).await?;
            let rename = |id: &str| format!("{}.{}", parent.id, id);
            let internal: BTreeSet<&str> = sub.iter().map(|t| t.id.as_str()).collect();
            let depended_on: BTreeSet<&str> = sub
                .iter()
                .flat_map(|t| t.depends_on.iter().map(String::as_str))
                .collect();
            let leaves: Vec<String> = sub
                .iter()
                .filter(|t| !depended_on.contains(t.id.as_str()))
                .map(|t| rename(&t.id))
                .collect();
            let expanded: Vec<Task> = sub
                .iter()
                .map(|t| {
                    let mut n = t.clone();
                    n.id = rename(&t.id);
                    n.depends_on = t
                        .depends_on
                        .iter()
                        .filter(|d| internal.contains(d.as_str()))
                        .map(|d| rename(d))
                        .collect();
                    if t.depends_on.iter().all(|d| !internal.contains(d.as_str())) {
                        n.depends_on.extend(parent.depends_on.iter().cloned());
                    }
                    n.complex = false;
                    n.optional |= parent.optional;
                    n
                })
                .collect();
            // whatever needed the parent now needs its final subtasks
            for t in tasks.iter_mut() {
                if let Some(p) = t.depends_on.iter().position(|d| *d == parent.id) {
                    t.depends_on.remove(p);
                    t.depends_on.extend(leaves.iter().cloned());
                }
            }
            let n = expanded.len();
            tasks.splice(i..i, expanded);
            i += n;
        }
        Ok(tasks)
    }
}

#[async_trait]
impl Planner for LlmPlanner {
    async fn plan(&self, goal: &str) -> Result<Plan> {
        let tasks = self
            .tasks(
                self.system(),
                format!("Goal: {goal}"),
                goal,
                &BTreeSet::new(),
            )
            .await?;
        let tasks = self.expand(goal, tasks, 0).await?;
        let plan = Plan::new(goal, tasks);
        plan.validate(usize::MAX)?;
        Ok(plan)
    }

    async fn replan(&self, input: &ReplanInput) -> Result<Vec<Task>> {
        let done = input
            .completed
            .iter()
            .map(|(id, d, r)| {
                format!(
                    "- {id}: {d}\n  result: {}",
                    r.chars().take(300).collect::<String>()
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let left = input
            .remaining
            .iter()
            .map(|t| format!("- {}: {}", t.id, t.description))
            .collect::<Vec<_>>()
            .join("\n");
        let request = format!(
            "Goal: {}\n\nFinished (do not redo):\n{}\n\nFailed task {}: {}\nError: {}\n\nNot yet started:\n{}\n\n\
             Plan the remaining work to still reach the goal, working around the failure. New tasks may depend on finished task ids. \
             Use fresh ids that do not repeat any id above.",
            input.goal,
            if done.is_empty() { "(nothing)" } else { &done },
            input.failed.id,
            input.failed.description,
            input.error,
            if left.is_empty() { "(nothing)" } else { &left },
        );
        // new tasks may depend on finished ones, but no new task may reuse any id already in play
        let finished: BTreeSet<String> = input.completed.iter().map(|c| c.0.clone()).collect();
        let tasks = self
            .tasks(self.system(), request, &input.goal, &finished)
            .await?;
        let in_play = input.used_ids();
        if let Some(t) = tasks.iter().find(|t| in_play.contains(&t.id)) {
            return Err(PlanError::Planner(format!(
                "the new plan reuses the id `{}`",
                t.id
            )));
        }
        Ok(tasks)
    }
}
