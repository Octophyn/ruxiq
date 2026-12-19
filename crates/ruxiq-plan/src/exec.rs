use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use futures_util::stream::FuturesUnordered;
use ruxiq_agent::{Agent, RunOptions, RunStatus};
use serde::Serialize;

use crate::error::{PlanError, Result};
use crate::plan::{Budget, Plan, Task};
use crate::planner::{Planner, ReplanInput};

/// How a task ended.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[non_exhaustive]
pub enum TaskStatus {
    /// It finished; its result is in the record.
    Done,
    /// It failed.
    Failed {
        /// Why.
        error: String,
    },
    /// Not run: a dependency failed or the plan was revised or stopped.
    Skipped {
        /// Why.
        reason: String,
    },
}

/// What happened to one task.
#[derive(Debug, Clone, Serialize)]
pub struct TaskRecord {
    /// The task's id.
    pub id: String,
    /// What it was to do.
    pub description: String,
    /// The worker that ran it.
    pub assignee: String,
    /// How it ended.
    pub status: TaskStatus,
    /// What the worker answered.
    pub result: Option<String>,
    /// Tokens it used.
    pub tokens: u64,
    /// Seconds it took.
    pub secs: f64,
}

/// How executing a plan ended.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ExecutionStatus {
    /// Every required task finished.
    Completed,
    /// A required task failed and replanning could not recover.
    Failed {
        /// Why.
        reason: String,
    },
    /// Stopped because the token or time budget ran out.
    BudgetExceeded {
        /// Which limit.
        reason: String,
    },
    /// The run was cancelled (through `RunOptions::control`): nothing new was started and no replanning
    /// happened; tasks that were running finished or stopped, the rest are recorded as skipped.
    Cancelled,
}

/// What executing a plan produced.
#[derive(Debug, Clone)]
pub struct ExecutionReport {
    /// The goal the plan was for.
    pub goal: String,
    /// How it ended.
    pub status: ExecutionStatus,
    /// Every task, in the order it finished.
    pub tasks: Vec<TaskRecord>,
    /// How many times the plan was revised after a failure.
    pub replans: usize,
    /// The synthesised answer (or, without a synthesizer, the results of the final tasks).
    pub answer: Option<String>,
    /// Tokens used by all tasks and the synthesizer.
    pub tokens: u64,
    /// Wall-clock time.
    pub elapsed: Duration,
    /// Optional tasks dropped to fit the budget: before running, and from revised plans fitted to what was left.
    pub dropped: Vec<String>,
}

impl ExecutionReport {
    /// Whether every required task finished.
    pub fn is_completed(&self) -> bool {
        self.status == ExecutionStatus::Completed
    }

    /// The record of the task `id`.
    pub fn task(&self, id: &str) -> Option<&TaskRecord> {
        self.tasks.iter().find(|t| t.id == id)
    }
}

/// Runs plans with a team of workers: independent tasks in parallel, each task given its dependencies'
/// results, a token and time budget enforced as it goes, and the plan revised when a task fails.
pub struct Executor {
    workers: BTreeMap<String, Arc<Agent>>,
    default_worker: Option<String>,
    planner: Option<Arc<dyn Planner>>,
    synthesizer: Option<Arc<Agent>>,
    max_parallel: usize,
    max_replans: usize,
    budget: Budget,
    context_chars: usize,
}

impl Default for Executor {
    fn default() -> Self {
        Self::new()
    }
}

struct Finished {
    task: Task,
    assignee: String,
    outcome: std::result::Result<String, String>,
    tokens: u64,
    secs: f64,
}

impl Executor {
    /// No workers yet; 4 tasks at a time, up to 2 revisions, no budget.
    pub fn new() -> Self {
        Self {
            workers: BTreeMap::new(),
            default_worker: None,
            planner: None,
            synthesizer: None,
            max_parallel: 4,
            max_replans: 2,
            budget: Budget::default(),
            context_chars: 1500,
        }
    }

    /// Adds a worker. The first one added is the default, used for tasks without an assignee.
    pub fn worker(mut self, name: impl Into<String>, agent: Arc<Agent>) -> Self {
        let name = name.into();
        self.default_worker.get_or_insert_with(|| name.clone());
        self.workers.insert(name, agent);
        self
    }

    /// Lets the executor revise the plan when a task fails.
    pub fn planner(mut self, planner: Arc<dyn Planner>) -> Self {
        self.planner = Some(planner);
        self
    }

    /// An agent that writes the final answer from all the results.
    pub fn synthesizer(mut self, agent: Arc<Agent>) -> Self {
        self.synthesizer = Some(agent);
        self
    }

    /// Most tasks run at the same time (default 4).
    pub fn max_parallel(mut self, n: usize) -> Self {
        self.max_parallel = n.max(1);
        self
    }

    /// Most revisions after failures (default 2).
    pub fn max_replans(mut self, n: usize) -> Self {
        self.max_replans = n;
        self
    }

    /// Token and time limits. Before running, optional tasks are dropped to fit the estimate; while running,
    /// no new task starts once the actual use passes a limit.
    pub fn budget(mut self, b: Budget) -> Self {
        self.budget = b;
        self
    }

    fn worker_for(&self, task: &Task) -> std::result::Result<(String, Arc<Agent>), String> {
        let name = task
            .assignee
            .clone()
            .or_else(|| self.default_worker.clone())
            .ok_or("no workers are configured")?;
        self.workers
            .get(&name)
            .cloned()
            .map(|a| (name.clone(), a))
            .ok_or_else(|| format!("there is no worker called `{name}`"))
    }

    /// Plans the goal with `planner`, then executes.
    pub async fn run_goal(&self, goal: &str, planner: &dyn Planner) -> Result<ExecutionReport> {
        let plan = planner.plan(goal).await?;
        self.execute(plan, RunOptions::default()).await
    }

    /// Runs `plan`: tasks start as soon as their dependencies are done, results flow to the tasks that depend on them.
    pub async fn execute(&self, plan: Plan, opts: RunOptions) -> Result<ExecutionReport> {
        if self.workers.is_empty() {
            return Err(PlanError::Setup("add at least one worker".into()));
        }
        plan.validate(usize::MAX)?;
        for t in &plan.tasks {
            self.worker_for(t)
                .map_err(|e| PlanError::Setup(format!("task `{}`: {e}", t.id)))?;
        }
        let started = Instant::now();
        let goal = plan.goal.clone();
        let fit = plan.fit(&self.budget, self.max_parallel)?;
        let (mut pending, mut dropped): (Vec<Task>, Vec<String>) = (fit.plan.tasks, fit.dropped);
        let mut records: Vec<TaskRecord> = vec![];
        let mut results: BTreeMap<String, String> = BTreeMap::new();
        let mut tokens = 0u64;
        let mut replans = 0;
        let mut status = ExecutionStatus::Completed;
        let mut running = FuturesUnordered::new();
        let mut in_flight: BTreeSet<String> = BTreeSet::new();
        let mut failure: Option<(Task, String)> = None;

        loop {
            // stop starting work once a limit is passed or something failed
            let over = self.over_budget(tokens, started.elapsed());
            let cancelled = opts.control.is_cancelled();
            if failure.is_none() && over.is_none() && !cancelled {
                let ready: Vec<Task> = pending
                    .iter()
                    .filter(|t| {
                        !in_flight.contains(&t.id)
                            && t.depends_on.iter().all(|d| results.contains_key(d))
                    })
                    .cloned()
                    .collect();
                for task in ready {
                    if running.len() >= self.max_parallel {
                        break;
                    }
                    let (assignee, agent) = self.worker_for(&task).expect("checked before running");
                    let input = Self::task_input(&goal, &task, &results, self.context_chars);
                    let (opts, id) = (opts.clone(), task.id.clone());
                    in_flight.insert(id);
                    running.push(async move {
                        let t0 = Instant::now();
                        let outcome = match agent.run_with(input, opts).await {
                            Ok(r) if r.status == RunStatus::Completed => {
                                Ok((r.output.unwrap_or_default(), r.usage.total_tokens))
                            }
                            Ok(r) => Err((
                                format!("the worker did not finish ({:?})", r.status),
                                r.usage.total_tokens,
                            )),
                            Err(e) => Err((e.to_string(), 0)),
                        };
                        let (outcome, used) = match outcome {
                            Ok((text, used)) => (Ok(text), used),
                            Err((e, used)) => (Err(e), used),
                        };
                        Finished {
                            task,
                            assignee,
                            outcome,
                            tokens: used,
                            secs: t0.elapsed().as_secs_f64(),
                        }
                    });
                }
            }
            let Some(fin) = running.next().await else {
                // nothing is running and nothing could start
                if opts.control.is_cancelled() {
                    status = ExecutionStatus::Cancelled;
                    for t in &pending {
                        records.push(Self::skipped(t, "the run was cancelled".into()));
                    }
                    pending.clear();
                } else if let Some(reason) = over {
                    status = ExecutionStatus::BudgetExceeded { reason };
                }
                break;
            };
            in_flight.remove(&fin.task.id);
            tokens += fin.tokens;
            pending.retain(|t| t.id != fin.task.id);
            let (rec_status, result) = match &fin.outcome {
                Ok(text) => {
                    results.insert(fin.task.id.clone(), text.clone());
                    (TaskStatus::Done, Some(text.clone()))
                }
                Err(e) => {
                    // a task stopped by cancellation is not a failure to plan around
                    if !fin.task.optional && failure.is_none() && !opts.control.is_cancelled() {
                        failure = Some((fin.task.clone(), e.clone()));
                    }
                    (TaskStatus::Failed { error: e.clone() }, None)
                }
            };
            records.push(TaskRecord {
                id: fin.task.id.clone(),
                description: fin.task.description.clone(),
                assignee: fin.assignee,
                status: rec_status,
                result,
                tokens: fin.tokens,
                secs: fin.secs,
            });

            // a failed optional task takes its dependents with it, quietly
            if let Err(e) = &fin.outcome
                && fin.task.optional
            {
                let gone = Plan::new(&goal, pending.clone()).downstream_of(&fin.task.id);
                for t in pending.iter().filter(|t| gone.contains(&t.id)) {
                    records.push(Self::skipped(
                        t,
                        format!("optional task `{}` failed: {e}", fin.task.id),
                    ));
                }
                pending.retain(|t| !gone.contains(&t.id));
            }

            if running.is_empty()
                && let Some((failed, error)) = failure.take()
            {
                if replans >= self.max_replans || self.planner.is_none() {
                    status = ExecutionStatus::Failed {
                        reason: format!("task `{}` failed: {error}", failed.id),
                    };
                    for t in &pending {
                        records.push(Self::skipped(t, format!("task `{}` failed", failed.id)));
                    }
                    break;
                }
                replans += 1;
                let input = ReplanInput {
                    goal: goal.clone(),
                    completed: records
                        .iter()
                        .filter(|r| r.status == TaskStatus::Done)
                        .map(|r| {
                            (
                                r.id.clone(),
                                r.description.clone(),
                                r.result.clone().unwrap_or_default(),
                            )
                        })
                        .collect(),
                    failed: failed.clone(),
                    error: error.clone(),
                    remaining: pending.clone(),
                };
                match self
                    .planner
                    .as_ref()
                    .expect("checked above")
                    .replan(&input)
                    .await
                {
                    Ok(new_tasks) => {
                        for t in &pending {
                            records.push(Self::skipped(
                                t,
                                "replaced when the plan was revised".into(),
                            ));
                        }
                        let mut p = Plan::new(&goal, new_tasks);
                        if let Err(e) = self.check_new(&p, &results) {
                            status = ExecutionStatus::Failed {
                                reason: format!("the revised plan is not usable: {e}"),
                            };
                            break;
                        }
                        // the revision has to fit what is left of the budget too
                        p = match p.fit(
                            &self.budget_left(tokens, started.elapsed()),
                            self.max_parallel,
                        ) {
                            Ok(f) => {
                                dropped.extend(f.dropped);
                                f.plan
                            }
                            Err(e) => {
                                status = ExecutionStatus::BudgetExceeded {
                                    reason: e.to_string(),
                                };
                                break;
                            }
                        };
                        pending = p.tasks;
                    }
                    Err(e) => {
                        status = ExecutionStatus::Failed {
                            reason: format!(
                                "task `{}` failed ({error}) and the plan could not be revised: {e}",
                                failed.id
                            ),
                        };
                        for t in &pending {
                            records.push(Self::skipped(t, "the plan could not be revised".into()));
                        }
                        break;
                    }
                }
            }
        }

        if status == ExecutionStatus::Completed && !pending.is_empty() {
            for t in &pending {
                records.push(Self::skipped(t, "not run".into()));
            }
        }
        let answer = if status == ExecutionStatus::Completed {
            self.answer(&goal, &records, &mut tokens).await
        } else {
            None
        };
        Ok(ExecutionReport {
            goal,
            status,
            tasks: records,
            replans,
            answer,
            tokens,
            elapsed: started.elapsed(),
            dropped,
        })
    }

    fn skipped(t: &Task, reason: String) -> TaskRecord {
        TaskRecord {
            id: t.id.clone(),
            description: t.description.clone(),
            assignee: t.assignee.clone().unwrap_or_default(),
            status: TaskStatus::Skipped { reason },
            result: None,
            tokens: 0,
            secs: 0.0,
        }
    }

    fn over_budget(&self, tokens: u64, elapsed: Duration) -> Option<String> {
        if self.budget.max_tokens.is_some_and(|m| tokens >= m) {
            return Some(format!(
                "the token budget of {} is used up",
                self.budget.max_tokens.unwrap_or(0)
            ));
        }
        if self
            .budget
            .max_secs
            .is_some_and(|m| elapsed.as_secs_f64() >= m)
        {
            return Some(format!(
                "the time budget of {:.0} s is used up",
                self.budget.max_secs.unwrap_or(0.0)
            ));
        }
        None
    }

    fn budget_left(&self, tokens: u64, elapsed: Duration) -> Budget {
        Budget {
            max_tokens: self.budget.max_tokens.map(|m| m.saturating_sub(tokens)),
            max_cost: self
                .budget
                .max_cost
                .map(|m| (m - tokens as f64 / 1000.0 * self.budget.price_per_1k_tokens).max(0.0)),
            max_secs: self
                .budget
                .max_secs
                .map(|m| (m - elapsed.as_secs_f64()).max(0.0)),
            price_per_1k_tokens: self.budget.price_per_1k_tokens,
        }
    }

    fn check_new(&self, plan: &Plan, done: &BTreeMap<String, String>) -> Result<()> {
        let satisfied: BTreeSet<String> = done.keys().cloned().collect();
        // finished ids may be depended on but not reused
        let mut p = plan.clone();
        for t in &mut p.tasks {
            t.depends_on.retain(|d| !satisfied.contains(d));
        }
        plan.tasks
            .iter()
            .find(|t| satisfied.contains(&t.id))
            .map_or(Ok(()), |t| {
                Err(PlanError::Invalid(format!(
                    "task id `{}` repeats finished work",
                    t.id
                )))
            })?;
        p.validate(usize::MAX)?;
        for t in &p.tasks {
            self.worker_for(t)
                .map_err(|e| PlanError::Setup(format!("task `{}`: {e}", t.id)))?;
        }
        Ok(())
    }

    fn task_input(
        goal: &str,
        task: &Task,
        results: &BTreeMap<String, String>,
        limit: usize,
    ) -> String {
        let mut s = format!("Overall goal: {goal}\n\nYour task: {}", task.description);
        let deps: Vec<String> = task
            .depends_on
            .iter()
            .filter_map(|d| {
                results.get(d).map(|r| {
                    format!(
                        "[{d}] {}",
                        if r.chars().count() > limit {
                            format!("{}…", r.chars().take(limit).collect::<String>())
                        } else {
                            r.clone()
                        }
                    )
                })
            })
            .collect();
        if !deps.is_empty() {
            s.push_str(&format!(
                "\n\nResults of the tasks you build on:\n{}",
                deps.join("\n\n")
            ));
        }
        s
    }

    async fn answer(&self, goal: &str, records: &[TaskRecord], tokens: &mut u64) -> Option<String> {
        let done: Vec<&TaskRecord> = records
            .iter()
            .filter(|r| r.status == TaskStatus::Done)
            .collect();
        if done.is_empty() {
            return None;
        }
        if let Some(s) = &self.synthesizer {
            let body = done
                .iter()
                .map(|r| {
                    format!(
                        "[{}] {}\n{}",
                        r.id,
                        r.description,
                        r.result.as_deref().unwrap_or("")
                    )
                })
                .collect::<Vec<_>>()
                .join("\n\n");
            if let Ok(r) = s.run(format!("Goal: {goal}\n\nResults of the work done:\n{body}\n\nWrite the final answer to the goal from these results.")).await {
                *tokens += r.usage.total_tokens;
                if r.status == RunStatus::Completed {
                    return r.output;
                }
            }
        }
        // no synthesizer (or it failed): the last task to finish is the outcome
        done.last().and_then(|r| r.result.clone())
    }
}
