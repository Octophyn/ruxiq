use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::error::{PlanError, Result};

fn default_tokens() -> u64 {
    2000
}

fn default_secs() -> f64 {
    20.0
}

fn default_priority() -> u32 {
    5
}

/// One unit of work in a plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Task {
    /// Unique within the plan.
    pub id: String,
    /// What to do, as instructions for the worker.
    pub description: String,
    /// Tasks that must finish first; their results are given to this one.
    #[serde(default)]
    pub depends_on: Vec<String>,
    /// Which worker should do it (a name from the executor's workers); the default worker if empty.
    #[serde(default)]
    pub assignee: Option<String>,
    /// Estimated tokens the task will use.
    #[serde(default = "default_tokens")]
    pub est_tokens: u64,
    /// Estimated wall-clock seconds.
    #[serde(default = "default_secs")]
    pub est_secs: f64,
    /// May be dropped to fit a budget, and its failure does not fail the plan.
    #[serde(default)]
    pub optional: bool,
    /// Importance, 1 (least) to 10: low priority optional tasks are dropped first.
    #[serde(default = "default_priority")]
    pub priority: u32,
    /// Needs to be broken down further (hierarchical planning).
    #[serde(default)]
    pub complex: bool,
}

impl Task {
    /// A required task with default estimates.
    pub fn new(id: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            description: description.into(),
            depends_on: vec![],
            assignee: None,
            est_tokens: default_tokens(),
            est_secs: default_secs(),
            optional: false,
            priority: default_priority(),
            complex: false,
        }
    }

    /// Runs after these tasks and receives their results.
    pub fn after(mut self, deps: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.depends_on.extend(deps.into_iter().map(Into::into));
        self
    }

    /// Which worker should do it.
    pub fn assignee(mut self, a: impl Into<String>) -> Self {
        self.assignee = Some(a.into());
        self
    }

    /// Expected tokens and seconds.
    pub fn estimate(mut self, tokens: u64, secs: f64) -> Self {
        self.est_tokens = tokens;
        self.est_secs = secs;
        self
    }

    /// Makes the task optional, with `priority` 1 (dropped first) to 10.
    pub fn optional(mut self, priority: u32) -> Self {
        self.optional = true;
        self.priority = priority.clamp(1, 10);
        self
    }
}

/// What a plan is expected to cost.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize)]
pub struct Estimate {
    /// Tokens over all tasks.
    pub tokens: u64,
    /// Money, at the budget's price per 1000 tokens.
    pub cost: f64,
    /// Wall-clock time given the available parallelism.
    pub secs: f64,
}

/// Limits a plan must stay within. Unset limits are not enforced.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Budget {
    /// Most tokens.
    pub max_tokens: Option<u64>,
    /// Most money.
    pub max_cost: Option<f64>,
    /// Most wall-clock seconds.
    pub max_secs: Option<f64>,
    /// What 1000 tokens cost, for turning token estimates into money.
    pub price_per_1k_tokens: f64,
}

impl Budget {
    /// No limits.
    pub fn new() -> Self {
        Self::default()
    }

    /// At most `n` tokens.
    pub fn tokens(mut self, n: u64) -> Self {
        self.max_tokens = Some(n);
        self
    }

    /// At most `c` money, with tokens priced at `price_per_1k_tokens`.
    pub fn cost(mut self, c: f64, price_per_1k_tokens: f64) -> Self {
        self.max_cost = Some(c);
        self.price_per_1k_tokens = price_per_1k_tokens;
        self
    }

    /// At most `s` seconds.
    pub fn secs(mut self, s: f64) -> Self {
        self.max_secs = Some(s);
        self
    }

    /// Whether the estimate stays within every set limit.
    pub fn allows(&self, e: &Estimate) -> bool {
        self.max_tokens.is_none_or(|m| e.tokens <= m)
            && self.max_cost.is_none_or(|m| e.cost <= m + 1e-12)
            && self.max_secs.is_none_or(|m| e.secs <= m)
    }
}

/// A plan with some tasks dropped to fit a budget.
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    /// The plan that fits.
    pub plan: Plan,
    /// Ids of the optional tasks dropped.
    pub dropped: Vec<String>,
    /// The estimate of what is left.
    pub estimate: Estimate,
}

/// A goal broken into tasks with dependencies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// What the plan is for.
    pub goal: String,
    /// Its tasks.
    pub tasks: Vec<Task>,
}

impl Plan {
    /// A plan for `goal` made of `tasks`.
    pub fn new(goal: impl Into<String>, tasks: Vec<Task>) -> Self {
        Self {
            goal: goal.into(),
            tasks,
        }
    }

    /// The task `id`.
    pub fn task(&self, id: &str) -> Option<&Task> {
        self.tasks.iter().find(|t| t.id == id)
    }

    /// Checks the plan is sound: ids unique, dependencies exist, no cycles, not too large.
    /// `satisfied` are ids that are already done and may be depended on (used when replanning).
    pub fn validate_with(&self, max_tasks: usize, satisfied: &BTreeSet<String>) -> Result<()> {
        let bad = |m: String| Err(PlanError::Invalid(m));
        if self.tasks.is_empty() {
            return bad("the plan has no tasks".into());
        }
        if self.tasks.len() > max_tasks {
            return bad(format!(
                "the plan has {} tasks; the limit is {max_tasks}",
                self.tasks.len()
            ));
        }
        let mut ids = BTreeSet::new();
        for t in &self.tasks {
            if t.id.trim().is_empty() || !ids.insert(t.id.as_str()) {
                return bad(format!("task id `{}` is empty or used twice", t.id));
            }
            if t.description.trim().is_empty() {
                return bad(format!("task `{}` has no description", t.id));
            }
            if satisfied.contains(&t.id) {
                return bad(format!(
                    "task id `{}` is already used by finished work",
                    t.id
                ));
            }
        }
        for t in &self.tasks {
            for d in &t.depends_on {
                if d == &t.id {
                    return bad(format!("task `{}` depends on itself", t.id));
                }
                if !ids.contains(d.as_str()) && !satisfied.contains(d) {
                    return bad(format!("task `{}` depends on unknown task `{d}`", t.id));
                }
            }
        }
        // Kahn's algorithm over the tasks of this plan (dependencies already satisfied do not count)
        let mut indeg: HashMap<&str, usize> = self
            .tasks
            .iter()
            .map(|t| {
                (
                    t.id.as_str(),
                    t.depends_on
                        .iter()
                        .filter(|d| ids.contains(d.as_str()))
                        .count(),
                )
            })
            .collect();
        let mut queue: Vec<&str> = indeg
            .iter()
            .filter(|(_, d)| **d == 0)
            .map(|(k, _)| *k)
            .collect();
        let mut seen = 0;
        while let Some(id) = queue.pop() {
            seen += 1;
            for t in self
                .tasks
                .iter()
                .filter(|t| t.depends_on.iter().any(|d| d == id))
            {
                let e = indeg.get_mut(t.id.as_str()).expect("indexed");
                *e -= 1;
                if *e == 0 {
                    queue.push(t.id.as_str());
                }
            }
        }
        if seen != self.tasks.len() {
            let mut stuck: Vec<_> = indeg
                .into_iter()
                .filter(|(_, d)| *d > 0)
                .map(|(k, _)| k)
                .collect();
            stuck.sort();
            return bad(format!(
                "the plan has a dependency cycle involving {}",
                stuck.join(", ")
            ));
        }
        Ok(())
    }

    /// Checks the plan is sound and has at most `max_tasks` tasks.
    pub fn validate(&self, max_tasks: usize) -> Result<()> {
        self.validate_with(max_tasks, &BTreeSet::new())
    }

    /// Task ids so that every task comes after its dependencies (plan order otherwise).
    pub fn order(&self) -> Vec<String> {
        let mut done: BTreeSet<&str> = BTreeSet::new();
        let mut out = vec![];
        while out.len() < self.tasks.len() {
            let before = out.len();
            for t in &self.tasks {
                if !done.contains(t.id.as_str())
                    && t.depends_on
                        .iter()
                        .all(|d| done.contains(d.as_str()) || self.task(d).is_none())
                {
                    done.insert(&t.id);
                    out.push(t.id.clone());
                }
            }
            if out.len() == before {
                break; // a cycle: validate() reports it
            }
        }
        out
    }

    /// Groups of tasks that can run at the same time: level 0 has no dependencies, level 1 depends only on level 0, and so on.
    pub fn levels(&self) -> Vec<Vec<String>> {
        let mut depth: BTreeMap<&str, usize> = BTreeMap::new();
        for id in self.order() {
            let t = self.task(&id).expect("ordered ids exist");
            let d = t
                .depends_on
                .iter()
                .filter_map(|d| depth.get(d.as_str()))
                .max()
                .map_or(0, |m| m + 1);
            depth.insert(t.id.as_str(), d);
        }
        let mut levels: Vec<Vec<String>> = vec![];
        for t in &self.tasks {
            if let Some(&d) = depth.get(t.id.as_str()) {
                if levels.len() <= d {
                    levels.resize(d + 1, vec![]);
                }
                levels[d].push(t.id.clone());
            }
        }
        levels
    }

    /// The longest chain of dependent tasks by estimated time: the plan cannot finish faster than this.
    pub fn critical_path(&self) -> (Vec<String>, f64) {
        let mut best: BTreeMap<String, (f64, Option<String>)> = BTreeMap::new();
        for id in self.order() {
            let t = self.task(&id).expect("ordered ids exist");
            let prev = t
                .depends_on
                .iter()
                .filter_map(|d| best.get(d).map(|(s, _)| (*s, d.clone())))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            best.insert(
                id,
                (
                    prev.as_ref().map_or(0.0, |p| p.0) + t.est_secs,
                    prev.map(|p| p.1),
                ),
            );
        }
        let Some((end, (total, _))) = best
            .iter()
            .max_by(|a, b| a.1.0.total_cmp(&b.1.0))
            .map(|(k, v)| (k.clone(), v.clone()))
        else {
            return (vec![], 0.0);
        };
        let mut path = vec![end.clone()];
        let mut cur = end;
        while let Some((_, Some(p))) = best.get(&cur) {
            path.push(p.clone());
            cur = p.clone();
        }
        path.reverse();
        (path, total)
    }

    /// Tokens, cost and time if run with at most `parallel` tasks at once (time is simulated, not just summed).
    pub fn estimate(&self, parallel: usize, price_per_1k_tokens: f64) -> Estimate {
        let tokens: u64 = self.tasks.iter().map(|t| t.est_tokens).sum();
        let parallel = parallel.max(1);
        let mut finish: BTreeMap<String, f64> = BTreeMap::new();
        let mut lanes = vec![0.0f64; parallel];
        for id in self.order() {
            let t = self.task(&id).expect("ordered ids exist");
            let ready = t
                .depends_on
                .iter()
                .filter_map(|d| finish.get(d))
                .fold(0.0f64, |a, b| a.max(*b));
            let lane = lanes
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let end = ready.max(lanes[lane]) + t.est_secs;
            lanes[lane] = end;
            finish.insert(id, end);
        }
        Estimate {
            tokens,
            cost: tokens as f64 / 1000.0 * price_per_1k_tokens,
            secs: finish.values().fold(0.0f64, |a, b| a.max(*b)),
        }
    }

    /// Drops optional tasks, least important first, until the plan fits `budget`. Only tasks nothing else
    /// depends on are dropped (so an optional task goes after the optional tasks built on it), which means a
    /// required task always keeps what it needs. Once the plan fits, dropped tasks that would fit again (a
    /// cheap one dropped before an expensive one that had to go anyway) are put back, most important first.
    /// Fails if the required work alone is over budget.
    pub fn fit(&self, budget: &Budget, parallel: usize) -> Result<Fit> {
        let mut plan = self.clone();
        let mut dropped: Vec<String> = vec![];
        loop {
            let est = plan.estimate(parallel, budget.price_per_1k_tokens);
            if budget.allows(&est) {
                // put back what fits after all, in reverse drop order: the most important first, and a task
                // before anything built on it
                let mut kept: BTreeSet<String> = plan.tasks.iter().map(|t| t.id.clone()).collect();
                let mut estimate = est;
                for id in dropped.clone().into_iter().rev() {
                    let Some(task) = self.task(&id) else { continue };
                    if !task.depends_on.iter().all(|d| kept.contains(d)) {
                        continue;
                    }
                    kept.insert(id.clone());
                    let trial = Plan::new(
                        self.goal.clone(),
                        self.tasks
                            .iter()
                            .filter(|t| kept.contains(&t.id))
                            .cloned()
                            .collect(),
                    );
                    let e = trial.estimate(parallel, budget.price_per_1k_tokens);
                    if budget.allows(&e) {
                        plan = trial;
                        estimate = e;
                        dropped.retain(|d| *d != id);
                    } else {
                        kept.remove(&id);
                    }
                }
                return Ok(Fit {
                    plan,
                    dropped,
                    estimate,
                });
            }
            // candidates: optional tasks nothing else depends on (so dropping one never strands another task),
            // least important first, and among equals the most expensive
            let depended_on: BTreeSet<&str> = plan
                .tasks
                .iter()
                .flat_map(|t| t.depends_on.iter().map(String::as_str))
                .collect();
            let victim = plan
                .tasks
                .iter()
                .filter(|t| t.optional && !depended_on.contains(t.id.as_str()))
                .min_by(|a, b| {
                    a.priority
                        .cmp(&b.priority)
                        .then(b.est_tokens.cmp(&a.est_tokens))
                })
                .map(|t| t.id.clone());
            let Some(victim) = victim else {
                return Err(PlanError::OverBudget(format!(
                    "the required work alone is estimated at {} tokens, {:.0} s, cost {:.4}",
                    est.tokens, est.secs, est.cost
                )));
            };
            plan.tasks.retain(|t| t.id != victim);
            dropped.push(victim);
        }
    }

    /// A task and everything that depends on it, directly or not.
    pub fn downstream_of(&self, id: &str) -> BTreeSet<String> {
        let mut out = BTreeSet::from([id.to_string()]);
        loop {
            let n = out.len();
            for t in &self.tasks {
                if t.depends_on.iter().any(|d| out.contains(d)) {
                    out.insert(t.id.clone());
                }
            }
            if out.len() == n {
                return out;
            }
        }
    }
}
