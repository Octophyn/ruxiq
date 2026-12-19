# `ruxiq-plan` — planning, budgeting and plan execution

For goals too big for one agent loop: break the goal into **tasks with dependencies**, estimate and budget the work, execute independent
tasks in parallel with a team of worker agents, and **revise the plan** when a task fails.

- Crate: `ruxiq-plan` · umbrella feature: `plan`
- Depends on: `ruxiq-agent`, `ruxiq-models`
- Related: `Agent::plan` / `run_plan` (a lightweight, sequential, single-agent version), `ruxiq-workflow` (you author the graph, no model planning), `ruxiq-multi` (`Mode::Plan` routes)

## Contents

1. [Concepts](#concepts)
2. [Building plans by hand](#building-plans-by-hand)
3. [Analysing a plan](#analysing-a-plan)
4. [Budgets and fitting](#budgets-and-fitting)
5. [Planners](#planners)
6. [Executing](#executing)
7. [Reports](#reports)
8. [Errors](#errors)
9. [Production notes](#production-notes)

## Concepts

| Type | Meaning |
|---|---|
| `Task` | `id`, `description`, `depends_on`, optional `assignee` (a worker name), `est_tokens` / `est_secs`, and whether it is `optional` (with a priority). |
| `Plan` | A `goal` and its `tasks`. Validated: unique ids, known dependencies, no cycles, bounded size. |
| `Budget` | Limits on tokens, cost and wall-clock seconds. Unset limits are not enforced. |
| `Estimate` | Expected `tokens`, `cost`, `secs` (given the parallelism). |
| `Planner` | Makes plans (`plan(goal)`) and revises them (`replan(input)`). `LlmPlanner`, `StaticPlanner`. |
| `Executor` | Runs a plan with worker agents. |

## Building plans by hand

```rust
use ruxiq_plan::{Plan, Task};

let plan = Plan::new(
    "Publish the quarterly report",
    vec![
        Task::new("data", "Pull the quarter's numbers").estimate(4_000, 20.0).assignee("analyst"),
        Task::new("chart", "Make the charts").after(["data"]).estimate(3_000, 15.0).assignee("analyst"),
        Task::new("draft", "Write the narrative").after(["data"]).estimate(6_000, 40.0).assignee("writer"),
        Task::new("review", "Proofread").after(["chart", "draft"]).estimate(2_000, 10.0).assignee("writer"),
        Task::new("slides", "Make a slide deck").after(["draft"]).estimate(5_000, 30.0).optional(1),   // droppable, low priority
    ],
);
plan.validate(20)?;     // at most 20 tasks; PlanError::Invalid for duplicate ids, unknown dependencies, cycles
```

`optional(priority)` marks a task that may be dropped to meet a budget; `priority` is 1 (least important) to 10 — **low numbers are dropped first**. Only optional tasks that nothing else depends on are candidates, so dropping never strands another task; once the plan fits, anything dropped that would fit again is put back, most important first. Tasks with no assignee go to the executor's default worker.

## Analysing a plan

```rust
use ruxiq_plan::{Plan, Task};

let plan = Plan::new("g", vec![
    Task::new("a", "A").estimate(1000, 10.0),
    Task::new("b", "B").after(["a"]).estimate(1000, 30.0),
    Task::new("c", "C").after(["a"]).estimate(1000, 5.0),
    Task::new("d", "D").after(["b", "c"]).estimate(1000, 10.0),
]);

println!("{:?}", plan.order());            // a topological order
println!("{:?}", plan.levels());           // [[a], [b, c], [d]] — what can run at the same time
let (path, secs) = plan.critical_path();   // [a, b, d], 50.0 — the plan can't finish faster than this
println!("{path:?} {secs}");
let est = plan.estimate(2, 0.002);         // at most 2 at once, price $0.002 per 1k tokens
println!("{} tokens, ${:.4}, {:.0}s", est.tokens, est.cost, est.secs);
println!("{:?}", plan.downstream_of("b")); // {b, d} — what a change to b would affect
```

## Budgets and fitting

```rust
use ruxiq_plan::{Budget, Plan, Task};

let plan = Plan::new("g", vec![
    Task::new("core", "Essential work").estimate(5_000, 30.0),
    Task::new("extra1", "Nice to have").after(["core"]).estimate(8_000, 40.0).optional(1),
    Task::new("extra2", "Nicer to have").after(["core"]).estimate(8_000, 40.0).optional(5),
]);

let budget = Budget::new().tokens(15_000).secs(120.0).cost(0.05, 0.002);   // cost(max, price per 1k tokens)
if !budget.allows(&plan.estimate(2, 0.002)) {
    let fit = plan.fit(&budget, 2)?;     // drops optional leaf tasks, least important first, until it fits
    println!("dropped {:?}; now {:?}", fit.dropped, fit.estimate);
    let _smaller = fit.plan;
}
```

`fit` returns `PlanError::OverBudget` when the mandatory tasks alone exceed the budget — better to know before spending anything. The executor does
this automatically when you give it a `budget`.

## Planners

```rust
use std::sync::Arc;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_plan::{LlmPlanner, Planner};

let llm = Arc::new(ScriptedLlm::new(vec![Reply::text(
    r#"{"tasks":[{"id":"t1","description":"Research","depends_on":[]},{"id":"t2","description":"Write","depends_on":["t1"],"assignee":"writer"}]}"#,
)]));

let planner = LlmPlanner::new(llm)
    .assignee("researcher", "Finds facts using the web")       // workers the model may assign tasks to
    .assignee("writer", "Writes polished prose")
    .max_tasks(12)
    .hierarchical(1)        // tasks the model marks `complex` are broken down again, up to this many levels
    .repairs(2);            // if the plan is invalid (cycle, unknown dependency), tell the model and retry
let plan = planner.plan("Write a briefing on solid-state batteries").await?;
println!("{} tasks", plan.tasks.len());
```

`LlmPlanner` validates what the model returns (JSON schema, then `Plan::validate`) and feeds problems back for repair, so a sloppy model costs a retry rather than a crash.
`StaticPlanner(plan)` always returns your plan (fixed procedures, tests) and cannot replan.

Custom planner: implement `Planner` — `plan(&self, goal) -> Result<Plan>` and `replan(&self, &ReplanInput) -> Result<Vec<Task>>`. `ReplanInput` has the `goal`, the `completed` tasks
`(id, description, result)` whose work stands, the `failed` task with its `error`, and the `remaining` tasks. Replacement tasks may depend on completed ones; their ids must be new.

## Executing

`Executor` runs a plan with named workers (ordinary `Agent`s). Independent tasks run in parallel; each task's prompt contains its description and the **results of its dependencies**.

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, RunOptions};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_plan::{Budget, Executor, Plan, StaticPlanner, Task};

let worker = |text: &str| Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text(text.to_string()); 4]))).build().unwrap());

let plan = Plan::new("Brief on batteries", vec![
    Task::new("facts", "Collect the key facts").assignee("researcher"),
    Task::new("draft", "Write the brief").after(["facts"]).assignee("writer"),
]);

let executor = Executor::new()
    .worker("researcher", worker("Solid-state cells use a solid electrolyte."))   // the first worker added is the default
    .worker("writer", worker("Batteries brief: …"))
    .synthesizer(worker("Final brief: …"))        // writes the final answer from all results (optional)
    .max_parallel(4)
    .max_replans(2)                                // how many times a failure may trigger replanning
    .budget(Budget::new().tokens(200_000).secs(600.0));

// Either execute a plan you have…
let report = executor.execute(plan.clone(), RunOptions::new()).await?;
// …or plan and execute in one go (with a planner, which is also used for replanning when set via `.planner(..)`):
let report2 = executor.run_goal("Brief on batteries", &StaticPlanner(plan)).await?;
println!("{:?}: {}", report.status, report.answer.as_deref().unwrap_or("(no answer)"));
let _ = report2;
```

Execution semantics:

- **Ordering**: a task starts when its dependencies are `Done`; up to `max_parallel` run at once.
- **Context passing**: each task's prompt includes the dependency results, truncated to a sensible size.
- **Failure**: a failed task marks its downstream tasks `Skipped`. If a planner is set (`.planner(p)`) and `max_replans` allows, the planner is asked for replacement tasks for the work still to do; finished work is not redone.
- **Budget**: before running, optional tasks are dropped to fit the estimate, and a revised plan is fitted to what is left (both listed in `ExecutionReport::dropped`); while running, exhausting the token or time budget stops the run with `ExecutionStatus::BudgetExceeded`.
- **Cancellation**: cancelling `RunOptions::control` stops the plan — nothing new starts, running tasks stop, nothing is replanned, the rest are skipped — and the run ends `ExecutionStatus::Cancelled`.
- **Options**: `RunOptions` (principal, cancellation, metadata, trace) pass to every worker run.

## Reports

`ExecutionReport { goal, status, tasks, replans, answer, tokens, elapsed, dropped }`, with `is_completed()` and `task(id)`.

`ExecutionStatus`: `Completed`, `Failed { reason }`, `BudgetExceeded { reason }`, `Cancelled`.
`TaskRecord { id, description, assignee, status, result, tokens, secs }` with `TaskStatus`: `Done`, `Failed { error }`, `Skipped { reason }` (`#[non_exhaustive]`: match with a `_` arm).

```rust
use ruxiq_plan::{ExecutionReport, TaskStatus};

fn print(report: &ExecutionReport) {
    for t in &report.tasks {
        let mark = match &t.status { TaskStatus::Done => "✔", TaskStatus::Failed { .. } => "✘", TaskStatus::Skipped { .. } => "·", _ => "?" };
        println!("{mark} {:<10} {:<12} {:>6} tok {:>5.1}s", t.id, t.assignee, t.tokens, t.secs);
    }
    println!("{} replans, {} tokens in {:?}", report.replans, report.tokens, report.elapsed);
}
```

## Errors

`PlanError`: `Invalid(msg)` (bad plan), `OverBudget(msg)` (mandatory work exceeds the budget), `Planner(msg)` (the planner could not produce a valid plan or replan),
`Setup(msg)` (no workers, assignee that does not exist).

## Production notes

- **Plans are untrusted output.** `LlmPlanner` validates structure, not intent. Workers still run with their own tools, permissions and approvals — never give planners the power to widen those.
- **Estimates are guesses.** Calibrate `est_tokens`/`est_secs` from `ExecutionReport` history; use budgets as guard rails, not forecasts.
- **Prefer a static plan when the procedure is known.** Planning costs a model call and adds variance; use `StaticPlanner` or `ruxiq-workflow` for fixed processes.
- **Persist what matters.** The executor's report is the record; for durable, resumable multi-step processes (surviving restarts, approvals), use `ruxiq-workflow`.
- **Limit width and depth**: `max_tasks`, `hierarchical(depth)`, `max_parallel` and `max_replans` bound cost and rate-limit pressure.
