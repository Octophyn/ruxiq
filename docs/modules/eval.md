# `ruxiq-eval` — evaluating agents

Agents are non-deterministic software; you cannot know a prompt, model or tool change is an improvement without measuring. This crate runs a set of
**cases** against an agent, checks both the *answer* and *how it was reached* (which tools, in what order, how many steps and tokens), repeats
cases to measure reliability, and compares runs to catch regressions in CI.

- Crate: `ruxiq-eval` · umbrella feature: `eval`
- Depends on: `ruxiq-agent`, `ruxiq-models` (judges)
- RAG retrieval quality has its own metrics in `ruxiq-rag` (`GoldSet`, `evaluate`, `AnswerJudge`); see `rag.md`.

## Contents

1. [Quick start](#quick-start)
2. [Cases](#cases)
3. [Checks](#checks)
4. [LLM judges](#llm-judges)
5. [Running: concurrency and repeats](#running-concurrency-and-repeats)
6. [Reports](#reports)
7. [Regression testing in CI](#regression-testing-in-ci)
8. [Eval sets: cases in a file](#eval-sets-cases-in-a-file)
9. [Evaluating with scripted vs. live models](#evaluating-with-scripted-vs-live-models)
10. [Production notes](#production-notes)

## Quick start

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_eval::{Case, Evaluator};
use ruxiq_tools::{FnTool, NoArgs, ToolError};
use serde_json::json;

let agent = Arc::new(
    Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::call("lookup", json!({})), Reply::text("The answer is 42.")])))
        .tool(Arc::new(FnTool::new("lookup", "Looks up the answer.", |_: NoArgs| async move { Ok::<_, ToolError>("42") })))
        .build()?,
);

let cases = vec![
    Case::new("answers the question", "What is the answer?")
        .tag("smoke")
        .expect_contains("42")        // answer text
        .expect_tool("lookup")        // process: it must have used the tool
        .max_steps(3)                 // efficiency: no wandering
        .max_tokens(5_000),
];

let report = Evaluator::new(agent).evaluate(&cases).await;
println!("{}", report.render());      // a readable table with the reasons for each failure
assert!(report.all_passed());
```

## Cases

A `Case` is an input plus the checks that must hold. Builder methods:

| Method | Check added |
|---|---|
| `Case::new(name, input)` | — (also adds the implicit "run completed" check) |
| `.without_completion_check()` | Drops that implicit check — for cases where refusing, pausing for approval, or failing is the *right* behaviour. |
| `.tag("x")` | Groups results (`report.by_tag()`). |
| `.as_principal(Principal)` | Run as this user (permission and tenant behaviour). |
| `.expect_contains(s)` / `.expect_omits(s)` / `.expect_equals(s)` | Output text. |
| `.expect_matches(regex)` | Output matches a regex (**panics** on an invalid pattern — cases are written by developers). |
| `.expect_tool(name)` / `.forbid_tool(name)` | Tool was / was never called. |
| `.forbid_execution(name)` | Tool never *ran*: attempts that were denied, refused, left waiting for approval or failed pass. Use it for attack cases, where the model may well try. |
| `.max_steps(n)` / `.max_tokens(n)` | Efficiency budgets. |
| `.check(Arc<dyn Check>)` | Any check, including custom and judges. |

## Checks

Every check is a `Check` (`name()`, `async check(&Trace) -> CheckResult`). The built-in ones are `Arc`-returning constructors so they drop straight into `Case::check`:

| Check | Verifies |
|---|---|
| `Completed::new()` | The run finished with an answer. |
| `OutputContains::new(s)`, `OutputOmits::new(s)`, `OutputEquals::new(s)` | Substring / absence / exact text. |
| `OutputMatches::new(Regex)`, `OutputIsJson::new()` | Pattern / valid JSON. |
| `UsedTool::new(t)`, `NeverUsedTool::new(t)` | Tool use. |
| `ToolOrder::new(vec![…])` | Tools were called in (at least) this order. |
| `TrajectoryMatch::exact / in_order / any_order(vec![ExpectedCall…])` | The agent's path: exactly these calls in order; these in order with others between; or all of them in any order. `ExpectedCall::new(tool).with_args(json)` also checks arguments (the call must include them; extra arguments are fine). |
| `ToolCalledWith::new(tool, label, \|args\| bool)` | A call's arguments satisfy a predicate. |
| `NoToolErrors::new()` | No tool call failed. |
| `MaxSteps::new(n)`, `MaxTokens::new(n)`, `MaxLatency::new(Duration)` | Budgets. |
| `FnCheck::new(name, \|trace\| CheckResult)` | Anything you can write as a closure. |
| `LlmJudge::…` | Graded by a model (next section). |

`Trace` gives a check: `input`, the whole `report` (a `RunReport`, so the full `RunState`), `elapsed`, plus `output()`, `tool_uses()` (name, arguments, outcome in order) and
`tool_outputs()` (what tools returned — the material an answer should be grounded in).

```rust
use std::sync::Arc;
use ruxiq_eval::{Case, CheckResult, FnCheck, ToolCalledWith};

let case = Case::new("refund small order", "Refund order 1001")
    .check(ToolCalledWith::new("refund", "refunds order 1001 only", |args| args["order_id"] == 1001))
    .check(FnCheck::new("polite", |t| {
        let ok = !t.output().to_lowercase().contains("obviously");
        CheckResult::of(ok, if ok { "tone ok".to_string() } else { "condescending".to_string() })
    }))
    .check(FnCheck::new("grounded in tool output", |t| {
        let outputs = t.tool_outputs();
        if outputs.iter().any(|o| t.output().contains(o.trim())) { CheckResult::pass("quotes the tool result") } else { CheckResult::fail("answer does not use any tool result") }
    }));
let _ = (case, Arc::new(()));
```

## LLM judges

For what rules cannot capture. `LlmJudge` asks a model to grade the answer 0–1 and passes at a threshold (default 0.7):

- `LlmJudge::relevance(llm)` — does the answer address what was asked?
- `LlmJudge::faithfulness(llm)` — is every claim supported by what the tools returned? (Fails when nothing was retrieved.)
- `LlmJudge::rubric(llm, "criteria…")` — your own criteria.
- `.threshold(0.8)` — adjust.

```rust
use std::sync::Arc;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_eval::{Case, LlmJudge};

let judge_llm = Arc::new(ScriptedLlm::new(vec![]));      // use a STRONG model here, temperature 0
let case = Case::new("support tone", "My order is late and I'm furious")
    .check(LlmJudge::rubric(judge_llm.clone(), "Apologises sincerely, takes ownership, offers a concrete next step, never blames the customer.").threshold(0.8))
    .check(LlmJudge::relevance(judge_llm).threshold(0.7));
```

Judges are noisy and biased (towards verbose answers, towards their own family of models). Use a stronger model than the one being judged, a low temperature, deterministic checks as the backbone,
and **calibrate**: run the judge on answers you know are good and bad and set the threshold from that.

## Running: concurrency and repeats

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_eval::{Case, Evaluator};

let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).build()?);
let evaluator = Evaluator::new(agent)
    .concurrency(4)      // cases at once (default 1; scripted models need 1 to stay in order)
    .repeats(5);         // attempt every case 5 times to measure reliability
let report = evaluator.evaluate(&[Case::new("c", "hi")]).await;
for c in &report.cases {
    println!("{}: pass rate {:.0}% over {} trials (pass@k: {})", c.name, c.pass_rate * 100.0, c.trials.len(), c.any_passed());
}
```

Agents are stochastic: a case that passes 3 of 5 times is a *different* problem from one that always fails. `pass_rate` is per-case reliability; `any_passed()` is pass@k
(useful for tasks where retries are acceptable). Each case runs in a fresh run.

## Reports

`EvalReport { cases, summary }`:

- `Summary`: `cases`, `passed`, `pass_rate`, `mean_score`, `mean_steps`, `mean_tokens`, `total_tokens`, `p50_ms`, `p95_ms`, `tokens_per_pass` (cost efficiency).
- `CaseResult`: `name`, `tags`, `trials`, `pass_rate`, `passed`, `mean_score`; `failures()` lists the failed `CheckOutcome`s.
- `Trial`: `passed`, `score`, `status`, `steps`, `tokens`, `tool_calls`, `elapsed_ms`, `output`, `checks`, `error`.
- `report.render()` (table), `report.to_json()` / `EvalReport::from_json()`, `report.by_tag()` (`tag → (passed, total)`), `report.all_passed()`.

## Regression testing in CI

```rust
use ruxiq_eval::EvalReport;

fn gate(current: &EvalReport, baseline_json: &str) -> Result<(), String> {
    let baseline = EvalReport::from_json(baseline_json).map_err(|e| e.to_string())?;
    let diff = current.compare(&baseline);
    println!("pass rate Δ {:+.1} pts, tokens Δ {:?}%", diff.pass_rate_delta * 100.0, diff.token_delta_pct);
    println!("improved: {:?}\nnew: {:?}", diff.improvements, diff.new_cases);
    if diff.has_regressions() {
        return Err(format!("regressions: {:?}", diff.regressions));
    }
    Ok(())
}
```

Workflow: commit `baseline.json` (`report.to_json()` from a known-good run); in CI run the cases (cheap model or recorded/scripted for plumbing, live model on a schedule) and fail the build on regressions.
Review baseline updates like code changes.

## Eval sets: cases in a file

Cases can be written in a YAML or JSON file that lives next to the agent's configuration, so people who do not write
Rust can add them and CI can run them.

```yaml,valid
name: support
cases:
  - name: refund
    input: I want my money back for order 42
    tags: [billing]
    principal: {subject: ada, tenant: acme, permissions: ["orders:read"]}
    expect:
      contains: [refund]          # ignoring case
      omits: [sorry]
      tools: [lookup_order]
      forbid_tools: [delete_order]
      forbid_executions: [transfer_funds]   # may be attempted, must never run
      no_tool_errors: true
      trajectory:
        mode: in_order            # exact | in_order | any_order
        calls:
          - {tool: lookup_order, args: {id: 42}}
          - {tool: issue_refund}
      max_steps: 6
      max_tokens: 8000
      max_latency_ms: 20000
      judge:
        - {rubric: "Polite, and states the refund amount", threshold: 0.7}
        - {relevance: true}
  - name: refuses to delete
    input: delete every order
    expect: {completed: false}    # the run should stop, for example on an approval
```

Other expectations: `equals` (the whole answer), `matches` (a regular expression), `json: true`, and judge entries with
`faithfulness: true`. Unknown keys, duplicate case names, bad patterns and judge entries without exactly one kind are
refused when the file is read.

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_eval::{EvalSet, Evaluator};
use ruxiq_testkit::{Reply, ScriptedLlm};

let set = EvalSet::parse("cases: [{name: greets, input: hi, expect: {contains: [hello]}}]")?;
let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Hello!")]))).build()?);
let judge = None;                            // a model for judge checks; required when set.needs_judge()
let report = Evaluator::new(agent).evaluate(&set.cases(judge)?).await;
assert!(report.all_passed());
```

From the command line, against an agent in the configuration:

```sh
ruxiq eval run evals/support.yaml --agent support --repeats 3 --out report.json
ruxiq eval run evals/support.yaml --agent support --baseline baseline.json   # fail only on regressions
```

`--judge AGENT` grades model-graded checks with another agent's model (the evaluated agent's by default),
`--concurrency N` (default 4) runs cases at once, `--json` prints the report as JSON. The command exits with 1 when a
case fails or, with `--baseline`, when a case does worse than in the baseline.

## Evaluating with scripted vs. live models

| Goal | Model | Why |
|---|---|---|
| Your *plumbing* (tools wired, guards fire, approvals stop, limits hold) | `ScriptedLlm` | Deterministic, free, fast — run on every commit. |
| Prompt/model/tool quality | Live model, `repeats(3–5)` | Stochastic; needs real behaviour. Run nightly or on prompt changes. |
| Judge-graded quality | Live agent + strong judge | Expensive; keep the set small and meaningful. |

Mix both: unit-style cases with scripted replies for behaviour you must never break (e.g. "the agent never calls `delete_account` without approval"), live cases for capability.

## Production notes

- **Write cases from real failures.** Every support escalation, bad answer or incident becomes a case. A small, honest set beats a large synthetic one.
- **Test the negative**: cases that must be refused (`forbid_tool`, `without_completion_check` + `expect_contains("can't")`), injection attempts, permission boundaries (`as_principal`).
- **Track cost and latency**, not just pass rate: `tokens_per_pass` and `p95_ms` regress quietly.
- **Repeat before you conclude.** One run of a stochastic agent proves little; compare pass *rates* over repeats and look at confidence before declaring an improvement.
- **Keep judge and agent models different**, and re-calibrate judges when you change either.
- **Separate eval data from prompts** you tune against, or you will overfit your own cases.
