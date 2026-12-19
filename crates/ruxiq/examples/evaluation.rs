//! Evaluating an agent: cases in code and in a YAML eval set, checking the answer, the tools it used and its cost.
//!
//! ```text
//! cargo run -p ruxiq --example evaluation --features eval
//! ```
//!
//! In CI, run the same set with `ruxiq eval run evals/support.yaml --agent support --baseline baseline.json` to fail
//! only on regressions.

use ruxiq::eval::{Case, EvalSet, Evaluator};
use ruxiq::prelude::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use serde_json::json;

/// Looks up an order.
///
/// # Arguments
/// * `id` - The order number.
#[tool(read_only)]
async fn lookup_order(id: u64) -> String {
    format!("order {id}: shipped yesterday")
}

fn agent(replies: Vec<Reply>) -> Result<Arc<Agent>, AgentError> {
    Ok(Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(replies)))
            .tool(Arc::new(lookup_order_tool()))
            .build()?,
    ))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let replies = || {
        vec![
            Reply::call("lookup_order", json!({"id": 42})),
            Reply::text("Order 42 shipped yesterday."),
        ]
    };

    // cases in code
    let cases = vec![
        Case::new("tracks an order", "Where is order 42?")
            .expect_contains("shipped") // the answer
            .expect_tool("lookup_order") // the process
            .max_steps(3) // efficiency
            .max_tokens(5_000),
    ];
    let report = Evaluator::new(agent(replies())?).evaluate(&cases).await;
    println!("{}", report.render());

    // or cases in a file that people who do not write Rust can extend
    let set = EvalSet::parse(
        r#"
name: support
cases:
  - name: tracks an order
    input: Where is order 42?
    expect:
      contains: [shipped]
      tools: [lookup_order]
      forbid_tools: [refund]
      trajectory: { mode: in_order, calls: [{ tool: lookup_order, args: { id: 42 } }] }
      max_steps: 3
"#,
    )?;
    let judge = None; // a model for rubric checks; required when set.needs_judge()
    let report = Evaluator::new(agent(replies())?)
        .evaluate(&set.cases(judge)?)
        .await;
    println!("{}", report.render());
    assert!(report.all_passed());
    Ok(())
}
