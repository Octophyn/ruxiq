//! Tools three ways (`#[tool]`, `#[derive(ToolArgs)]` with `FnTool`, and the `Tool` trait), plus permissions and
//! approval of risky calls.
//!
//! ```text
//! cargo run -p ruxiq --example tools --features agent,tools
//! ```

use std::sync::atomic::{AtomicU64, Ordering};

use ruxiq::prelude::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use serde_json::{Value, json};

// 1. A function. The schema comes from the parameters, the descriptions from the doc comment.

/// Searches the product catalogue.
///
/// # Arguments
/// * `query` - Words to look for.
/// * `limit` - Most results to return.
#[tool(read_only, idempotent)]
async fn search(query: String, #[arg(default = 3)] limit: u32) -> Vec<String> {
    (1..=limit).map(|i| format!("{query} #{i}")).collect()
}

// 2. An arguments struct, when the same arguments are shared or the closure needs captured state.

/// What to refund.
#[derive(ToolArgs)]
struct Refund {
    /// The order to refund.
    order: u64,
    /// Amount in cents; the whole order when left out.
    cents: Option<u64>,
}

// 3. The trait, for tools with their own state, a client or a protocol.

/// Counts calls; a stand-in for a tool holding a connection pool.
struct Counter {
    spec: ToolSpec,
    calls: AtomicU64,
}

#[async_trait]
impl Tool for Counter {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, ctx: &ToolContext, _input: Value) -> Result<ToolOutput, ToolError> {
        let n = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
        let who = ctx.principal.subject.as_deref().unwrap_or("anonymous");
        Ok(ToolOutput {
            value: json!({"calls": n, "caller": who}),
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let refund = FnTool::new("refund", "Refunds an order.", |r: Refund| async move {
        Ok::<_, ToolError>(match r.cents {
            Some(c) => format!("refunded {c} cents of order {}", r.order),
            None => format!("refunded order {}", r.order),
        })
    })
    .risk(Risk::Dangerous) // waits for a person before it runs
    .permission("orders:refund"); // and the caller must hold this permission
    let counter = Counter {
        spec: ToolSpec::new(
            "count",
            "Counts how often it was called.",
            ruxiq::tools::schema_of::<NoArgs>(),
        ),
        calls: AtomicU64::new(0),
    };

    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("search", json!({"query": "tea"})),
        Reply::call("count", json!({})),
        Reply::call("refund", json!({"order": 42, "cents": 500})),
        Reply::text("Found three teas and refunded 5.00 of order 42."),
    ]));
    let agent = Agent::builder(llm)
        .tool(Arc::new(search_tool()))
        .tool(Arc::new(refund))
        .tool(Arc::new(counter))
        .build()?;

    let ada = Principal::anonymous()
        .subject("ada")
        .tenant("shop")
        .grant("orders:refund");
    let report = agent
        .run_with(
            "Find tea, then refund 5.00 of order 42.",
            RunOptions::new().principal(ada.clone()),
        )
        .await?;

    // the run stopped before the dangerous call; the request is plain data to show a person
    assert_eq!(report.status, RunStatus::WaitingApproval);
    let ask = &report.pending_approvals[0];
    println!("approve `{}` with {}?", ask.tool, ask.arguments);

    let done = agent
        .resume(
            report.state,
            vec![(ask.call_id.clone(), Decision::Approve)],
            RunOptions::new().principal(ada),
        )
        .await?;
    assert_eq!(done.status, RunStatus::Completed);
    for m in done.state.messages.iter().filter(|m| m.role == Role::Tool) {
        println!("  tool result: {}", m.content);
    }
    println!("{}", done.text().unwrap_or_default());
    Ok(())
}
