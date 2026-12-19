//! Your own model provider: implement `LLM` and it works everywhere a built-in one does (agents, graphs, routers,
//! caches, configuration through `Catalog::llm` / `Catalog::llm_provider`).
//!
//! ```text
//! cargo run -p ruxiq --example custom_provider --features agent
//! ```
//!
//! This one answers from a fixed table, without a network, like a rule-based fallback for when every hosted model is
//! down. For a provider that calls an HTTP API (retries, error mapping, server-sent events) see
//! `crates/ruxiq-models/examples/custom_provider.rs`.

use ruxiq::models::error::ModelError;
use ruxiq::models::prompt::Prompt;
use ruxiq::models::response::{ChatResponse, ChatStream, FinishReason, StreamChunk, TokenUsage};
use ruxiq::models::tool::ToolCall;
use ruxiq::prelude::*;
use ruxiq_testkit::conformance::{LlmCapabilities, llm as check_llm};
use serde_json::{Value, json};

/// Answers from a table of keywords.
struct Faq {
    answers: Vec<(&'static str, &'static str)>,
}

impl Faq {
    fn answer(&self, prompt: &Prompt) -> ChatResponse {
        // the conversation so far; agents put the new user turn in the history, other callers in `prompt.text`
        let messages = prompt.messages();
        let Some(last) = messages.last() else {
            return self.response("Ask me something.".to_owned());
        };
        // a tool result last: report it (this is how a model finishes a tool call)
        if last.role == Role::Tool {
            return self.response(format!("the tool returned: {}", last.content));
        }
        let question = last.content.to_lowercase();
        // offered a tool that the question names: call it, with the rest of the question as JSON arguments
        if let Some(rest) = question.strip_prefix("/call ") {
            let (name, args) = rest.split_once(' ').unwrap_or((rest, "{}"));
            if prompt.tools.iter().any(|t| t.name == name) {
                let args: Value = serde_json::from_str(args).unwrap_or_else(|_| json!({}));
                let mut response = self.response(String::new());
                response.tool_calls = vec![ToolCall::new("call-1", name, args)];
                response.finish_reason = Some(FinishReason::ToolCalls);
                return response;
            }
        }
        let text = self
            .answers
            .iter()
            .find(|(keyword, _)| question.contains(keyword))
            .map(|(_, answer)| *answer)
            .unwrap_or("I do not know; a person will get back to you.");
        self.response(text.to_owned())
    }

    fn response(&self, text: String) -> ChatResponse {
        // count words as tokens: good enough for budgets and reports
        let usage = TokenUsage::new(1, text.split_whitespace().count().max(1) as u64);
        let mut r = ChatResponse::new(text, "faq-v1").with_usage(usage);
        r.finish_reason = Some(FinishReason::Stop);
        r
    }
}

#[async_trait]
impl LLM for Faq {
    fn provider(&self) -> &str {
        "faq"
    }

    fn model(&self) -> &str {
        "faq-v1"
    }

    async fn run(&self, prompt: Prompt) -> Result<ChatResponse, ModelError> {
        Ok(self.answer(&prompt))
    }

    async fn stream(&self, prompt: Prompt) -> Result<ChatStream, ModelError> {
        let full = self.answer(&prompt);
        // one chunk per word, then a final chunk with the tool calls, usage and finish reason
        let mut chunks: Vec<Result<StreamChunk, ModelError>> = full
            .text
            .split_inclusive(' ')
            .map(|w| Ok(StreamChunk::text(w)))
            .collect();
        let mut last = StreamChunk::tool_calls(full.tool_calls);
        last.done = true;
        last.usage = Some(full.usage);
        last.finish_reason = full.finish_reason;
        chunks.push(Ok(last));
        Ok(Box::pin(futures_util::stream::iter(chunks)))
    }

    async fn run_json(&self, _prompt: Prompt, _schema: Value) -> Result<ChatResponse, ModelError> {
        // say clearly what is not supported, rather than returning text that is not JSON
        Err(ModelError::InvalidRequest(
            "the FAQ model cannot produce JSON".into(),
        ))
    }
}

/// Looks up an order's status.
///
/// # Arguments
/// * `id` - The order number.
#[tool(read_only)]
async fn order_status(id: u64) -> String {
    format!("order {id} has shipped")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let faq = Arc::new(Faq {
        answers: vec![
            ("refund", "Refunds are issued within 14 days."),
            ("hours", "We are open 9 to 5, Monday to Friday."),
        ],
    });

    // the same suite the built-in providers pass; run it in your provider's tests
    check_llm(
        &*faq,
        LlmCapabilities::all().json(false).deterministic(true),
    )
    .await;
    println!("the FAQ model passes the LLM conformance suite");

    let agent = Agent::builder(faq)
        .tool(Arc::new(order_status_tool()))
        .build()?;
    for question in [
        "When do I get my refund?",
        "/call order_status {\"id\": 42}",
    ] {
        let report = agent.run(question).await?;
        println!("{question}\n  -> {}", report.text().unwrap_or_default());
    }
    Ok(())
}
