//! A scripted model for testing agents without a real provider.

use std::collections::VecDeque;
use std::sync::Mutex;

use async_trait::async_trait;
use futures_util::stream;
use ruxiq_models::error::ModelError;
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Prompt, Reasoning};
use ruxiq_models::response::{ChatResponse, ChatStream, FinishReason, StreamChunk, TokenUsage};
use ruxiq_models::tool::ToolCall;
use serde_json::Value;

/// One canned model reply.
#[derive(Debug, Clone)]
pub struct Reply {
    /// The answer text (may be empty when the reply only calls tools).
    pub text: String,
    /// Tool calls asked for, as (name, arguments).
    pub tool_calls: Vec<(String, Value)>,
    /// Token usage reported for the reply (10 prompt, 5 completion by default).
    pub usage: TokenUsage,
    /// Reasoning the model "shares" with this reply; streamed as reasoning deltas before the text.
    pub reasoning: Option<String>,
}

impl Reply {
    /// A reply that answers with `text`.
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            tool_calls: vec![],
            usage: TokenUsage::new(10, 5),
            reasoning: None,
        }
    }

    /// A reply that asks for one tool call.
    pub fn call(name: impl Into<String>, arguments: Value) -> Self {
        Self {
            text: String::new(),
            tool_calls: vec![(name.into(), arguments)],
            usage: TokenUsage::new(10, 5),
            reasoning: None,
        }
    }

    /// A reply that asks for several tool calls at once.
    pub fn calls(calls: Vec<(&str, Value)>) -> Self {
        Self {
            text: String::new(),
            tool_calls: calls.into_iter().map(|(n, a)| (n.to_owned(), a)).collect(),
            usage: TokenUsage::new(10, 5),
            reasoning: None,
        }
    }

    /// Adds answer text, e.g. next to tool calls.
    pub fn with_text(mut self, text: impl Into<String>) -> Self {
        self.text = text.into();
        self
    }

    /// Sets the reported token usage.
    pub fn with_usage(mut self, prompt: u64, completion: u64) -> Self {
        self.usage = TokenUsage::new(prompt, completion);
        self
    }

    /// Adds reasoning to the reply. It comes back signed (`"scripted-signature"`) with provider
    /// `"scripted"`, so tests can check that it is sent back on the next turn.
    pub fn with_reasoning(mut self, text: impl Into<String>) -> Self {
        self.reasoning = Some(text.into());
        self
    }

    fn reasoning(&self) -> Vec<Reasoning> {
        self.reasoning
            .iter()
            .map(|t| Reasoning::new("scripted", t.clone()).signed("scripted-signature"))
            .collect()
    }

    fn finish_reason(&self) -> FinishReason {
        if self.tool_calls.is_empty() {
            FinishReason::Stop
        } else {
            FinishReason::ToolCalls
        }
    }
}

type Slot = Result<Reply, ModelError>;

/// Plays back replies in order and records every prompt it was given.
///
/// Tool call ids are left empty, as some providers do, so agents must assign
/// their own. When the script runs out it fails, which makes a test that loops
/// longer than intended fail loudly.
pub struct ScriptedLlm {
    script: Mutex<VecDeque<Slot>>,
    prompts: Mutex<Vec<Prompt>>,
}

impl ScriptedLlm {
    /// A model that plays `replies` back in order; once they run out, every call fails.
    pub fn new(replies: Vec<Reply>) -> Self {
        Self {
            script: Mutex::new(replies.into_iter().map(Ok).collect()),
            prompts: Mutex::new(vec![]),
        }
    }

    /// Adds a failure to the end of the script.
    pub fn then_fail(self, message: &str) -> Self {
        self.script
            .lock()
            .unwrap()
            .push_back(Err(ModelError::Provider {
                status: Some(500),
                message: message.into(),
            }));
        self
    }

    /// Adds a reply to the end of the script.
    pub fn then(self, reply: Reply) -> Self {
        self.script.lock().unwrap().push_back(Ok(reply));
        self
    }

    /// Every prompt received so far.
    pub fn prompts(&self) -> Vec<Prompt> {
        self.prompts.lock().unwrap().clone()
    }

    /// How many calls have been made.
    pub fn calls(&self) -> usize {
        self.prompts.lock().unwrap().len()
    }

    /// Replies (and failures) not yet used.
    pub fn remaining(&self) -> usize {
        self.script.lock().unwrap().len()
    }

    fn next(&self, prompt: Prompt) -> Result<Reply, ModelError> {
        self.prompts.lock().unwrap().push(prompt);
        self.script.lock().unwrap().pop_front().unwrap_or_else(|| {
            Err(ModelError::Provider {
                status: None,
                message: "the scripted model ran out of replies".into(),
            })
        })
    }
}

fn to_calls(reply: &Reply) -> Vec<ToolCall> {
    reply
        .tool_calls
        .iter()
        .map(|(name, arguments)| ToolCall::new(String::new(), name.clone(), arguments.clone()))
        .collect()
}

#[async_trait]
impl LLM for ScriptedLlm {
    fn provider(&self) -> &str {
        "scripted"
    }

    fn model(&self) -> &str {
        "scripted-1"
    }

    async fn run(&self, prompt: Prompt) -> Result<ChatResponse, ModelError> {
        let reply = self.next(prompt)?;
        Ok(ChatResponse::new(reply.text.clone(), "scripted-1")
            .with_usage(reply.usage)
            .with_tool_calls(to_calls(&reply))
            .with_reasoning(reply.reasoning())
            .with_finish_reason(reply.finish_reason()))
    }

    async fn stream(&self, prompt: Prompt) -> Result<ChatStream, ModelError> {
        let reply = self.next(prompt)?;
        let mut chunks: Vec<Result<StreamChunk, ModelError>> = vec![];
        if let Some(r) = &reply.reasoning {
            chunks.extend(
                r.split_inclusive(' ')
                    .map(|w| Ok(StreamChunk::reasoning_text(w))),
            );
        }
        chunks.extend(
            reply
                .text
                .split_inclusive(' ')
                .map(|w| Ok(StreamChunk::text(w))),
        );
        chunks.push(Ok(StreamChunk::done(Some(reply.usage))
            .with_tool_calls(to_calls(&reply))
            .with_reasoning(reply.reasoning())
            .with_finish_reason(reply.finish_reason())));
        Ok(Box::pin(stream::iter(chunks)))
    }

    async fn run_json(&self, prompt: Prompt, _: Value) -> Result<ChatResponse, ModelError> {
        self.run(prompt).await
    }
}
