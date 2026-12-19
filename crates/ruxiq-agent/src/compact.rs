//! Summarising old turns so long conversations keep their substance within the context window.

use ruxiq_models::prompt::{Message, Role};

use crate::agent::Agent;
use crate::error::Result;
use crate::state::{RunState, Summary};

fn render(messages: &[Message]) -> String {
    let mut out = String::new();
    for m in messages {
        let who = match m.role {
            Role::User => "User",
            Role::Assistant => "Assistant",
            Role::Tool => "Tool result",
            _ => "System",
        };
        let mut content: String = m.content.chars().take(1500).collect();
        if m.content.chars().count() > 1500 {
            content.push_str(" [...]");
        }
        out.push_str(&format!("{who}: {content}\n"));
        for c in &m.tool_calls {
            out.push_str(&format!("Assistant called {}({})\n", c.name, c.arguments));
        }
    }
    out
}

impl Agent {
    /// Replaces everything before the last `keep_turns` user turns with a model-written summary.
    /// The messages stay in the state (so rollback still works); only what the model sees changes.
    /// Returns whether anything was summarised.
    pub async fn compact(&self, state: &mut RunState, keep_turns: usize) -> Result<bool> {
        let covers = state.summary.as_ref().map_or(0, |s| s.covers);
        let users: Vec<usize> = state
            .messages
            .iter()
            .enumerate()
            .skip(covers)
            .filter(|(_, m)| m.role == Role::User)
            .map(|(i, _)| i)
            .collect();
        let keep = keep_turns.max(1);
        if users.len() <= keep {
            return Ok(false);
        }
        let cut = users[users.len() - keep];
        if cut <= covers {
            return Ok(false);
        }
        let previous = state
            .summary
            .as_ref()
            .map(|s| format!("Earlier summary:\n{}\n\n", s.text))
            .unwrap_or_default();
        let (text, used) = self
            .complete(
                "You condense conversations. Write a compact summary that keeps facts, decisions, names, numbers, open questions and what tools found. Reply with only the summary.",
                format!("{previous}New conversation to fold in:\n{}", render(&state.messages[covers..cut])),
            )
            .await?;
        // summarising is part of the run's cost
        state.usage.add(used);
        if text.trim().is_empty() {
            return Ok(false);
        }
        state.summary = Some(Summary {
            covers: cut,
            text: text.trim().to_string(),
        });
        Ok(true)
    }

    pub(crate) async fn compact_if_needed(&self, state: &mut RunState) -> Result<bool> {
        let Some(limit) = self.config.summarize_over else {
            return Ok(false);
        };
        let covers = state
            .summary
            .as_ref()
            .map_or(0, |s| s.covers)
            .min(state.messages.len());
        if self.context.count_messages(&state.messages[covers..]) <= limit {
            return Ok(false);
        }
        self.compact(state, self.config.keep_turns).await
    }
}
