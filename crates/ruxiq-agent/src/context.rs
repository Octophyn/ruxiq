use ruxiq_models::prompt::{Message, Role};
use ruxiq_models::tool::ToolDefinition;

/// Estimates how many tokens a text takes.
pub trait TokenCounter: Send + Sync {
    /// Tokens in `text`.
    fn count(&self, text: &str) -> usize;
}

/// About four characters per token: close enough for budgeting.
#[derive(Debug, Clone, Copy, Default)]
pub struct ApproxCounter;

impl TokenCounter for ApproxCounter {
    fn count(&self, text: &str) -> usize {
        text.chars().count().div_ceil(4)
    }
}

/// Per-message overhead of role markers and framing.
const MESSAGE_OVERHEAD: usize = 4;

fn message_tokens(counter: &dyn TokenCounter, m: &Message) -> usize {
    let calls: usize = m
        .tool_calls
        .iter()
        .map(|c| counter.count(&c.name) + counter.count(&c.arguments.to_string()))
        .sum();
    counter.count(&m.content) + calls + MESSAGE_OVERHEAD
}

/// Keeps the conversation within a token budget by dropping the oldest turns.
///
/// A tool call and its results are never separated (providers reject a call
/// without its result, or a result without its call), the most recent user turn
/// is always kept in full, and the history always starts with a user message.
pub struct ContextManager {
    counter: Box<dyn TokenCounter>,
}

impl Default for ContextManager {
    fn default() -> Self {
        Self {
            counter: Box::new(ApproxCounter),
        }
    }
}

impl ContextManager {
    /// A manager counting with `counter`.
    pub fn new(counter: Box<dyn TokenCounter>) -> Self {
        Self { counter }
    }

    /// Estimated tokens in `messages`.
    pub fn count_messages(&self, messages: &[Message]) -> usize {
        messages
            .iter()
            .map(|m| {
                self.counter.count(&m.content)
                    + m.tool_calls
                        .iter()
                        .map(|c| self.counter.count(&c.arguments.to_string()))
                        .sum::<usize>()
            })
            .sum()
    }

    /// Tokens used by the fixed part of every request: system prompt and tool definitions.
    pub fn fixed_tokens(&self, system: &str, tools: &[ToolDefinition]) -> usize {
        self.counter.count(system)
            + tools
                .iter()
                .map(|t| {
                    self.counter.count(&t.name)
                        + self.counter.count(&t.description)
                        + self.counter.count(&t.parameters.to_string())
                })
                .sum::<usize>()
    }

    /// The messages that fit in `budget` tokens, oldest dropped first.
    pub fn fit(&self, messages: &[Message], budget: usize) -> Vec<Message> {
        let cost: Vec<usize> = messages
            .iter()
            .map(|m| message_tokens(&*self.counter, m))
            .collect();
        if cost.iter().sum::<usize>() <= budget {
            return messages.to_vec();
        }

        // atomic groups: a lone message, or an assistant message with all its tool results
        let mut groups: Vec<(usize, usize)> = Vec::new(); // [start, end)
        let mut i = 0;
        while i < messages.len() {
            let start = i;
            i += 1;
            if messages[start].role == Role::Assistant && !messages[start].tool_calls.is_empty() {
                while i < messages.len() && messages[i].role == Role::Tool {
                    i += 1;
                }
            }
            groups.push((start, i));
        }

        // never drop the latest user turn: everything from the last user message on
        let protected_from = messages
            .iter()
            .rposition(|m| m.role == Role::User)
            .unwrap_or(0);
        let mut first = 0;
        let mut total: usize = cost.iter().sum();
        while total > budget && first < groups.len() && groups[first].1 <= protected_from {
            total -= cost[groups[first].0..groups[first].1].iter().sum::<usize>();
            first += 1;
        }
        // start on a user message
        while first < groups.len()
            && groups[first].1 <= protected_from
            && messages[groups[first].0].role != Role::User
        {
            total -= cost[groups[first].0..groups[first].1].iter().sum::<usize>();
            first += 1;
        }

        let mut kept: Vec<Message> =
            messages[groups.get(first).map_or(messages.len(), |g| g.0)..].to_vec();
        if total > budget {
            // the current turn alone is too big: shorten the largest tool results, oldest first
            for m in kept.iter_mut().filter(|m| m.role == Role::Tool) {
                if total <= budget {
                    break;
                }
                let before = message_tokens(&*self.counter, m);
                let keep: String = m.content.chars().take(400).collect();
                if keep.len() < m.content.len() {
                    m.content = format!("{keep}\n…[shortened to fit the context window]");
                    total = total + message_tokens(&*self.counter, m) - before;
                }
            }
        }
        kept
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruxiq_models::tool::ToolCall;
    use serde_json::json;

    fn call(id: &str) -> ToolCall {
        ToolCall::new(id, "search", json!({"q": "x"}))
    }

    fn convo() -> Vec<Message> {
        vec![
            Message::user("first question ".repeat(10)),
            Message::assistant_tool_calls("", vec![call("a")]),
            Message::tool_result("a", "first result ".repeat(10)),
            Message::assistant("first answer ".repeat(10)),
            Message::user("second question ".repeat(10)),
            Message::assistant_tool_calls("", vec![call("b"), call("c")]),
            Message::tool_result("b", "result b ".repeat(10)),
            Message::tool_result("c", "result c ".repeat(10)),
            Message::assistant("second answer ".repeat(10)),
            Message::user("latest question"),
        ]
    }

    fn total(cm: &ContextManager, m: &[Message]) -> usize {
        m.iter().map(|x| message_tokens(&*cm.counter, x)).sum()
    }

    #[test]
    fn everything_fits_when_the_budget_allows() {
        let cm = ContextManager::default();
        assert_eq!(cm.fit(&convo(), 100_000), convo());
        assert!(cm.fit(&[], 10).is_empty());
    }

    #[test]
    fn oldest_turns_go_first_and_tool_calls_stay_with_their_results() {
        let cm = ContextManager::default();
        let all = convo();
        let budget = total(&cm, &all) - 50;
        let kept = cm.fit(&all, budget);
        assert!(total(&cm, &kept) <= budget);
        assert!(kept.len() < all.len());
        assert_eq!(kept.last(), all.last());
        assert_eq!(
            kept[0].role,
            Role::User,
            "history must start with a user message"
        );
        // every tool result is preceded by the assistant message that made the call
        for (i, m) in kept
            .iter()
            .enumerate()
            .filter(|(_, m)| m.role == Role::Tool)
        {
            let owner = kept[..i]
                .iter()
                .rev()
                .find(|x| x.role == Role::Assistant)
                .expect("a call precedes its result");
            assert!(
                owner
                    .tool_calls
                    .iter()
                    .any(|c| Some(&c.id) == m.tool_call_id.as_ref()),
                "orphaned result {i}"
            );
        }
        // and every call has all its results
        for (i, m) in kept
            .iter()
            .enumerate()
            .filter(|(_, m)| !m.tool_calls.is_empty())
        {
            let results = kept[i + 1..]
                .iter()
                .take_while(|x| x.role == Role::Tool)
                .count();
            assert_eq!(
                results,
                m.tool_calls.len(),
                "call without all of its results"
            );
        }
    }

    #[test]
    fn the_latest_turn_is_never_dropped() {
        let cm = ContextManager::default();
        let kept = cm.fit(&convo(), 1);
        assert_eq!(kept.last().unwrap().content, "latest question");
        assert_eq!(kept[0].role, Role::User);
        let mut huge = convo();
        huge.push(Message::assistant_tool_calls("", vec![call("z")]));
        huge.push(Message::tool_result("z", "x".repeat(5000)));
        let kept = cm.fit(&huge, 200);
        assert_eq!(kept[0].content, "latest question");
        assert!(
            kept.last().unwrap().content.contains("shortened to fit"),
            "a giant fresh result is trimmed instead"
        );
        assert!(kept.last().unwrap().content.len() < 600);
    }

    #[test]
    fn fixed_overhead_counts_system_and_tools() {
        let cm = ContextManager::default();
        let tools = vec![ToolDefinition::new(
            "search",
            "Searches",
            json!({"type": "object", "properties": {"q": {"type": "string"}}}),
        )];
        assert!(cm.fixed_tokens("be brief", &tools) > cm.fixed_tokens("be brief", &[]));
        assert_eq!(ApproxCounter.count("abcd"), 1);
        assert_eq!(ApproxCounter.count("abcde"), 2);
        assert_eq!(ApproxCounter.count(""), 0);
    }
}
