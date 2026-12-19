use std::collections::{HashMap, HashSet};

use crate::spec::ToolSpec;

/// Chooses which tools to offer a model for a task, so it sees a handful of
/// relevant ones instead of the whole catalogue.
pub trait ToolSelector: Send + Sync {
    /// Names of at most `limit` tools from `specs` that suit `task`, best first.
    fn select(&self, task: &str, specs: &[ToolSpec], limit: usize) -> Vec<String>;
}

/// Offers everything (up to the limit), in name order.
#[derive(Debug, Clone, Copy, Default)]
pub struct AllTools;

impl ToolSelector for AllTools {
    fn select(&self, _: &str, specs: &[ToolSpec], limit: usize) -> Vec<String> {
        let mut names: Vec<String> = specs.iter().map(|s| s.name.clone()).collect();
        names.sort();
        names.truncate(limit);
        names
    }
}

/// Offers tools that carry any of the given tags.
#[derive(Debug, Clone)]
pub struct TagSelector(pub Vec<String>);

impl ToolSelector for TagSelector {
    fn select(&self, _: &str, specs: &[ToolSpec], limit: usize) -> Vec<String> {
        let mut names: Vec<String> = specs
            .iter()
            .filter(|s| s.tags.iter().any(|t| self.0.contains(t)))
            .map(|s| s.name.clone())
            .collect();
        names.sort();
        names.truncate(limit);
        names
    }
}

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for", "from", "how", "i", "in",
    "is", "it", "me", "my", "of", "on", "or", "please", "the", "to", "use", "what", "when",
    "where", "which", "with", "you", "your",
];

fn tokens(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 1 && !STOPWORDS.contains(w))
        .map(str::to_owned)
        .collect()
}

/// Ranks tools by how well their name, tags and description match the words of
/// the task; words that few tools mention count for more.
///
/// If nothing matches at all, it falls back to offering the first tools by
/// name (see [`fallback_all`](Self::fallback_all)), because an agent with no
/// tools cannot recover from a poor guess.
#[derive(Debug, Clone)]
pub struct KeywordSelector {
    fallback_all: bool,
}

impl Default for KeywordSelector {
    fn default() -> Self {
        Self { fallback_all: true }
    }
}

impl KeywordSelector {
    /// A selector that falls back to every tool when none matches.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether to offer some tools when none matches the task (default true).
    pub fn fallback_all(mut self, fallback: bool) -> Self {
        self.fallback_all = fallback;
        self
    }
}

impl ToolSelector for KeywordSelector {
    fn select(&self, task: &str, specs: &[ToolSpec], limit: usize) -> Vec<String> {
        let words: HashSet<String> = tokens(task).into_iter().collect();
        // how many tools mention each word: rare words are stronger evidence
        let fields: Vec<(HashSet<String>, HashSet<String>, HashSet<String>)> = specs
            .iter()
            .map(|s| {
                (
                    tokens(&s.name.replace(['_', '-'], " "))
                        .into_iter()
                        .collect(),
                    s.tags.iter().flat_map(|t| tokens(t)).collect(),
                    tokens(&s.description).into_iter().collect(),
                )
            })
            .collect();
        let mut df: HashMap<&str, usize> = HashMap::new();
        for w in &words {
            let n = fields
                .iter()
                .filter(|(name, tags, desc)| {
                    name.contains(w) || tags.contains(w) || desc.contains(w)
                })
                .count();
            df.insert(w.as_str(), n);
        }
        let total = specs.len().max(1) as f64;

        let mut scored: Vec<(f64, &str)> = specs
            .iter()
            .zip(&fields)
            .map(|(spec, (name, tags, desc))| {
                let score: f64 = words
                    .iter()
                    .map(|w| {
                        let idf = (1.0 + total / df[w.as_str()].max(1) as f64).ln();
                        let weight = if name.contains(w) {
                            3.0
                        } else if tags.contains(w) {
                            2.0
                        } else if desc.contains(w) {
                            1.0
                        } else {
                            0.0
                        };
                        weight * idf
                    })
                    .sum();
                (score, spec.name.as_str())
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));

        let matched: Vec<String> = scored
            .iter()
            .filter(|(s, _)| *s > 0.0)
            .take(limit)
            .map(|(_, n)| (*n).to_owned())
            .collect();
        if matched.is_empty() && self.fallback_all {
            return AllTools.select(task, specs, limit);
        }
        matched
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec(name: &str, description: &str, tags: &[&str]) -> ToolSpec {
        let mut s = ToolSpec::new(name, description, json!({"type": "object"}));
        s.tags = tags.iter().map(|t| (*t).to_owned()).collect();
        s
    }

    fn catalogue() -> Vec<ToolSpec> {
        vec![
            spec(
                "get_weather",
                "Current weather and forecast for a city",
                &["weather", "travel"],
            ),
            spec("search_web", "Search the web for pages", &["search"]),
            spec(
                "send_email",
                "Send an email message to a recipient",
                &["email", "comms"],
            ),
            spec("read_file", "Read a file from disk", &["files"]),
            spec("write_file", "Write text to a file on disk", &["files"]),
            spec("calculator", "Evaluate arithmetic expressions", &["math"]),
        ]
    }

    #[test]
    fn the_relevant_tools_come_first() {
        let sel = KeywordSelector::new();
        assert_eq!(
            sel.select("what is the weather forecast in Paris", &catalogue(), 2)[0],
            "get_weather"
        );
        assert_eq!(
            sel.select("email the report to Bob", &catalogue(), 3)[0],
            "send_email"
        );
        let files = sel.select("save the notes into a file", &catalogue(), 2);
        assert_eq!(
            files.iter().map(String::as_str).collect::<HashSet<_>>(),
            ["read_file", "write_file"].into_iter().collect()
        );
        assert_eq!(sel.select("do some math", &catalogue(), 1), ["calculator"]);
    }

    #[test]
    fn names_outweigh_tags_which_outweigh_descriptions() {
        let specs = vec![
            spec("alpha", "handles zebra requests", &[]),
            spec("beta", "unrelated", &["zebra"]),
            spec("zebra", "unrelated", &[]),
        ];
        assert_eq!(
            KeywordSelector::new().select("zebra", &specs, 3),
            ["zebra", "beta", "alpha"]
        );
    }

    #[test]
    fn the_limit_is_respected_and_nothing_matching_falls_back_unless_disabled() {
        let sel = KeywordSelector::new();
        assert_eq!(
            sel.select("weather email files math search", &catalogue(), 3)
                .len(),
            3
        );
        assert_eq!(
            sel.select("quantum chromodynamics", &catalogue(), 2),
            ["calculator", "get_weather"],
            "falls back to the first tools by name"
        );
        assert!(
            sel.clone()
                .fallback_all(false)
                .select("quantum chromodynamics", &catalogue(), 2)
                .is_empty()
        );
        assert!(sel.select("anything", &[], 5).is_empty());
        assert!(sel.select("", &catalogue(), 0).is_empty());
    }

    #[test]
    fn all_and_tag_selectors() {
        assert_eq!(
            AllTools.select("x", &catalogue(), 2),
            ["calculator", "get_weather"]
        );
        assert_eq!(
            TagSelector(vec!["files".into()]).select("x", &catalogue(), 10),
            ["read_file", "write_file"]
        );
        assert!(
            TagSelector(vec!["none".into()])
                .select("x", &catalogue(), 10)
                .is_empty()
        );
    }
}
