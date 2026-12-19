use async_trait::async_trait;
use regex::{Regex, RegexSet};
use ruxiq_agent::{Guard, GuardContext, GuardVerdict};

/// Size limits and banned content for what users send and what the agent answers.
#[derive(Default)]
pub struct ContentPolicy {
    max_input_chars: Option<usize>,
    max_output_chars: Option<usize>,
    banned: Option<RegexSet>,
    banned_in_output_only: Option<RegexSet>,
    reasons: Vec<String>,
}

impl ContentPolicy {
    /// No limits and no banned patterns yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Refuses user messages longer than `n` characters.
    pub fn max_input_chars(mut self, n: usize) -> Self {
        self.max_input_chars = Some(n);
        self
    }

    /// Longer answers are cut at this length rather than refused.
    pub fn max_output_chars(mut self, n: usize) -> Self {
        self.max_output_chars = Some(n);
        self
    }

    /// Patterns (case-insensitive regexes) that may appear in neither input nor output.
    pub fn ban(mut self, patterns: &[&str]) -> Result<Self, regex::Error> {
        let wrapped: Vec<String> = patterns.iter().map(|p| format!("(?i){p}")).collect();
        for p in &wrapped {
            Regex::new(p)?;
        }
        self.reasons = patterns.iter().map(|s| s.to_string()).collect();
        self.banned = Some(RegexSet::new(&wrapped)?);
        Ok(self)
    }

    /// Patterns that may not appear in answers (for example internal project names).
    pub fn ban_in_output(mut self, patterns: &[&str]) -> Result<Self, regex::Error> {
        let wrapped: Vec<String> = patterns.iter().map(|p| format!("(?i){p}")).collect();
        self.banned_in_output_only = Some(RegexSet::new(&wrapped)?);
        Ok(self)
    }
}

#[async_trait]
impl Guard for ContentPolicy {
    async fn check_input(&self, text: &str, _: &GuardContext<'_>) -> GuardVerdict {
        if let Some(max) = self.max_input_chars
            && text.chars().count() > max
        {
            return GuardVerdict::Block(format!("the message is longer than {max} characters"));
        }
        if self.banned.as_ref().is_some_and(|b| b.is_match(text)) {
            return GuardVerdict::Block("the message contains content that is not allowed".into());
        }
        GuardVerdict::Allow
    }

    async fn check_output(&self, text: &str, _: &GuardContext<'_>) -> GuardVerdict {
        if self.banned.as_ref().is_some_and(|b| b.is_match(text))
            || self
                .banned_in_output_only
                .as_ref()
                .is_some_and(|b| b.is_match(text))
        {
            return GuardVerdict::Block("the answer contains content that is not allowed".into());
        }
        match self.max_output_chars {
            Some(max) if text.chars().count() > max => {
                GuardVerdict::Rewrite(text.chars().take(max).collect::<String>() + " [cut]")
            }
            _ => GuardVerdict::Allow,
        }
    }
}
