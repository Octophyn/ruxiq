use std::collections::HashSet;

use async_trait::async_trait;
use regex::Regex;
use ruxiq_agent::{Guard, GuardContext, GuardVerdict};
use serde_json::Value;

struct ArgRule {
    tool: String, // exact name or `*`
    pattern: Regex,
    reason: String,
}

/// Which tools may be called, and with what. Applied to every call just before it runs,
/// including calls a person approved with edited arguments.
///
/// With an allow-list, only listed tools can run. A deny-list always wins.
/// Argument rules refuse a call when any string inside its arguments matches a pattern
/// (for example paths outside a directory, or URLs to internal hosts).
#[derive(Default)]
pub struct ToolPolicy {
    allow: Option<HashSet<String>>,
    deny: HashSet<String>,
    arg_rules: Vec<ArgRule>,
}

impl ToolPolicy {
    /// Every tool allowed, nothing forbidden yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Only these tools (and others allowed by further calls) may run.
    pub fn allow(mut self, tools: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.allow
            .get_or_insert_with(HashSet::new)
            .extend(tools.into_iter().map(Into::into));
        self
    }

    /// These tools may never run, even if allowed.
    pub fn deny(mut self, tools: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.deny.extend(tools.into_iter().map(Into::into));
        self
    }

    /// Refuses calls to `tool` (`"*"` for every tool) when a string argument matches `pattern`.
    pub fn forbid_argument(
        mut self,
        tool: impl Into<String>,
        pattern: &str,
        reason: impl Into<String>,
    ) -> Result<Self, regex::Error> {
        self.arg_rules.push(ArgRule {
            tool: tool.into(),
            pattern: Regex::new(pattern)?,
            reason: reason.into(),
        });
        Ok(self)
    }
}

fn strings<'a>(v: &'a Value, out: &mut Vec<&'a str>) {
    match v {
        Value::String(s) => out.push(s),
        Value::Array(a) => a.iter().for_each(|x| strings(x, out)),
        Value::Object(o) => o.values().for_each(|x| strings(x, out)),
        _ => {}
    }
}

#[async_trait]
impl Guard for ToolPolicy {
    async fn check_tool_call(
        &self,
        tool: &str,
        arguments: &Value,
        _: &GuardContext<'_>,
    ) -> GuardVerdict {
        if self.deny.contains(tool) {
            return GuardVerdict::Block(format!("the tool `{tool}` is not permitted"));
        }
        if self.allow.as_ref().is_some_and(|a| !a.contains(tool)) {
            return GuardVerdict::Block(format!("the tool `{tool}` is not on the allow-list"));
        }
        let mut texts = vec![];
        strings(arguments, &mut texts);
        for rule in self
            .arg_rules
            .iter()
            .filter(|r| r.tool == "*" || r.tool == tool)
        {
            if texts.iter().any(|t| rule.pattern.is_match(t)) {
                return GuardVerdict::Block(rule.reason.clone());
            }
        }
        GuardVerdict::Allow
    }
}
