//! `{placeholders}` in an agent's instructions, filled in from session state and artifacts for every run.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

/// Values for the placeholders in an agent's instructions (its system prompt), given with
/// [`RunOptions::vars`](crate::RunOptions::vars). Session runners fill it in from the session.
///
/// | Placeholder | Becomes |
/// |---|---|
/// | `{key}` or `{state.key}` | the state value `key` (text as is, anything else as JSON); keys may have a prefix such as `user:name` |
/// | `{artifact.name}` | the text of the artifact `name` |
/// | `{key?}`, `{artifact.name?}` | the same, or nothing when there is no such value |
/// | `{{` … `}}`, or braces around anything else (JSON, code) | left as written |
///
/// A placeholder without `?` whose value is missing stops the run before the model is called. Values are inserted
/// once and never read again, so text from users cannot add placeholders.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct InstructionVars {
    /// Values for `{key}` (and `{app:key}`, `{user:key}`) placeholders.
    pub state: Map<String, Value>,
    /// Texts for `{artifact.name}` placeholders.
    pub artifacts: BTreeMap<String, String>,
}

impl InstructionVars {
    /// No values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the state values.
    pub fn with_state(mut self, state: Map<String, Value>) -> Self {
        self.state = state;
        self
    }

    /// Sets one value.
    pub fn set(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.state.insert(key.into(), value.into());
        self
    }

    /// Sets an artifact's text.
    pub fn artifact(mut self, name: impl Into<String>, text: impl Into<String>) -> Self {
        self.artifacts.insert(name.into(), text.into());
        self
    }
}

/// One placeholder found in instructions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Placeholder {
    /// `{key}` or `{key?}`.
    State {
        /// The key, with any `app:` or `user:` prefix.
        key: String,
        /// Written with `?`: empty when missing instead of an error.
        optional: bool,
    },
    /// `{artifact.name}` or `{artifact.name?}`.
    Artifact {
        /// The artifact's name.
        name: String,
        /// Written with `?`: empty when missing instead of an error.
        optional: bool,
    },
}

fn valid_key(key: &str) -> bool {
    let name = match key.split_once(':') {
        Some((prefix, rest))
            if !prefix.is_empty()
                && prefix
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_') =>
        {
            rest
        }
        _ => key,
    };
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn valid_artifact(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':' | '/'))
}

fn classify(inner: &str) -> Option<Placeholder> {
    let inner = inner.trim();
    let (inner, optional) = match inner.strip_suffix('?') {
        Some(rest) => (rest, true),
        None => (inner, false),
    };
    if let Some(name) = inner.strip_prefix("artifact.") {
        return valid_artifact(name).then(|| Placeholder::Artifact {
            name: name.into(),
            optional,
        });
    }
    let key = inner.strip_prefix("state.").unwrap_or(inner);
    valid_key(key).then(|| Placeholder::State {
        key: key.into(),
        optional,
    })
}

/// The pieces of `template`: text, or a placeholder (with the text it replaces).
fn pieces(template: &str) -> Vec<(&str, Option<Placeholder>)> {
    let mut out = vec![];
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        // `{{ ... }}` is literal
        if rest[open..].starts_with("{{") {
            let end = rest[open..].find("}}").map_or(rest.len(), |e| open + e + 2);
            out.push((&rest[..end], None));
            rest = &rest[end..];
            continue;
        }
        let Some(close) = rest[open + 1..].find(['{', '}']).map(|c| open + 1 + c) else {
            break;
        };
        if rest.as_bytes()[close] == b'{' {
            out.push((&rest[..close], None));
            rest = &rest[close..];
            continue;
        }
        out.push((&rest[..open], None));
        let whole = &rest[open..=close];
        out.push((whole, classify(&rest[open + 1..close])));
        rest = &rest[close + 1..];
    }
    out.push((rest, None));
    out
}

/// The placeholders in `template`, in order.
pub fn placeholders(template: &str) -> Vec<Placeholder> {
    pieces(template)
        .into_iter()
        .filter_map(|(_, p)| p)
        .collect()
}

/// Fills in the placeholders of `template`. Fails with the name of a required value that is missing.
///
/// ```
/// use ruxiq_agent::{InstructionVars, render_instructions};
///
/// let vars = InstructionVars::new().set("user:name", "Ada").artifact("policy.md", "Refunds within 30 days.");
/// let text = render_instructions(
///     "Help {user:name}. Policy: {artifact.policy.md} Mood: {mood?}. Reply as {\"ok\": true}.",
///     &vars,
/// )?;
/// assert_eq!(text, "Help Ada. Policy: Refunds within 30 days. Mood: . Reply as {\"ok\": true}.");
/// assert!(render_instructions("Hi {name}", &InstructionVars::new()).is_err());
/// # Ok::<(), String>(())
/// ```
pub fn render_instructions(template: &str, vars: &InstructionVars) -> Result<String, String> {
    let mut out = String::with_capacity(template.len());
    for (text, placeholder) in pieces(template) {
        match placeholder {
            None => out.push_str(text),
            Some(Placeholder::State { key, optional }) => match vars.state.get(&key) {
                Some(Value::String(s)) => out.push_str(s),
                Some(Value::Null) | None if optional => {}
                Some(v) => out.push_str(&v.to_string()),
                None => {
                    return Err(format!(
                        "the instructions need the state value `{key}`, which is not set (write `{{{key}?}}` if it may be missing)"
                    ));
                }
            },
            Some(Placeholder::Artifact { name, optional }) => match vars.artifacts.get(&name) {
                Some(t) => out.push_str(t),
                None if optional => {}
                None => {
                    return Err(format!(
                        "the instructions need the artifact `{name}`, which does not exist"
                    ));
                }
            },
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_names_are_placeholders() {
        let vars = InstructionVars::new().set("n", 3).set("o", json!({"a": 1}));
        for (t, want) in [
            ("{n} and {state.n}", "3 and 3"),
            ("{o}", "{\"a\":1}"),
            ("{{n}} stays", "{{n}} stays"),
            ("{ not a name } {1x} {}", "{ not a name } {1x} {}"),
            ("nested {a {n}} x", "nested {a 3} x"),
            ("unclosed {n", "unclosed {n"),
            ("}{n}{", "}3{"),
        ] {
            assert_eq!(render_instructions(t, &vars).unwrap(), want, "{t}");
        }
        assert_eq!(
            placeholders("{a} {artifact.b?} {{c}}"),
            [
                Placeholder::State {
                    key: "a".into(),
                    optional: false
                },
                Placeholder::Artifact {
                    name: "b".into(),
                    optional: true
                },
            ]
        );
    }

    #[test]
    fn values_are_not_read_again() {
        let vars = InstructionVars::new()
            .set("q", "{secret}")
            .set("secret", "x");
        assert_eq!(render_instructions("{q}", &vars).unwrap(), "{secret}");
    }
}
