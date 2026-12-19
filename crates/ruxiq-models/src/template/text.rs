use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::str::FromStr;

use serde_json::{Map, Value};

use super::TemplateError;

/// Values for rendering a template: a JSON object keyed by variable name.
///
/// Placeholders with dots (`{user.name}`) first look for a key that is literally `"user.name"`, then walk into
/// nested objects (and arrays, for numeric segments such as `{items.0}`). String values are inserted as they
/// are; every other JSON value is inserted as compact JSON.
///
/// Build it with [`Vars::new`] + [`Vars::set`], from a JSON object ([`Vars::from_json`]), from a
/// `BTreeMap<String, String>` / `HashMap<String, String>`, or by collecting `(name, value)` pairs.
///
/// ```
/// use std::collections::BTreeMap;
/// use ruxiq_models::template::Vars;
///
/// let a = Vars::new().set("name", "Ada").set("age", 36);
/// let b = Vars::from_json(serde_json::json!({"name": "Ada", "age": 36}))?;
/// assert_eq!(a, b);
///
/// let map = BTreeMap::from([("name".to_string(), "Ada".to_string())]);
/// assert_eq!(Vars::from(map).get("name"), Some(&serde_json::json!("Ada")));
/// # Ok::<(), ruxiq_models::template::TemplateError>(())
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Vars(Map<String, Value>);

impl Vars {
    /// No variables.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `name` to `value` (builder style); a later `set` of the same name wins.
    ///
    /// ```
    /// use ruxiq_models::template::Vars;
    /// let vars = Vars::new().set("topic", "rust").set("n", 3);
    /// assert_eq!(vars.len(), 2);
    /// ```
    pub fn set(mut self, name: impl Into<String>, value: impl Into<Value>) -> Self {
        self.insert(name, value);
        self
    }

    /// Sets `name` to `value` in place, returning the previous value.
    ///
    /// ```
    /// use ruxiq_models::template::Vars;
    /// let mut vars = Vars::new();
    /// assert!(vars.insert("a", 1).is_none());
    /// ```
    pub fn insert(&mut self, name: impl Into<String>, value: impl Into<Value>) -> Option<Value> {
        self.0.insert(name.into(), value.into())
    }

    /// Uses a JSON object as the variables; anything else is [`TemplateError::NotAnObject`].
    ///
    /// ```
    /// use ruxiq_models::template::Vars;
    /// assert!(Vars::from_json(serde_json::json!({"a": 1})).is_ok());
    /// assert!(Vars::from_json(serde_json::json!([1, 2])).is_err());
    /// ```
    pub fn from_json(value: Value) -> Result<Self, TemplateError> {
        match value {
            Value::Object(map) => Ok(Self(map)),
            _ => Err(TemplateError::NotAnObject),
        }
    }

    /// Looks a (possibly dotted) variable name up, as a placeholder would.
    ///
    /// ```
    /// use ruxiq_models::template::Vars;
    /// let vars = Vars::from_json(serde_json::json!({"user": {"tags": ["a", "b"]}}))?;
    /// assert_eq!(vars.get("user.tags.1"), Some(&serde_json::json!("b")));
    /// assert_eq!(vars.get("user.missing"), None);
    /// # Ok::<(), ruxiq_models::template::TemplateError>(())
    /// ```
    pub fn get(&self, name: &str) -> Option<&Value> {
        if let Some(value) = self.0.get(name) {
            return Some(value);
        }
        let (root, rest) = name.split_once('.')?;
        lookup_path(self.0.get(root)?, rest)
    }

    /// Top-level variable names.
    ///
    /// ```
    /// use ruxiq_models::template::Vars;
    /// assert_eq!(Vars::new().set("a", 1).keys().collect::<Vec<_>>(), ["a"]);
    /// ```
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.0.keys().map(String::as_str)
    }

    /// Number of top-level variables.
    ///
    /// ```
    /// use ruxiq_models::template::Vars;
    /// assert_eq!(Vars::new().len(), 0);
    /// ```
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// `true` when there are no variables.
    ///
    /// ```
    /// use ruxiq_models::template::Vars;
    /// assert!(Vars::new().is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The variables as a JSON object.
    ///
    /// ```
    /// use ruxiq_models::template::Vars;
    /// assert_eq!(Vars::new().set("a", 1).as_json()["a"], 1);
    /// ```
    pub fn as_json(&self) -> &Map<String, Value> {
        &self.0
    }
}

impl From<Map<String, Value>> for Vars {
    fn from(map: Map<String, Value>) -> Self {
        Self(map)
    }
}

impl TryFrom<Value> for Vars {
    type Error = TemplateError;

    fn try_from(value: Value) -> Result<Self, TemplateError> {
        Self::from_json(value)
    }
}

impl From<BTreeMap<String, String>> for Vars {
    fn from(map: BTreeMap<String, String>) -> Self {
        map.into_iter().collect()
    }
}

impl From<HashMap<String, String>> for Vars {
    fn from(map: HashMap<String, String>) -> Self {
        map.into_iter().collect()
    }
}

impl<K: Into<String>, V: Into<Value>> FromIterator<(K, V)> for Vars {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        Self(
            iter.into_iter()
                .map(|(k, v)| (k.into(), v.into()))
                .collect(),
        )
    }
}

impl<K: Into<String>, V: Into<Value>> Extend<(K, V)> for Vars {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, iter: I) {
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}

/// Walks `path` (dot separated) into `value`: object keys, or array indexes for numeric segments.
pub(crate) fn lookup_path<'a>(value: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(value, |cur, seg| match cur {
        Value::Object(map) => map.get(seg),
        Value::Array(items) => items.get(seg.parse::<usize>().ok()?),
        _ => None,
    })
}

/// The text a value renders as: strings verbatim, everything else as compact JSON.
pub(crate) fn value_text(value: &Value) -> Cow<'_, str> {
    match value {
        Value::String(s) => Cow::Borrowed(s),
        other => Cow::Owned(other.to_string()),
    }
}

/// Top-level keys of `vars` that none of `names` refers to (sorted).
pub(crate) fn unused_keys<'a>(
    vars: &Vars,
    names: impl Iterator<Item = &'a str> + Clone,
) -> Vec<String> {
    let mut unused: Vec<String> = vars
        .keys()
        .filter(|key| {
            !names.clone().any(|name| {
                name == *key || (name.starts_with(key) && name[key.len()..].starts_with('.'))
            })
        })
        .map(str::to_owned)
        .collect();
    unused.sort();
    unused
}

#[derive(Debug, Clone, PartialEq)]
enum Segment {
    Text(String),
    Var(String),
}

/// A string with `{name}` placeholders, parsed once and rendered many times.
///
/// * `{name}` is replaced by the variable `name`; names are `[A-Za-z_][A-Za-z0-9_.]*` with no empty
///   dot-segments, and dots read nested JSON (`{user.name}`, `{items.0}`).
/// * `{{` and `}}` are literal braces.
/// * Values are inserted verbatim and never parsed again: a value containing `{x}` stays `{x}`.
/// * A missing variable is [`TemplateError::Missing`]; extra variables are ignored unless the template is
///   [`strict`](PromptTemplate::strict).
///
/// ```
/// use ruxiq_models::template::{PromptTemplate, Vars};
///
/// let t = PromptTemplate::new("Translate {{exactly}}: {text}")?;
/// assert_eq!(t.variables(), ["text"]);
/// let out = t.render(&Vars::new().set("text", "{not a placeholder}"))?;
/// assert_eq!(out, "Translate {exactly}: {not a placeholder}");
/// # Ok::<(), ruxiq_models::template::TemplateError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PromptTemplate {
    segments: Vec<Segment>,
    variables: Vec<String>,
    strict: bool,
}

impl PromptTemplate {
    /// Parses `text`. Fails on an unclosed `{`, a lone `}` or an invalid placeholder name.
    ///
    /// ```
    /// use ruxiq_models::template::PromptTemplate;
    /// assert!(PromptTemplate::new("Hi {name}").is_ok());
    /// assert!(PromptTemplate::new("Hi {}").is_err());
    /// assert!(PromptTemplate::new("Hi }").is_err());
    /// ```
    pub fn new(text: &str) -> Result<Self, TemplateError> {
        Ok(Self::from_segments(parse(text)?))
    }

    fn from_segments(raw: Vec<Segment>) -> Self {
        // merge adjacent text (partials turn variables into text)
        let mut segments: Vec<Segment> = Vec::with_capacity(raw.len());
        for seg in raw {
            match (segments.last_mut(), seg) {
                (Some(Segment::Text(prev)), Segment::Text(t)) => prev.push_str(&t),
                (_, Segment::Text(t)) if t.is_empty() => {}
                (_, seg) => segments.push(seg),
            }
        }
        let mut variables: Vec<String> = Vec::new();
        for seg in &segments {
            if let Segment::Var(name) = seg
                && !variables.contains(name)
            {
                variables.push(name.clone());
            }
        }
        Self {
            segments,
            variables,
            strict: false,
        }
    }

    /// Variable names in order of first appearance (each once).
    ///
    /// ```
    /// use ruxiq_models::template::PromptTemplate;
    /// let t = PromptTemplate::new("{b} {a} {b}")?;
    /// assert_eq!(t.variables(), ["b", "a"]);
    /// # Ok::<(), ruxiq_models::template::TemplateError>(())
    /// ```
    pub fn variables(&self) -> &[String] {
        &self.variables
    }

    /// Makes rendering fail with [`TemplateError::Unused`] when `vars` holds variables the template does not use.
    ///
    /// ```
    /// use ruxiq_models::template::{PromptTemplate, TemplateError, Vars};
    /// let t = PromptTemplate::new("Hi {name}")?.strict();
    /// let err = t.render(&Vars::new().set("name", "Ada").set("typo", 1)).unwrap_err();
    /// assert!(matches!(err, TemplateError::Unused(names) if names == ["typo"]));
    /// # Ok::<(), TemplateError>(())
    /// ```
    pub fn strict(mut self) -> Self {
        self.strict = true;
        self
    }

    /// Returns a copy with `name` filled in by `value`. Placeholders below it (`{name.field}`) are filled from
    /// inside `value`. Fails with [`TemplateError::Unused`] if the template has no such variable, and with
    /// [`TemplateError::Missing`] if a nested placeholder is not found in `value`.
    ///
    /// ```
    /// use ruxiq_models::template::{PromptTemplate, Vars};
    /// let t = PromptTemplate::new("[{lang}] {text}")?.partial("lang", "fr")?;
    /// assert_eq!(t.variables(), ["text"]);
    /// assert_eq!(t.render(&Vars::new().set("text", "bonjour"))?, "[fr] bonjour");
    /// # Ok::<(), ruxiq_models::template::TemplateError>(())
    /// ```
    pub fn partial(&self, name: &str, value: impl Into<Value>) -> Result<Self, TemplateError> {
        let value = value.into();
        let mut used = false;
        let mut segments = Vec::with_capacity(self.segments.len());
        for seg in &self.segments {
            let filled = match seg {
                Segment::Var(var) if var == name => Some(value_text(&value).into_owned()),
                Segment::Var(var) => match var.strip_prefix(name).and_then(|r| r.strip_prefix('.'))
                {
                    Some(rest) => Some(
                        lookup_path(&value, rest)
                            .map(|v| value_text(v).into_owned())
                            .ok_or_else(|| TemplateError::Missing(var.clone()))?,
                    ),
                    None => None,
                },
                Segment::Text(_) => None,
            };
            match filled {
                Some(text) => {
                    used = true;
                    segments.push(Segment::Text(text));
                }
                None => segments.push(seg.clone()),
            }
        }
        if !used {
            return Err(TemplateError::Unused(vec![name.to_owned()]));
        }
        let mut out = Self::from_segments(segments);
        out.strict = self.strict;
        Ok(out)
    }

    /// Renders the template with `vars`.
    ///
    /// ```
    /// use ruxiq_models::template::{PromptTemplate, TemplateError, Vars};
    /// let t = PromptTemplate::new("{greeting}, {name}!")?;
    /// let vars = Vars::new().set("greeting", "Hello").set("name", "Ada");
    /// assert_eq!(t.render(&vars)?, "Hello, Ada!");
    /// assert!(matches!(t.render(&Vars::new()), Err(TemplateError::Missing(n)) if n == "greeting"));
    /// # Ok::<(), TemplateError>(())
    /// ```
    pub fn render(&self, vars: &Vars) -> Result<String, TemplateError> {
        let out = self.render_lenient(vars)?;
        if self.strict {
            let unused = unused_keys(vars, self.variables.iter().map(String::as_str));
            if !unused.is_empty() {
                return Err(TemplateError::Unused(unused));
            }
        }
        Ok(out)
    }

    /// Renders without the strict check (used when several templates share one set of variables).
    pub(crate) fn render_lenient(&self, vars: &Vars) -> Result<String, TemplateError> {
        let mut out = String::new();
        for seg in &self.segments {
            match seg {
                Segment::Text(t) => out.push_str(t),
                Segment::Var(name) => {
                    let value = vars
                        .get(name)
                        .ok_or_else(|| TemplateError::Missing(name.clone()))?;
                    out.push_str(&value_text(value));
                }
            }
        }
        Ok(out)
    }
}

impl FromStr for PromptTemplate {
    type Err = TemplateError;

    fn from_str(s: &str) -> Result<Self, TemplateError> {
        Self::new(s)
    }
}

/// Writes the template source back out (literal braces doubled).
impl fmt::Display for PromptTemplate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for seg in &self.segments {
            match seg {
                Segment::Text(t) => f.write_str(&t.replace('{', "{{").replace('}', "}}"))?,
                Segment::Var(name) => write!(f, "{{{name}}}")?,
            }
        }
        Ok(())
    }
}

fn valid_name(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        && name.split('.').all(|seg| !seg.is_empty())
}

fn parse(src: &str) -> Result<Vec<Segment>, TemplateError> {
    let bytes = src.as_bytes();
    let mut segments = Vec::new();
    let mut text = String::new();
    let mut i = 0;
    while i < src.len() {
        let rest = &src[i..];
        let Some(off) = rest.find(['{', '}']) else {
            text.push_str(rest);
            break;
        };
        text.push_str(&rest[..off]);
        let pos = i + off;
        let doubled = bytes.get(pos + 1) == Some(&bytes[pos]);
        if doubled {
            text.push(bytes[pos] as char);
            i = pos + 2;
        } else if bytes[pos] == b'}' {
            return Err(TemplateError::UnmatchedBrace { position: pos });
        } else {
            let close = src[pos + 1..]
                .find('}')
                .ok_or(TemplateError::UnclosedBrace { position: pos })?;
            let name = &src[pos + 1..pos + 1 + close];
            if !valid_name(name) {
                return Err(TemplateError::InvalidName {
                    name: name.to_owned(),
                    position: pos,
                });
            }
            segments.push(Segment::Text(std::mem::take(&mut text)));
            segments.push(Segment::Var(name.to_owned()));
            i = pos + close + 2;
        }
    }
    segments.push(Segment::Text(text));
    Ok(segments)
}
