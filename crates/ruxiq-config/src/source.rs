use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Map, Value};
use tokio::sync::watch;

use crate::error::{ConfigError, Result};

/// A configuration text format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// TOML.
    Toml,
    /// YAML.
    Yaml,
    /// JSON.
    Json,
}

impl Format {
    /// The format a file's extension names.
    pub fn from_path(path: &Path) -> Option<Self> {
        match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
            "toml" => Some(Format::Toml),
            "yaml" | "yml" => Some(Format::Yaml),
            "json" => Some(Format::Json),
            _ => None,
        }
    }
}

/// Replaces `${NAME}` and `${NAME:-default}` with environment values. `$${` writes a literal `${`.
/// Whole-line comments (`# ...`) are left alone, so documentation can mention the syntax.
pub fn substitute_env(text: &str, lookup: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        if line.trim_start().starts_with('#') {
            out.push_str(line);
        } else {
            out.push_str(&substitute_line(line, lookup)?);
        }
    }
    Ok(out)
}

fn substitute_line(text: &str, lookup: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find("${") {
        // an escaped `$${`
        if i > 0 && rest.as_bytes()[i - 1] == b'$' {
            out.push_str(&rest[..i - 1]);
            out.push_str("${");
            rest = &rest[i + 2..];
            continue;
        }
        out.push_str(&rest[..i]);
        let after = &rest[i + 2..];
        let Some(end) = after.find('}') else {
            // not a placeholder, leave it alone
            out.push_str("${");
            rest = after;
            continue;
        };
        let inner = &after[..end];
        let (name, default) = match inner.split_once(":-") {
            Some((n, d)) => (n, Some(d)),
            None => (inner, None),
        };
        match (lookup(name.trim()), default) {
            (Some(v), _) => out.push_str(&v),
            (None, Some(d)) => out.push_str(d),
            (None, None) => return Err(ConfigError::MissingEnv(name.trim().to_string())),
        }
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// Parses text into a JSON value, then substitutes environment variables inside its string values.
///
/// Substitution happens after parsing, so a value (a password with a quote, a backslash or a newline in it) can never
/// change the file's structure, and a parse error never shows a secret: it can only quote the `${NAME}` placeholder.
pub fn parse(
    text: &str,
    format: Format,
    name: &str,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Value> {
    let parse_err = |m: String| ConfigError::Parse {
        source_name: name.to_string(),
        message: m,
    };
    let mut v: Value = match format {
        Format::Json => serde_json::from_str(text).map_err(|e| parse_err(e.to_string()))?,
        Format::Toml => toml::from_str(text).map_err(|e| parse_err(e.to_string()))?,
        Format::Yaml => serde_yaml_ng::from_str(text).map_err(|e| parse_err(e.to_string()))?,
    };
    if !v.is_object() && !v.is_null() {
        return Err(parse_err("the top level must be a table/object".into()));
    }
    substitute_values(&mut v, env)?;
    Ok(if v.is_null() {
        Value::Object(Map::new())
    } else {
        v
    })
}

/// Fills in `${NAME}` placeholders in every string value (not in keys).
fn substitute_values(v: &mut Value, env: &dyn Fn(&str) -> Option<String>) -> Result<()> {
    match v {
        Value::String(s) if s.contains("${") => *s = substitute_line(s, env)?,
        Value::Array(items) => {
            for item in items {
                substitute_values(item, env)?;
            }
        }
        Value::Object(map) => {
            for item in map.values_mut() {
                substitute_values(item, env)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Merges `over` into `base`: tables merge key by key, everything else (including lists) is replaced.
pub fn merge(base: &mut Value, over: Value) {
    match (base, over) {
        (Value::Object(b), Value::Object(o)) => {
            for (k, v) in o {
                match b.get_mut(&k) {
                    Some(existing) => merge(existing, v),
                    None => {
                        b.insert(k, v);
                    }
                }
            }
        }
        (b, o) => *b = o,
    }
}

/// Somewhere settings come from. Later sources win over earlier ones.
#[async_trait]
pub trait ConfigSource: Send + Sync {
    /// Names the source in errors.
    fn name(&self) -> String;
    /// Reads the settings.
    async fn load(&self) -> Result<Value>;
}

/// A TOML, YAML or JSON file (by extension), with `${VAR}` substitution.
pub struct FileSource {
    path: PathBuf,
    optional: bool,
}

impl FileSource {
    /// The file at `path`; it must exist.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            optional: false,
        }
    }

    /// A missing file is not an error (for local overrides).
    pub fn optional(mut self) -> Self {
        self.optional = true;
        self
    }
}

#[async_trait]
impl ConfigSource for FileSource {
    fn name(&self) -> String {
        self.path.display().to_string()
    }

    async fn load(&self) -> Result<Value> {
        let text = match tokio::fs::read_to_string(&self.path).await {
            Ok(t) => t,
            Err(e) if self.optional && e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Value::Object(Map::new()));
            }
            Err(e) => {
                return Err(ConfigError::Io {
                    path: self.name(),
                    message: e.to_string(),
                });
            }
        };
        let format = Format::from_path(&self.path).ok_or_else(|| ConfigError::Parse {
            source_name: self.name(),
            message: "unknown file type; use .toml, .yaml, .yml or .json".into(),
        })?;
        parse(&text, format, &self.name(), &|n| std::env::var(n).ok())
    }
}

type EnvLookup = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// Settings given as text in a known format (embedded defaults, tests, values fetched remotely).
pub struct StringSource {
    text: String,
    format: Format,
    name: String,
    env: EnvLookup,
}

impl StringSource {
    /// Settings in `text`, with `${VAR}` substitution.
    pub fn new(text: impl Into<String>, format: Format) -> Self {
        Self {
            text: text.into(),
            format,
            name: "inline".into(),
            env: Arc::new(|n| std::env::var(n).ok()),
        }
    }

    /// Looks up `${VAR}` here instead of in the process environment.
    pub fn with_env(mut self, f: impl Fn(&str) -> Option<String> + Send + Sync + 'static) -> Self {
        self.env = Arc::new(f);
        self
    }
}

#[async_trait]
impl ConfigSource for StringSource {
    fn name(&self) -> String {
        self.name.clone()
    }

    async fn load(&self) -> Result<Value> {
        parse(&self.text, self.format, &self.name, self.env.as_ref())
    }
}

/// Overrides from environment variables: `PREFIX__A__B=value` sets `a.b`. Names are lower-cased, a
/// double underscore descends a level, and values are read as JSON when they parse (`4`, `true`,
/// `["a"]`) and as text otherwise.
pub struct EnvSource {
    prefix: String,
    vars: Option<Vec<(String, String)>>,
}

impl EnvSource {
    /// Variables starting with `PREFIX__`.
    pub fn prefix(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
            vars: None,
        }
    }

    /// Uses these pairs instead of the process environment (for tests).
    pub fn with_vars(mut self, vars: Vec<(String, String)>) -> Self {
        self.vars = Some(vars);
        self
    }
}

#[async_trait]
impl ConfigSource for EnvSource {
    fn name(&self) -> String {
        format!("environment ({}__*)", self.prefix)
    }

    async fn load(&self) -> Result<Value> {
        let vars: Vec<(String, String)> = self
            .vars
            .clone()
            .unwrap_or_else(|| std::env::vars().collect());
        let head = format!("{}__", self.prefix);
        let mut root = Value::Object(Map::new());
        let mut sorted: Vec<_> = vars
            .into_iter()
            .filter(|(k, _)| k.starts_with(&head))
            .collect();
        sorted.sort();
        for (k, v) in sorted {
            let path: Vec<String> = k[head.len()..]
                .split("__")
                .map(|s| s.to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect();
            if path.is_empty() {
                continue;
            }
            let value = serde_json::from_str(&v).unwrap_or(Value::String(v));
            let mut node = Value::Object(Map::new());
            let mut cur = &mut node;
            for (i, seg) in path.iter().enumerate() {
                let Value::Object(m) = cur else {
                    unreachable!()
                };
                cur = m.entry(seg.clone()).or_insert(if i + 1 == path.len() {
                    value.clone()
                } else {
                    Value::Object(Map::new())
                });
            }
            merge(&mut root, node);
        }
        Ok(root)
    }
}

/// Loads every source in order and merges them, later over earlier.
pub async fn load_all(sources: &[&dyn ConfigSource]) -> Result<Value> {
    let mut merged = Value::Object(Map::new());
    for s in sources {
        let v = s.load().await?;
        merge(&mut merged, v);
    }
    Ok(merged)
}

/// Settings that can change while the program runs. [`reload`](Self::reload) re-reads the sources and,
/// if the result differs, publishes it to everyone watching.
pub struct Reloadable {
    sources: Vec<Box<dyn ConfigSource>>,
    tx: watch::Sender<Value>,
}

impl Reloadable {
    /// Loads `sources`, merged in order.
    pub async fn new(sources: Vec<Box<dyn ConfigSource>>) -> Result<Self> {
        let refs: Vec<&dyn ConfigSource> = sources.iter().map(|b| b.as_ref()).collect();
        let first = load_all(&refs).await?;
        let (tx, _) = watch::channel(first);
        Ok(Self { sources, tx })
    }

    /// The settings as last loaded.
    pub fn current(&self) -> Value {
        self.tx.borrow().clone()
    }

    /// Receives the settings whenever they change.
    pub fn watch(&self) -> watch::Receiver<Value> {
        self.tx.subscribe()
    }

    /// Re-reads everything. A failure leaves the current settings in place and returns the error, so a bad
    /// edit cannot take a running system down. Returns whether the settings changed.
    pub async fn reload(&self) -> Result<bool> {
        let refs: Vec<&dyn ConfigSource> = self.sources.iter().map(|b| b.as_ref()).collect();
        let fresh = load_all(&refs).await?;
        Ok(self.tx.send_if_modified(|cur| {
            if *cur == fresh {
                false
            } else {
                *cur = fresh;
                true
            }
        }))
    }
}
