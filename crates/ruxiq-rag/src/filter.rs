use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model::Metadata;

/// Metadata predicate applied during search. Keys may be dotted paths
/// (`"author.name"`); comparing against an array field matches any element.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Filter {
    /// `key` equals the value.
    Eq(String, Value),
    /// `key` does not equal the value.
    Ne(String, Value),
    /// `key` is one of the values.
    In(String, Vec<Value>),
    /// `key` is greater than the number.
    Gt(String, f64),
    /// `key` is at least the number.
    Gte(String, f64),
    /// `key` is less than the number.
    Lt(String, f64),
    /// `key` is at most the number.
    Lte(String, f64),
    /// `key` is present.
    Exists(String),
    /// Every filter holds.
    And(Vec<Filter>),
    /// At least one filter holds.
    Or(Vec<Filter>),
    /// The filter does not hold.
    Not(Box<Filter>),
}

impl Filter {
    /// `key` equals `value`.
    pub fn eq(key: impl Into<String>, value: impl Into<Value>) -> Self {
        Filter::Eq(key.into(), value.into())
    }

    /// Both this and `other`.
    pub fn and(self, other: Filter) -> Self {
        match self {
            Filter::And(mut v) => {
                v.push(other);
                Filter::And(v)
            }
            f => Filter::And(vec![f, other]),
        }
    }

    /// This or `other`.
    pub fn or(self, other: Filter) -> Self {
        match self {
            Filter::Or(mut v) => {
                v.push(other);
                Filter::Or(v)
            }
            f => Filter::Or(vec![f, other]),
        }
    }

    /// Whether `metadata` passes.
    pub fn matches(&self, metadata: &Metadata) -> bool {
        match self {
            Filter::Eq(k, v) => lookup(metadata, k).is_some_and(|f| value_matches(f, v)),
            Filter::Ne(k, v) => !lookup(metadata, k).is_some_and(|f| value_matches(f, v)),
            Filter::In(k, vs) => {
                lookup(metadata, k).is_some_and(|f| vs.iter().any(|v| value_matches(f, v)))
            }
            Filter::Gt(k, n) => number(metadata, k).is_some_and(|x| x > *n),
            Filter::Gte(k, n) => number(metadata, k).is_some_and(|x| x >= *n),
            Filter::Lt(k, n) => number(metadata, k).is_some_and(|x| x < *n),
            Filter::Lte(k, n) => number(metadata, k).is_some_and(|x| x <= *n),
            Filter::Exists(k) => lookup(metadata, k).is_some_and(|v| !v.is_null()),
            Filter::And(fs) => fs.iter().all(|f| f.matches(metadata)),
            Filter::Or(fs) => fs.iter().any(|f| f.matches(metadata)),
            Filter::Not(f) => !f.matches(metadata),
        }
    }
}

fn lookup<'a>(metadata: &'a Metadata, path: &str) -> Option<&'a Value> {
    let mut parts = path.split('.');
    let mut current = metadata.get(parts.next()?)?;
    for part in parts {
        current = current.as_object()?.get(part)?;
    }
    Some(current)
}

fn value_matches(field: &Value, expected: &Value) -> bool {
    match field {
        Value::Array(items) => items.iter().any(|i| i == expected),
        other => other == expected,
    }
}

fn number(metadata: &Metadata, key: &str) -> Option<f64> {
    lookup(metadata, key)?.as_f64()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn meta() -> Metadata {
        json!({ "lang": "en", "year": 2024, "tags": ["a", "b"], "author": { "name": "x" } })
            .as_object()
            .unwrap()
            .clone()
    }

    #[test]
    fn equality_nested_and_array_membership() {
        let m = meta();
        assert!(Filter::eq("lang", "en").matches(&m));
        assert!(!Filter::eq("lang", "fr").matches(&m));
        assert!(Filter::eq("author.name", "x").matches(&m));
        assert!(Filter::eq("tags", "b").matches(&m));
        assert!(!Filter::eq("missing", "b").matches(&m));
    }

    #[test]
    fn ne_matches_missing_fields() {
        assert!(Filter::Ne("missing".into(), json!(1)).matches(&meta()));
        assert!(!Filter::Ne("lang".into(), json!("en")).matches(&meta()));
    }

    #[test]
    fn ranges_and_membership() {
        let m = meta();
        assert!(Filter::Gte("year".into(), 2024.0).matches(&m));
        assert!(!Filter::Gt("year".into(), 2024.0).matches(&m));
        assert!(!Filter::Lt("lang".into(), 5.0).matches(&m));
        assert!(Filter::In("lang".into(), vec![json!("fr"), json!("en")]).matches(&m));
    }

    #[test]
    fn combinators() {
        let m = meta();
        let f = Filter::eq("lang", "en").and(Filter::Exists("year".into()));
        assert!(f.matches(&m));
        assert!(
            Filter::eq("lang", "fr")
                .or(Filter::eq("year", 2024))
                .matches(&m)
        );
        assert!(Filter::Not(Box::new(Filter::eq("lang", "fr"))).matches(&m));
    }
}
