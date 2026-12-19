//! What a graph works on: the state, how updates are combined with it, and what nodes return.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::hash::{BuildHasher, Hash};
use std::sync::Arc;

use ruxiq_models::prompt::Message;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::graph::Next;

/// The state a graph reads and writes. Derive it with `#[derive(GraphState)]`; use [`JsonState`] when the fields are
/// only known at run time.
///
/// Implementors must guarantee:
/// - the state survives a round trip: `restore(to_value(state))` gives an equal state (checkpoints depend on it);
/// - `apply` is deterministic, and `apply` of a default update changes nothing;
/// - `exclusive` names every field the update replaces outright, so that two nodes replacing one field in the same
///   step are reported instead of one silently winning.
pub trait GraphState: Clone + Send + Sync + Serialize + 'static {
    /// A partial update: what nodes return and callers pass in.
    type Update: IntoCommand<Self>
        + Clone
        + Default
        + Send
        + Sync
        + Serialize
        + DeserializeOwned
        + 'static;

    /// Combines an update with the state, field by field. An error fails the run.
    fn apply(&mut self, update: Self::Update) -> Result<(), String>;

    /// The fields this update replaces rather than combines with.
    fn exclusive(&self, update: &Self::Update) -> Vec<String>;

    /// An update that overwrites every field with this state's values.
    fn into_update(self) -> Self::Update;

    /// Rebuilds a state saved with serde. `self` is the graph's initial state, for states that carry settings which are
    /// not part of their data.
    fn restore(&self, value: Value) -> Result<Self, String>;

    /// An empty update, to set fields on: `State::update().count(1)`.
    fn update() -> Self::Update {
        Self::Update::default()
    }
}

/// A state with a conversation in it, so the built-in model, tool and agent nodes can work on it. Derived when a field
/// is marked `#[graph(messages)]`.
pub trait HasMessages: GraphState {
    /// The conversation.
    fn messages(&self) -> &[Message];
    /// The update that adds `messages` to the conversation.
    fn add_messages(messages: Vec<Message>) -> Self::Update;
}

/// An update to a field with a reducer: combine with the value, or replace it.
///
/// As JSON a plain value is combined and `{"$overwrite": value}` replaces.
#[derive(Debug, Clone, PartialEq)]
pub enum Change<U, T = U> {
    /// Combine with the current value.
    Reduce(U),
    /// Replace the current value.
    Overwrite(T),
}

pub(crate) const OVERWRITE: &str = "$overwrite";

impl<U: Serialize, T: Serialize> Serialize for Change<U, T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        match self {
            Change::Reduce(v) => v.serialize(s),
            Change::Overwrite(v) => {
                let mut m = s.serialize_map(Some(1))?;
                m.serialize_entry(OVERWRITE, v)?;
                m.end()
            }
        }
    }
}

impl<'de, U: DeserializeOwned, T: DeserializeOwned> Deserialize<'de> for Change<U, T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        match Value::deserialize(d)? {
            Value::Object(mut m) if m.len() == 1 && m.contains_key(OVERWRITE) => {
                let v = m.remove(OVERWRITE).unwrap_or_default();
                serde_json::from_value(v)
                    .map(Change::Overwrite)
                    .map_err(D::Error::custom)
            }
            v => serde_json::from_value(v)
                .map(Change::Reduce)
                .map_err(D::Error::custom),
        }
    }
}

/// `#[reducer(append)]`: adds to the end. Implement it for your own collection to use it with the attribute.
pub trait Append {
    /// Adds `more` to the end.
    fn append(&mut self, more: Self);
}

impl<T> Append for Vec<T> {
    fn append(&mut self, more: Self) {
        self.extend(more);
    }
}

impl<T> Append for VecDeque<T> {
    fn append(&mut self, more: Self) {
        self.extend(more);
    }
}

impl Append for String {
    fn append(&mut self, more: Self) {
        self.push_str(&more);
    }
}

/// `#[reducer(merge)]`: adds or replaces entries. Implement it for your own collection to use it with the attribute.
pub trait Merge {
    /// Adds or replaces entries from `more`.
    fn merge(&mut self, more: Self);
}

impl<K: Ord, V> Merge for BTreeMap<K, V> {
    fn merge(&mut self, more: Self) {
        self.extend(more);
    }
}

impl<K: Eq + Hash, V, H: BuildHasher> Merge for HashMap<K, V, H> {
    fn merge(&mut self, more: Self) {
        self.extend(more);
    }
}

impl<T: Ord> Merge for BTreeSet<T> {
    fn merge(&mut self, more: Self) {
        self.extend(more);
    }
}

impl<T: Eq + Hash, H: BuildHasher> Merge for HashSet<T, H> {
    fn merge(&mut self, more: Self) {
        self.extend(more);
    }
}

impl Merge for Map<String, Value> {
    fn merge(&mut self, more: Self) {
        self.extend(more);
    }
}

/// Keeps the current value when the update is `None`.
impl<T> Merge for Option<T> {
    fn merge(&mut self, more: Self) {
        if more.is_some() {
            *self = more;
        }
    }
}

/// Objects merge key by key, nested objects included; anything else is replaced.
impl Merge for Value {
    fn merge(&mut self, more: Self) {
        match (self, more) {
            (Value::Object(a), Value::Object(b)) => {
                for (k, v) in b {
                    match a.get_mut(&k) {
                        Some(slot) => slot.merge(v),
                        None => {
                            a.insert(k, v);
                        }
                    }
                }
            }
            (slot, v) => *slot = v,
        }
    }
}

/// What a node returns: an update to the state, where to go next, or both.
///
/// Nodes normally return just an update (`Ok(State::update().count(1))`) or `Ok(())`; use a command to also choose
/// the next node: `Ok(Command::update(u).goto("review"))`.
#[derive(Clone)]
#[non_exhaustive]
pub struct Command<S: GraphState> {
    /// The update to the state.
    pub update: S::Update,
    /// Nodes to run next, **in addition to** the edges leaving this node.
    pub goto: Next,
}

impl<S: GraphState> Command<S> {
    /// No change, and no extra next nodes.
    pub fn new() -> Self {
        Self {
            update: S::Update::default(),
            goto: Next::end(),
        }
    }

    /// This update, and no extra next nodes.
    pub fn update(update: S::Update) -> Self {
        Self {
            update,
            goto: Next::end(),
        }
    }

    /// Also runs these nodes next.
    pub fn goto(mut self, next: impl Into<Next>) -> Self {
        self.goto = next.into();
        self
    }
}

impl<S: GraphState> Default for Command<S> {
    fn default() -> Self {
        Self::new()
    }
}

/// Anything a node may return: an update, a [`Command`], or `()` for no change.
pub trait IntoCommand<S: GraphState> {
    /// Converts to a command.
    fn into_command(self) -> Command<S>;
}

impl<S: GraphState> IntoCommand<S> for Command<S> {
    fn into_command(self) -> Command<S> {
        self
    }
}

impl<S: GraphState> IntoCommand<S> for () {
    fn into_command(self) -> Command<S> {
        Command::new()
    }
}

// ------------------------------------------------------------------ state known at run time

type ReduceFn = Arc<dyn Fn(Value, Value) -> Result<Value, String> + Send + Sync>;

/// How one field of a [`JsonState`] combines updates.
#[derive(Clone, Default)]
#[non_exhaustive]
pub enum Reducer {
    /// The update replaces the value.
    #[default]
    Replace,
    /// Arrays get the update's items (a single value counts as one item); strings are joined.
    Append,
    /// Objects merge key by key, nested objects included.
    Merge,
    /// Numbers are added.
    Add,
    /// `(current, update) -> new`; an error fails the run.
    Custom(ReduceFn),
}

impl Reducer {
    /// A reducer of your own.
    pub fn custom(
        f: impl Fn(Value, Value) -> Result<Value, String> + Send + Sync + 'static,
    ) -> Self {
        Reducer::Custom(Arc::new(f))
    }

    fn reduce(&self, current: Value, update: Value) -> Result<Value, String> {
        match self {
            Reducer::Replace => Ok(update),
            Reducer::Append => match (current, update) {
                (Value::Null, v @ Value::Array(_)) => Ok(v),
                (Value::Null, v) => Ok(Value::Array(vec![v])),
                (Value::Array(mut a), Value::Array(b)) => {
                    a.extend(b);
                    Ok(Value::Array(a))
                }
                (Value::Array(mut a), v) => {
                    a.push(v);
                    Ok(Value::Array(a))
                }
                (Value::String(a), Value::String(b)) => Ok(Value::String(a + &b)),
                (c, _) => Err(format!("cannot append to {c}")),
            },
            Reducer::Merge => match (current, update) {
                (Value::Null, v @ Value::Object(_)) => Ok(v),
                (mut c @ Value::Object(_), v @ Value::Object(_)) => {
                    c.merge(v);
                    Ok(c)
                }
                (_, v) => Err(format!("cannot merge {v}: both sides must be objects")),
            },
            Reducer::Add => match (&current, &update) {
                (Value::Null, Value::Number(_)) => Ok(update),
                (Value::Number(a), Value::Number(b)) => match (a.as_i64(), b.as_i64()) {
                    (Some(x), Some(y)) => x
                        .checked_add(y)
                        .map(Value::from)
                        .ok_or_else(|| format!("{x} + {y} is too large")),
                    _ => Ok(Value::from(
                        a.as_f64().unwrap_or_default() + b.as_f64().unwrap_or_default(),
                    )),
                },
                _ => Err(format!(
                    "cannot add {update} to {current}: both must be numbers"
                )),
            },
            Reducer::Custom(f) => f(current, update),
        }
    }
}

impl fmt::Debug for Reducer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Reducer::Replace => "Replace",
            Reducer::Append => "Append",
            Reducer::Merge => "Merge",
            Reducer::Add => "Add",
            Reducer::Custom(_) => "Custom",
        })
    }
}

/// A state whose fields are decided at run time, as a JSON object with a [`Reducer`] per field. Graphs from
/// configuration files use it. Fields without a declared reducer are replaced.
///
/// ```
/// # use ruxiq_graph::{JsonState, Reducer, StateGraph};
/// let start = JsonState::new().field("log", Reducer::Append).value("topic", "rust");
/// let graph = StateGraph::starting_with("notes", start);
/// ```
#[derive(Debug, Clone, Default)]
pub struct JsonState {
    values: Map<String, Value>,
    reducers: Arc<BTreeMap<String, Reducer>>,
}

impl JsonState {
    /// No fields and no reducers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets how updates to `name` are combined.
    pub fn field(mut self, name: impl Into<String>, reducer: Reducer) -> Self {
        Arc::make_mut(&mut self.reducers).insert(name.into(), reducer);
        self
    }

    /// Sets the starting value of `name`.
    pub fn value(mut self, name: impl Into<String>, value: impl Into<Value>) -> Self {
        self.values.insert(name.into(), value.into());
        self
    }

    /// The value of a field, or `Null`.
    pub fn get(&self, name: &str) -> &Value {
        self.values.get(name).unwrap_or(&Value::Null)
    }

    /// Every field.
    pub fn values(&self) -> &Map<String, Value> {
        &self.values
    }
}

impl PartialEq for JsonState {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}

impl Serialize for JsonState {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.values.serialize(s)
    }
}

/// An update to a [`JsonState`]: the fields to change. `{"$overwrite": value}` replaces a field that has a reducer.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct JsonUpdate(pub Map<String, Value>);

impl JsonUpdate {
    /// Sets a field (combined by its reducer).
    pub fn set(mut self, name: impl Into<String>, value: impl Into<Value>) -> Self {
        self.0.insert(name.into(), value.into());
        self
    }

    /// Replaces a field, even one with a reducer.
    pub fn overwrite(self, name: impl Into<String>, value: impl Into<Value>) -> Self {
        let mut m = Map::new();
        m.insert(OVERWRITE.into(), value.into());
        self.set(name, Value::Object(m))
    }
}

pub(crate) fn overwritten(v: &Value) -> Option<&Value> {
    v.as_object()
        .filter(|m| m.len() == 1)
        .and_then(|m| m.get(OVERWRITE))
}

impl GraphState for JsonState {
    type Update = JsonUpdate;

    fn apply(&mut self, update: JsonUpdate) -> Result<(), String> {
        for (name, v) in update.0 {
            let new = match overwritten(&v) {
                Some(v) => v.clone(),
                None => {
                    let current = self.values.get(&name).cloned().unwrap_or_default();
                    self.reducers
                        .get(&name)
                        .unwrap_or(&Reducer::Replace)
                        .reduce(current, v)
                        .map_err(|e| format!("field `{name}`: {e}"))?
                }
            };
            self.values.insert(name, new);
        }
        Ok(())
    }

    fn exclusive(&self, update: &JsonUpdate) -> Vec<String> {
        update
            .0
            .iter()
            .filter(|(name, v)| {
                overwritten(v).is_some()
                    || matches!(
                        self.reducers.get(*name).unwrap_or(&Reducer::Replace),
                        Reducer::Replace
                    )
            })
            .map(|(name, _)| name.clone())
            .collect()
    }

    fn into_update(self) -> JsonUpdate {
        self.values
            .into_iter()
            .fold(JsonUpdate::default(), |u, (k, v)| u.overwrite(k, v))
    }

    fn restore(&self, value: Value) -> Result<Self, String> {
        match value {
            // a field added to the graph after the thread was saved starts with its initial value
            Value::Object(values) => Ok(Self {
                values: self.values.clone().into_iter().chain(values).collect(),
                reducers: self.reducers.clone(),
            }),
            other => Err(format!("expected an object, found {other}")),
        }
    }
}

impl IntoCommand<JsonState> for JsonUpdate {
    fn into_command(self) -> Command<JsonState> {
        Command::update(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn apply(r: Reducer, start: Value, updates: &[Value]) -> Result<Value, String> {
        let mut s = JsonState::new().field("f", r).value("f", start);
        for u in updates {
            s.apply(JsonUpdate::default().set("f", u.clone()))?;
        }
        Ok(s.get("f").clone())
    }

    #[test]
    fn json_fields_follow_their_reducer() {
        assert_eq!(apply(Reducer::Replace, json!(1), &[json!(2)]), Ok(json!(2)));
        assert_eq!(
            apply(Reducer::Append, json!([1]), &[json!([2, 3]), json!(4)]),
            Ok(json!([1, 2, 3, 4]))
        );
        assert_eq!(
            apply(
                Reducer::Append,
                json!([1]),
                &[json!({"$overwrite": [9]}), json!([8])]
            ),
            Ok(json!([9, 8]))
        );
        assert_eq!(
            apply(
                Reducer::Merge,
                json!({"a": {"x": 1}}),
                &[json!({"a": {"y": 2}, "b": 3})]
            ),
            Ok(json!({"a": {"x": 1, "y": 2}, "b": 3}))
        );
        assert_eq!(
            apply(Reducer::Add, Value::Null, &[json!(2), json!(0.5)]),
            Ok(json!(2.5))
        );
        assert!(apply(Reducer::Add, json!("x"), &[json!(2)]).is_err());
        assert!(
            apply(Reducer::Append, json!(1), &[json!(2)])
                .unwrap_err()
                .contains("`f`")
        );
        assert!(apply(Reducer::Add, json!(i64::MAX), &[json!(1)]).is_err());
    }

    #[test]
    fn a_restored_json_state_keeps_the_reducers() {
        let start = JsonState::new().field("log", Reducer::Append);
        let mut back = start.restore(json!({"log": ["a"]})).unwrap();
        back.apply(JsonUpdate::default().set("log", json!(["b"])))
            .unwrap();
        assert_eq!(back.get("log"), &json!(["a", "b"]));
        let newer = start.clone().value("added", 1);
        let back = newer.restore(json!({"log": ["a"]})).unwrap();
        assert_eq!(
            (back.get("added"), back.get("log")),
            (&json!(1), &json!(["a"]))
        );
        assert!(start.restore(json!(1)).is_err());
    }

    #[test]
    fn into_update_reproduces_the_state_exactly() {
        let s = JsonState::new()
            .field("log", Reducer::Append)
            .value("log", json!(["a"]))
            .value("n", 1);
        let mut other = s.clone();
        other.apply(s.clone().into_update()).unwrap();
        assert_eq!(other, s, "nothing is appended twice");
        assert_eq!(s.exclusive(&s.clone().into_update()).len(), 2);
    }
}
