use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use ruxiq_agent::RunState;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{Result, SessionError};

/// Prefix of state keys shared by every session of the app (for all users).
pub const APP_PREFIX: &str = "app:";
/// Prefix of state keys shared by every session of one user.
pub const USER_PREFIX: &str = "user:";
/// Prefix of state keys that live for one turn only and are never saved.
pub const TEMP_PREFIX: &str = "temp:";

/// Whose sessions: a tenant, an application and a user.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SessionOwner {
    /// Empty when the deployment has no tenants.
    pub tenant: String,
    /// The application.
    pub app: String,
    /// The user who owns the sessions.
    pub user: String,
}

impl SessionOwner {
    /// Sessions of `user` in `app`, with no tenant.
    pub fn new(app: impl Into<String>, user: impl Into<String>) -> Self {
        Self {
            tenant: String::new(),
            app: app.into(),
            user: user.into(),
        }
    }

    /// Scopes to a tenant.
    pub fn tenant(mut self, tenant: impl Into<String>) -> Self {
        self.tenant = tenant.into();
        self
    }

    /// The key of this owner's session `id`.
    pub fn session(&self, id: impl Into<String>) -> SessionKey {
        SessionKey {
            tenant: self.tenant.clone(),
            app: self.app.clone(),
            user: self.user.clone(),
            id: id.into(),
        }
    }
}

/// Names one session. Every store keys everything it keeps by all four parts, so one tenant, app or user never sees
/// another's sessions.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SessionKey {
    /// Empty when the deployment has no tenants.
    pub tenant: String,
    /// The application.
    pub app: String,
    /// The owning user.
    pub user: String,
    /// The session id, unique per owner.
    pub id: String,
}

impl SessionKey {
    /// The key of session `id` of `user` in `app`, with no tenant.
    pub fn new(app: impl Into<String>, user: impl Into<String>, id: impl Into<String>) -> Self {
        SessionOwner::new(app, user).session(id)
    }

    /// Scopes to a tenant.
    pub fn tenant(mut self, tenant: impl Into<String>) -> Self {
        self.tenant = tenant.into();
        self
    }

    /// Who owns the session.
    pub fn owner(&self) -> SessionOwner {
        SessionOwner {
            tenant: self.tenant.clone(),
            app: self.app.clone(),
            user: self.user.clone(),
        }
    }

    /// Rejects empty or oversized parts (a tenant may be empty).
    pub fn validate(&self) -> Result<()> {
        for (what, v, may_be_empty) in [
            ("tenant", &self.tenant, true),
            ("app", &self.app, false),
            ("user", &self.user, false),
            ("session id", &self.id, false),
        ] {
            if (v.is_empty() && !may_be_empty) || v.len() > 256 || v.chars().any(char::is_control) {
                return Err(SessionError::Invalid(format!(
                    "{what} must be 1 to 256 characters without control characters"
                )));
            }
        }
        Ok(())
    }
}

/// What an event records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum EventKind {
    /// Something said: the user's input or the agent's answer.
    Message,
    /// A tool call and its outcome (`data` holds `arguments` and `outcome`).
    ToolCall,
    /// Only a change of state.
    StateChange,
    /// An artifact version was saved (`data` holds its `name`, `version`, `mime_type` and `size`).
    Artifact,
    /// Anything your code records.
    Custom,
}

/// One entry in a session's history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SessionEvent {
    /// Unique id of the event.
    pub id: String,
    /// Milliseconds since the Unix epoch.
    pub at_ms: u64,
    /// `user`, or the agent's name.
    pub author: String,
    /// What kind of event it is.
    pub kind: EventKind,
    /// The message, or the tool's name for a tool call.
    #[serde(default)]
    pub text: String,
    /// State changes made with the event; `null` removes a key.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub state_delta: Map<String, Value>,
    /// The agent run that produced it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Anything else, such as a tool call's arguments or result.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub data: Value,
}

impl SessionEvent {
    /// An event by `author`, stamped now with a fresh id.
    pub fn new(author: impl Into<String>, kind: EventKind, text: impl Into<String>) -> Self {
        Self {
            id: new_id("evt"),
            at_ms: now_ms(),
            author: author.into(),
            kind,
            text: text.into(),
            state_delta: Map::new(),
            run_id: None,
            data: Value::Null,
        }
    }

    /// A message event.
    pub fn message(author: impl Into<String>, text: impl Into<String>) -> Self {
        Self::new(author, EventKind::Message, text)
    }

    /// Records state changes with the event.
    pub fn with_delta(mut self, delta: Map<String, Value>) -> Self {
        self.state_delta = delta;
        self
    }

    /// Links the event to an agent run.
    pub fn with_run(mut self, run_id: impl Into<String>) -> Self {
        self.run_id = Some(run_id.into());
        self
    }

    /// Attaches extra data.
    pub fn with_data(mut self, data: Value) -> Self {
        self.data = data;
        self
    }
}

/// A session as read from a store.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Session {
    /// Which session.
    pub key: SessionKey,
    /// Starts at 1 and goes up by one with every commit.
    pub version: u64,
    /// The session's own keys, plus the app's keys as `app:…` and the user's as `user:…`.
    pub state: Map<String, Value>,
    /// The most recent events, oldest first (as many as were asked for).
    pub events: Vec<SessionEvent>,
    /// The agent's conversation so far, which the next turn continues.
    pub run: Option<RunState>,
    /// When it was created, in milliseconds since the Unix epoch.
    pub created_ms: u64,
    /// When it last changed, in milliseconds since the Unix epoch.
    pub updated_ms: u64,
}

impl Session {
    /// For store implementations: a session as read back. `state` is the merged view (see [`merged_state`]).
    pub fn new(
        key: SessionKey,
        version: u64,
        state: Map<String, Value>,
        events: Vec<SessionEvent>,
        run: Option<RunState>,
        created_ms: u64,
        updated_ms: u64,
    ) -> Self {
        Self {
            key,
            version,
            state,
            events,
            run,
            created_ms,
            updated_ms,
        }
    }
}

/// A session in a listing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SessionInfo {
    /// The session id.
    pub id: String,
    /// Its current version.
    pub version: u64,
    /// When it was created, in milliseconds since the Unix epoch.
    pub created_ms: u64,
    /// When it last changed, in milliseconds since the Unix epoch.
    pub updated_ms: u64,
}

impl SessionInfo {
    /// Describes a session; for store implementations.
    pub fn new(id: impl Into<String>, version: u64, created_ms: u64, updated_ms: u64) -> Self {
        Self {
            id: id.into(),
            version,
            created_ms,
            updated_ms,
        }
    }
}

/// One atomic change to a session: new events, a state delta and, optionally, the new conversation.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct Commit {
    /// The version the change was based on; the store refuses the commit if the session has moved on.
    pub expected_version: u64,
    /// Events to append.
    pub events: Vec<SessionEvent>,
    /// Keys to set; `null` removes a key. `app:` and `user:` keys go to the shared scopes, `temp:` keys are dropped.
    pub state_delta: Map<String, Value>,
    /// `None` keeps the stored conversation.
    pub run: Option<RunState>,
}

impl Commit {
    /// An empty change based on `expected_version`.
    pub fn new(expected_version: u64) -> Self {
        Self {
            expected_version,
            ..Default::default()
        }
    }

    /// Appends an event.
    pub fn event(mut self, event: SessionEvent) -> Self {
        self.events.push(event);
        self
    }

    /// Sets a state key (`app:` and `user:` prefixes reach those scopes); `null` removes it.
    pub fn set(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.state_delta.insert(key.into(), value.into());
        self
    }

    /// Saves the agent's conversation.
    pub fn run(mut self, run: RunState) -> Self {
        self.run = Some(run);
        self
    }
}

/// A state delta split by scope. App and user keys are stored without their prefix; `null` means remove.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct ScopedDelta {
    /// The session's own keys.
    pub session: Map<String, Value>,
    /// Keys shared by every session of the app.
    pub app: Map<String, Value>,
    /// Keys shared by every session of the user.
    pub user: Map<String, Value>,
}

impl ScopedDelta {
    /// Splits `delta` by key prefix, dropping `temp:` keys. For store implementations.
    pub fn split(delta: &Map<String, Value>) -> Self {
        let mut out = Self::default();
        for (k, v) in delta {
            if k.starts_with(TEMP_PREFIX) {
                continue;
            } else if let Some(rest) = k.strip_prefix(APP_PREFIX) {
                out.app.insert(rest.to_string(), v.clone());
            } else if let Some(rest) = k.strip_prefix(USER_PREFIX) {
                out.user.insert(rest.to_string(), v.clone());
            } else {
                out.session.insert(k.clone(), v.clone());
            }
        }
        out
    }
}

/// Applies a delta to a map: `null` removes the key, anything else sets it.
pub fn apply_delta(target: &mut Map<String, Value>, delta: &Map<String, Value>) {
    for (k, v) in delta {
        if v.is_null() {
            target.remove(k);
        } else {
            target.insert(k.clone(), v.clone());
        }
    }
}

/// The state a session presents: its own keys plus the app's as `app:…` and the user's as `user:…`.
pub fn merged_state(
    session: &Map<String, Value>,
    app: &Map<String, Value>,
    user: &Map<String, Value>,
) -> Map<String, Value> {
    let mut out = session.clone();
    out.extend(
        app.iter()
            .map(|(k, v)| (format!("{APP_PREFIX}{k}"), v.clone())),
    );
    out.extend(
        user.iter()
            .map(|(k, v)| (format!("{USER_PREFIX}{k}"), v.clone())),
    );
    out
}

pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

static SEQ: AtomicU64 = AtomicU64::new(0);

/// A process-unique id: `{prefix}_{nanos}_{seq}`.
pub fn new_id(prefix: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{prefix}_{nanos:x}_{}", SEQ.fetch_add(1, Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn deltas_split_by_scope_and_drop_temp() {
        let d =
            json!({"a": 1, "app:theme": "dark", "user:name": "Ada", "temp:scratch": 2, "b": null});
        let s = ScopedDelta::split(d.as_object().unwrap());
        assert_eq!(Value::Object(s.session), json!({"a": 1, "b": null}));
        assert_eq!(Value::Object(s.app), json!({"theme": "dark"}));
        assert_eq!(Value::Object(s.user), json!({"name": "Ada"}));
    }

    #[test]
    fn null_removes_and_views_merge() {
        let mut m = json!({"a": 1, "b": 2}).as_object().unwrap().clone();
        apply_delta(&mut m, json!({"a": null, "c": 3}).as_object().unwrap());
        assert_eq!(Value::Object(m.clone()), json!({"b": 2, "c": 3}));
        let app = json!({"x": 1}).as_object().unwrap().clone();
        let user = json!({"y": 2}).as_object().unwrap().clone();
        assert_eq!(
            Value::Object(merged_state(&m, &app, &user)),
            json!({"b": 2, "c": 3, "app:x": 1, "user:y": 2})
        );
    }

    #[test]
    fn keys_are_validated() {
        assert!(SessionKey::new("app", "u", "s").validate().is_ok());
        assert!(SessionKey::new("", "u", "s").validate().is_err());
        assert!(SessionKey::new("app", "u", "a\nb").validate().is_err());
    }
}
