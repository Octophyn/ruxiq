use std::collections::{BTreeMap, HashMap};

use async_trait::async_trait;
use ruxiq_agent::RunState;
use serde_json::{Map, Value};
use tokio::sync::Mutex;

use crate::error::{Result, SessionError};
use crate::session::{
    Commit, ScopedDelta, Session, SessionEvent, SessionInfo, SessionKey, SessionOwner, apply_delta,
    merged_state, now_ms,
};

/// Where sessions live. Implement it for your own database; `ruxiq_testkit::conformance::session_store` checks the
/// behaviour every store must have.
///
/// Rules every store follows:
/// * everything is keyed by tenant, app, user and session id;
/// * `app:` keys of a delta update the app's shared state, `user:` keys the user's, `temp:` keys are never saved and
///   `null` removes a key; shared keys are merged key by key (the last writer of a key wins);
/// * [`commit`](Self::commit) is atomic and refuses with [`SessionError::Conflict`] unless the session is still at
///   `expected_version`.
#[async_trait]
pub trait SessionStore: Send + Sync {
    /// Creates a session at version 1 with `state` applied as a delta. Fails with [`SessionError::Exists`].
    async fn create(&self, key: &SessionKey, state: Map<String, Value>) -> Result<Session>;

    /// The session with its `recent_events` most recent events (`None` for all of them).
    async fn get(&self, key: &SessionKey, recent_events: Option<usize>) -> Result<Option<Session>>;

    /// The owner's sessions, most recently updated first.
    async fn list(&self, owner: &SessionOwner) -> Result<Vec<SessionInfo>>;

    /// Removes a session and its events (not the app's or user's shared state).
    async fn delete(&self, key: &SessionKey) -> Result<bool>;

    /// Appends events, applies the delta and replaces the conversation, atomically. Returns the new version.
    async fn commit(&self, key: &SessionKey, commit: Commit) -> Result<u64>;
}

#[derive(Clone)]
struct Stored {
    version: u64,
    state: Map<String, Value>,
    events: Vec<SessionEvent>,
    run: Option<RunState>,
    created_ms: u64,
    updated_ms: u64,
}

#[derive(Default)]
struct Inner {
    sessions: BTreeMap<SessionKey, Stored>,
    /// (tenant, app) → state
    apps: HashMap<(String, String), Map<String, Value>>,
    /// (tenant, app, user) → state
    users: HashMap<(String, String, String), Map<String, Value>>,
}

impl Inner {
    fn app_key(k: &SessionKey) -> (String, String) {
        (k.tenant.clone(), k.app.clone())
    }

    fn user_key(k: &SessionKey) -> (String, String, String) {
        (k.tenant.clone(), k.app.clone(), k.user.clone())
    }

    fn apply_shared(&mut self, key: &SessionKey, d: &ScopedDelta) {
        if !d.app.is_empty() {
            apply_delta(self.apps.entry(Self::app_key(key)).or_default(), &d.app);
        }
        if !d.user.is_empty() {
            apply_delta(self.users.entry(Self::user_key(key)).or_default(), &d.user);
        }
    }

    fn view(&self, key: &SessionKey, s: &Stored, recent: Option<usize>) -> Session {
        let empty = Map::new();
        let app = self.apps.get(&Self::app_key(key)).unwrap_or(&empty);
        let user = self.users.get(&Self::user_key(key)).unwrap_or(&empty);
        let skip = recent.map_or(0, |n| s.events.len().saturating_sub(n));
        Session {
            key: key.clone(),
            version: s.version,
            state: merged_state(&s.state, app, user),
            events: s.events[skip..].to_vec(),
            run: s.run.clone(),
            created_ms: s.created_ms,
            updated_ms: s.updated_ms,
        }
    }
}

/// Sessions in process memory, for tests and single-process apps. Lost on restart.
#[derive(Default)]
pub struct InMemorySessions {
    inner: Mutex<Inner>,
}

impl InMemorySessions {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl SessionStore for InMemorySessions {
    async fn create(&self, key: &SessionKey, state: Map<String, Value>) -> Result<Session> {
        key.validate()?;
        let mut g = self.inner.lock().await;
        if g.sessions.contains_key(key) {
            return Err(SessionError::Exists(key.id.clone()));
        }
        let d = ScopedDelta::split(&state);
        g.apply_shared(key, &d);
        let mut own = Map::new();
        apply_delta(&mut own, &d.session);
        let now = now_ms();
        let s = Stored {
            version: 1,
            state: own,
            events: vec![],
            run: None,
            created_ms: now,
            updated_ms: now,
        };
        let view = g.view(key, &s, None);
        g.sessions.insert(key.clone(), s);
        Ok(view)
    }

    async fn get(&self, key: &SessionKey, recent_events: Option<usize>) -> Result<Option<Session>> {
        let g = self.inner.lock().await;
        Ok(g.sessions.get(key).map(|s| g.view(key, s, recent_events)))
    }

    async fn list(&self, owner: &SessionOwner) -> Result<Vec<SessionInfo>> {
        let g = self.inner.lock().await;
        let mut out: Vec<SessionInfo> = g
            .sessions
            .iter()
            .filter(|(k, _)| k.tenant == owner.tenant && k.app == owner.app && k.user == owner.user)
            .map(|(k, s)| SessionInfo::new(&k.id, s.version, s.created_ms, s.updated_ms))
            .collect();
        out.sort_by(|a, b| b.updated_ms.cmp(&a.updated_ms).then(a.id.cmp(&b.id)));
        Ok(out)
    }

    async fn delete(&self, key: &SessionKey) -> Result<bool> {
        Ok(self.inner.lock().await.sessions.remove(key).is_some())
    }

    async fn commit(&self, key: &SessionKey, commit: Commit) -> Result<u64> {
        let mut g = self.inner.lock().await;
        let Some(s) = g.sessions.get(key) else {
            return Err(SessionError::NotFound(key.id.clone()));
        };
        if s.version != commit.expected_version {
            return Err(SessionError::Conflict {
                id: key.id.clone(),
                expected: commit.expected_version,
                actual: s.version,
            });
        }
        let d = ScopedDelta::split(&commit.state_delta);
        g.apply_shared(key, &d);
        let s = g.sessions.get_mut(key).expect("checked above");
        apply_delta(&mut s.state, &d.session);
        s.events.extend(commit.events);
        if let Some(run) = commit.run {
            s.run = Some(run);
        }
        s.version += 1;
        s.updated_ms = now_ms().max(s.updated_ms);
        Ok(s.version)
    }
}
