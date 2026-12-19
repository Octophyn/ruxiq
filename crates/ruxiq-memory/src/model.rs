use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// How long a memory is expected to matter. Shorter tiers decay and expire faster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    /// What the agent is using right now.
    Working,
    /// This interaction or session.
    ShortTerm,
    /// Survives beyond the session.
    LongTerm,
}

/// What a memory is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Something that happened.
    Episodic,
    /// A fact.
    Semantic,
    /// How to do something.
    Procedural,
    /// What a person or organisation likes.
    Preference,
    /// State or history of a task.
    Task,
    /// Anything else.
    General,
}

/// Who owns a memory, and so who may see it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", content = "id", rename_all = "snake_case")]
pub enum Scope {
    /// One session.
    Session(String),
    /// One task.
    Task(String),
    /// One agent.
    Agent(String),
    /// One user.
    User(String),
    /// Shared by a named group of agents or people.
    Shared(String),
    /// The whole tenant.
    Organization,
}

impl Scope {
    /// A stable text form, `type:id` (`user:alice`, `organization:`), that stores index so they can read one
    /// scope without the rest of the tenant. It matches the `type` and `id` fields of the scope's JSON form.
    pub fn storage_key(&self) -> String {
        let (kind, id) = match self {
            Scope::Session(s) => ("session", s.as_str()),
            Scope::Task(t) => ("task", t.as_str()),
            Scope::Agent(a) => ("agent", a.as_str()),
            Scope::User(u) => ("user", u.as_str()),
            Scope::Shared(g) => ("shared", g.as_str()),
            Scope::Organization => ("organization", ""),
        };
        format!("{kind}:{id}")
    }
}

/// Seconds since the Unix epoch.
pub type UnixSeconds = u64;

/// One remembered item with the bookkeeping needed to rank, age and govern it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Memory {
    /// Unique id.
    pub id: String,
    /// The tenant it belongs to.
    pub tenant: String,
    /// Who owns it.
    pub scope: Scope,
    /// What it is about.
    pub kind: Kind,
    /// How long it is meant to last.
    pub tier: Tier,
    /// What is remembered.
    pub text: String,
    /// Your own labels.
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
    /// How much it matters, 0..=1.
    pub importance: f32,
    /// How sure we are it is true, 0..=1.
    pub confidence: f32,
    /// When it was created.
    pub created_at: UnixSeconds,
    /// When it last changed.
    pub updated_at: UnixSeconds,
    /// When it was last recalled.
    pub last_accessed: UnixSeconds,
    /// How often it was recalled.
    pub access_count: u32,
    /// When it expires.
    pub expires_at: Option<UnixSeconds>,
    /// Never decays or expires, and survives pruning.
    #[serde(default)]
    pub pinned: bool,
    /// Set when a newer memory replaced this one; kept for audit but never recalled.
    #[serde(default)]
    pub superseded_by: Option<String>,
    /// Its embedding, when an embedder is set.
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
    /// Who wrote it.
    #[serde(default)]
    pub author: Option<String>,
}

impl Memory {
    /// Whether it has not been superseded.
    pub fn is_active(&self) -> bool {
        self.superseded_by.is_none()
    }
}

/// What to remember, before it gets an id and bookkeeping.
#[derive(Debug, Clone)]
pub struct NewMemory {
    /// Who owns it.
    pub scope: Scope,
    /// What it is about (default general).
    pub kind: Kind,
    /// How long it is meant to last (default long-term).
    pub tier: Tier,
    /// What to remember.
    pub text: String,
    /// Your own labels.
    pub metadata: BTreeMap<String, String>,
    /// How much it matters, 0 to 1 (default 0.5).
    pub importance: f32,
    /// How sure we are it is true, 0 to 1 (default 0.8).
    pub confidence: f32,
    /// Lifetime in seconds; the tier's default when unset.
    pub ttl_secs: Option<u64>,
    /// Never decays or expires.
    pub pinned: bool,
}

impl NewMemory {
    /// A long-term general memory of `text` in `scope`.
    pub fn new(scope: Scope, text: impl Into<String>) -> Self {
        Self {
            scope,
            kind: Kind::General,
            tier: Tier::LongTerm,
            text: text.into(),
            metadata: BTreeMap::new(),
            importance: 0.5,
            confidence: 0.8,
            ttl_secs: None,
            pinned: false,
        }
    }
    /// Sets the kind.
    pub fn kind(mut self, kind: Kind) -> Self {
        self.kind = kind;
        self
    }
    /// Sets the tier.
    pub fn tier(mut self, tier: Tier) -> Self {
        self.tier = tier;
        self
    }
    /// Sets the importance, 0 to 1.
    pub fn importance(mut self, v: f32) -> Self {
        self.importance = v.clamp(0.0, 1.0);
        self
    }
    /// Sets the confidence, 0 to 1.
    pub fn confidence(mut self, v: f32) -> Self {
        self.confidence = v.clamp(0.0, 1.0);
        self
    }
    /// Expires after `secs` seconds.
    pub fn ttl_secs(mut self, secs: u64) -> Self {
        self.ttl_secs = Some(secs);
        self
    }
    /// Never decays or expires.
    pub fn pinned(mut self) -> Self {
        self.pinned = true;
        self
    }
    /// Adds a label.
    pub fn meta(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }
}

/// A source of the current time, replaceable in tests.
pub trait Clock: Send + Sync {
    /// Now.
    fn now(&self) -> UnixSeconds;
}

/// The system clock.
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> UnixSeconds {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }
}

/// A clock you move by hand.
#[derive(Debug, Default)]
pub struct ManualClock(AtomicU64);

impl ManualClock {
    /// A clock starting at `start`.
    pub fn new(start: UnixSeconds) -> Arc<Self> {
        Arc::new(Self(AtomicU64::new(start)))
    }
    /// Moves the clock forward.
    pub fn advance(&self, secs: u64) {
        self.0.fetch_add(secs, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now(&self) -> UnixSeconds {
        self.0.load(Ordering::SeqCst)
    }
}
