use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex, RwLock};

use ruxiq_tools::{FnTool, Tool, ToolError};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::broadcast;

/// A message between agents.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    /// Position on the bus, increasing across all topics.
    pub seq: u64,
    /// The topic it was published on.
    pub topic: String,
    /// Who sent it.
    pub from: String,
    /// The content.
    pub payload: Value,
}

struct Topic {
    tx: broadcast::Sender<Message>,
    history: VecDeque<Message>,
}

/// Publish/subscribe between agents, with a short history per topic so an agent that is not
/// listening live can read what it missed. Direct messages use the topic `to:<agent>`.
#[derive(Clone)]
pub struct EventBus {
    topics: Arc<Mutex<HashMap<String, Topic>>>,
    seq: Arc<std::sync::atomic::AtomicU64>,
    history: usize,
}

impl EventBus {
    /// An empty bus remembering 100 messages per topic.
    pub fn new() -> Self {
        Self {
            topics: Arc::default(),
            seq: Arc::default(),
            history: 100,
        }
    }

    /// Messages remembered per topic (default 100).
    pub fn history(mut self, n: usize) -> Self {
        self.history = n.max(1);
        self
    }

    /// Publishes `payload` on `topic` as `from`, and returns the message as stored.
    pub fn publish(&self, topic: &str, from: &str, payload: Value) -> Message {
        let msg = Message {
            seq: self.seq.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1,
            topic: topic.into(),
            from: from.into(),
            payload,
        };
        let mut topics = self.topics.lock().unwrap_or_else(|e| e.into_inner());
        let t = topics.entry(topic.to_string()).or_insert_with(|| Topic {
            tx: broadcast::channel(256).0,
            history: VecDeque::new(),
        });
        t.history.push_back(msg.clone());
        while t.history.len() > self.history {
            t.history.pop_front();
        }
        let _ = t.tx.send(msg.clone()); // nobody listening is fine
        msg
    }

    /// Live messages on `topic` from now on.
    pub fn subscribe(&self, topic: &str) -> broadcast::Receiver<Message> {
        self.topics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(topic.to_string())
            .or_insert_with(|| Topic {
                tx: broadcast::channel(256).0,
                history: VecDeque::new(),
            })
            .tx
            .subscribe()
    }

    /// The most recent messages on a topic that are newer than `after_seq`, oldest first.
    pub fn read(&self, topic: &str, after_seq: u64, limit: usize) -> Vec<Message> {
        let topics = self.topics.lock().unwrap_or_else(|e| e.into_inner());
        let Some(t) = topics.get(topic) else {
            return vec![];
        };
        let fresh: Vec<_> = t
            .history
            .iter()
            .filter(|m| m.seq > after_seq)
            .cloned()
            .collect();
        let skip = fresh.len().saturating_sub(limit);
        fresh.into_iter().skip(skip).collect()
    }

    /// Sends `payload` directly to the agent `to` (the topic `to:<agent>`).
    pub fn send_to(&self, from: &str, to: &str, payload: Value) -> Message {
        self.publish(&format!("to:{to}"), from, payload)
    }
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new()
    }
}

/// An entry on the blackboard.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Entry {
    /// The value.
    pub value: Value,
    /// Increases with every write; use it for compare-and-set. Versions are never reused, not even
    /// after the key is removed and written again, so a stale version can never match a newer entry.
    pub version: u64,
    /// Who wrote it last.
    pub author: String,
}

/// Shared state that agents read and write (the blackboard pattern). Writes can be guarded with the
/// version you last saw, so two agents do not silently overwrite each other.
#[derive(Clone, Default)]
pub struct Blackboard {
    entries: Arc<RwLock<Board>>,
}

#[derive(Default)]
struct Board {
    entries: BTreeMap<String, Entry>,
    /// The last version handed out, board-wide.
    clock: u64,
}

/// A guarded write found a different version than expected.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("`{key}` changed: expected version {expected}, found {found}")]
pub struct Conflict {
    /// The key written.
    pub key: String,
    /// The version the writer expected.
    pub expected: u64,
    /// The version actually there (0: no entry).
    pub found: u64,
}

impl Blackboard {
    /// An empty blackboard.
    pub fn new() -> Self {
        Self::default()
    }

    /// The entry under `key`.
    pub fn get(&self, key: &str) -> Option<Entry> {
        self.entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .get(key)
            .cloned()
    }

    /// Every key, sorted.
    pub fn keys(&self) -> Vec<String> {
        self.entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .keys()
            .cloned()
            .collect()
    }

    /// Writes a value. With `expected_version`, fails if the entry has changed since (0 means "must not exist").
    pub fn set(
        &self,
        key: &str,
        value: Value,
        author: &str,
        expected_version: Option<u64>,
    ) -> Result<u64, Conflict> {
        let mut board = self.entries.write().unwrap_or_else(|e| e.into_inner());
        let current = board.entries.get(key).map_or(0, |x| x.version);
        if let Some(exp) = expected_version
            && exp != current
        {
            return Err(Conflict {
                key: key.into(),
                expected: exp,
                found: current,
            });
        }
        board.clock += 1;
        let version = board.clock;
        board.entries.insert(
            key.into(),
            Entry {
                value,
                version,
                author: author.into(),
            },
        );
        Ok(version)
    }

    /// Removes `key`; true if it existed.
    pub fn remove(&self, key: &str) -> bool {
        self.entries
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .remove(key)
            .is_some()
    }
}

#[derive(Deserialize, JsonSchema)]
struct PublishArgs {
    /// Topic, or `to:<agent>` for a direct message.
    topic: String,
    message: Value,
}

#[derive(Deserialize, JsonSchema)]
struct ReadArgs {
    topic: String,
    /// Only messages after this sequence number (use the last `seq` you saw).
    after_seq: Option<u64>,
    limit: Option<usize>,
}

#[derive(Deserialize, JsonSchema)]
struct KeyArgs {
    key: String,
}

#[derive(Deserialize, JsonSchema)]
struct WriteArgs {
    key: String,
    value: Value,
    /// Fails if the entry's version differs (0 = must not exist yet). Omit to overwrite.
    expected_version: Option<u64>,
}

/// Tools that let agent `me` collaborate: publish and read messages, read and write the blackboard.
/// A message to the agent itself is read with topic `to:<me>`.
pub fn collaboration_tools(
    me: impl Into<String>,
    bus: EventBus,
    board: Blackboard,
) -> Vec<Arc<dyn Tool>> {
    let me: Arc<str> = me.into().into();
    let (b, who) = (bus.clone(), me.clone());
    let publish = FnTool::new(
        "send_message",
        "Sends a message to a topic that other agents read, or directly to one agent with topic `to:<agent>`.",
        move |a: PublishArgs| {
            let (b, who) = (b.clone(), who.clone());
            async move {
                Ok::<_, ToolError>(format!(
                    "sent (seq {})",
                    b.publish(&a.topic, &who, a.message).seq
                ))
            }
        },
    );
    let b = bus.clone();
    let read = FnTool::new(
        "read_messages",
        "Reads recent messages on a topic.",
        move |a: ReadArgs| {
            let b = b.clone();
            async move {
                Ok::<_, ToolError>(
                    serde_json::to_value(b.read(
                        &a.topic,
                        a.after_seq.unwrap_or(0),
                        a.limit.unwrap_or(10).min(50),
                    ))
                    .unwrap_or_default(),
                )
            }
        },
    )
    .read_only();
    let bd = board.clone();
    let get = FnTool::new(
        "board_read",
        "Reads an entry from the shared blackboard; use `board_keys` to see what exists.",
        move |a: KeyArgs| {
            let bd = bd.clone();
            async move {
                bd.get(&a.key)
                    .map(|e| serde_json::to_value(e).unwrap_or_default())
                    .ok_or_else(|| {
                        ToolError::failed(format!("nothing on the board under `{}`", a.key))
                    })
            }
        },
    )
    .read_only();
    let bd = board.clone();
    let keys = FnTool::new(
        "board_keys",
        "Lists the keys on the shared blackboard.",
        move |_: ruxiq_tools::NoArgs| {
            let bd = bd.clone();
            async move { Ok::<_, ToolError>(bd.keys()) }
        },
    )
    .read_only();
    let (bd, who) = (board, me);
    let write = FnTool::new(
        "board_write",
        "Writes an entry to the shared blackboard for other agents to use.",
        move |a: WriteArgs| {
            let (bd, who) = (bd.clone(), who.clone());
            async move {
                bd.set(&a.key, a.value, &who, a.expected_version)
                    .map(|v| format!("written (version {v})"))
                    .map_err(|c| ToolError::failed(c.to_string()))
            }
        },
    );
    vec![
        Arc::new(publish),
        Arc::new(read),
        Arc::new(get),
        Arc::new(keys),
        Arc::new(write),
    ]
}
