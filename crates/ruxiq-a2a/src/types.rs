//! The A2A (Agent2Agent) protocol's data types, as JSON.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The A2A protocol version this crate speaks.
pub const PROTOCOL_VERSION: &str = "0.3.0";

/// Who sent a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// The caller.
    User,
    /// The agent.
    Agent,
}

/// One piece of a message or artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Part {
    /// Text.
    Text {
        /// The text.
        text: String,
    },
    /// A file, inline (`bytes`) or by reference (`uri`).
    File {
        /// The file object, as the protocol defines it.
        file: Value,
    },
    /// Structured data.
    Data {
        /// The data.
        data: Value,
    },
}

impl Part {
    /// A text part.
    pub fn text(t: impl Into<String>) -> Self {
        Part::Text { text: t.into() }
    }
}

/// A message between caller and agent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Message {
    /// Who sent it.
    pub role: Role,
    /// Its content.
    pub parts: Vec<Part>,
    /// Unique id.
    pub message_id: String,
    /// The conversation it belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_id: Option<String>,
    /// The task it belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// Always `message`.
    #[serde(default = "message_kind")]
    pub kind: String,
}

fn message_kind() -> String {
    "message".into()
}

impl Message {
    /// A text message.
    pub fn new(role: Role, text: impl Into<String>, message_id: String) -> Self {
        Self {
            role,
            parts: vec![Part::text(text)],
            message_id,
            context_id: None,
            task_id: None,
            kind: message_kind(),
        }
    }

    /// All text parts, joined with newlines.
    pub fn text(&self) -> String {
        self.parts
            .iter()
            .filter_map(|p| {
                if let Part::Text { text } = p {
                    Some(text.as_str())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Where a task is in its life.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum TaskState {
    /// Received, not started.
    Submitted,
    /// In progress.
    Working,
    /// Waiting for the caller to answer.
    InputRequired,
    /// Finished.
    Completed,
    /// Cancelled.
    Canceled,
    /// Failed.
    Failed,
    /// Refused by the agent.
    Rejected,
    /// Waiting for the caller to authenticate.
    AuthRequired,
    /// Not known.
    Unknown,
}

impl TaskState {
    /// Nothing more will happen to the task.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            TaskState::Completed | TaskState::Canceled | TaskState::Failed | TaskState::Rejected
        )
    }
}

/// A task's state, with an optional message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskStatus {
    /// The state.
    pub state: TaskState,
    /// What the agent said with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<Message>,
    /// When, as an RFC 3339 timestamp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
}

/// Something a task produced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Artifact {
    /// Unique id.
    pub artifact_id: String,
    /// A name for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Its content.
    pub parts: Vec<Part>,
}

/// A unit of work on the remote agent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Task {
    /// Unique id.
    pub id: String,
    /// The conversation it belongs to.
    pub context_id: String,
    /// Where it stands.
    pub status: TaskStatus,
    /// What it produced.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<Artifact>,
    /// Messages so far.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<Message>,
    /// Always `task`.
    #[serde(default = "task_kind")]
    pub kind: String,
}

fn task_kind() -> String {
    "task".into()
}

impl Task {
    /// What the task produced, as text: its artifacts, or else the status message.
    pub fn text(&self) -> String {
        let from_artifacts: Vec<String> = self
            .artifacts
            .iter()
            .map(|a| {
                a.parts
                    .iter()
                    .filter_map(|p| {
                        if let Part::Text { text } = p {
                            Some(text.as_str())
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .filter(|t| !t.is_empty())
            .collect();
        if from_artifacts.is_empty() {
            self.status
                .message
                .as_ref()
                .map(Message::text)
                .unwrap_or_default()
        } else {
            from_artifacts.join("\n\n")
        }
    }
}

/// Sent while a streamed task runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StatusUpdate {
    /// The task.
    pub task_id: String,
    /// Its conversation.
    pub context_id: String,
    /// Its new status.
    pub status: TaskStatus,
    /// No more events follow.
    #[serde(rename = "final")]
    pub is_final: bool,
    /// Always `status-update`.
    #[serde(default = "status_kind")]
    pub kind: String,
}

fn status_kind() -> String {
    "status-update".into()
}

/// A task produced or extended an artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactUpdate {
    /// The task.
    pub task_id: String,
    /// Its conversation.
    pub context_id: String,
    /// The artifact, or the next chunk of it.
    pub artifact: Artifact,
    /// Adds to an artifact already sent.
    #[serde(default)]
    pub append: bool,
    /// The last chunk of this artifact.
    #[serde(default)]
    pub last_chunk: bool,
    /// Always `artifact-update`.
    #[serde(default = "artifact_kind")]
    pub kind: String,
}

fn artifact_kind() -> String {
    "artifact-update".into()
}

/// Something a streaming call sends, or a blocking call returns.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Event {
    /// A whole task.
    Task(Task),
    /// A direct answer.
    Message(Message),
    /// A status change.
    Status(StatusUpdate),
    /// An artifact change.
    Artifact(ArtifactUpdate),
}

impl Event {
    /// Reads an event by its `kind`.
    pub fn from_value(v: Value) -> Result<Self, String> {
        let kind = v["kind"].as_str().unwrap_or("").to_string();
        let err = |e: serde_json::Error| format!("a malformed {kind} event: {e}");
        match kind.as_str() {
            "task" => serde_json::from_value(v).map(Event::Task).map_err(err),
            "message" => serde_json::from_value(v).map(Event::Message).map_err(err),
            "status-update" => serde_json::from_value(v).map(Event::Status).map_err(err),
            "artifact-update" => serde_json::from_value(v).map(Event::Artifact).map_err(err),
            other => Err(format!("unknown event kind `{other}`")),
        }
    }

    /// The event as protocol JSON.
    pub fn to_value(&self) -> Value {
        match self {
            Event::Task(t) => serde_json::to_value(t),
            Event::Message(m) => serde_json::to_value(m),
            Event::Status(s) => serde_json::to_value(s),
            Event::Artifact(a) => serde_json::to_value(a),
        }
        .unwrap_or(Value::Null)
    }
}

/// Something the agent is good at.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Skill {
    /// Unique id.
    pub id: String,
    /// Display name.
    pub name: String,
    /// What it does.
    pub description: String,
    /// Keywords.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Sample requests.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub examples: Vec<String>,
}

/// Optional protocol features the agent supports.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Capabilities {
    /// Streams events (`message/stream`).
    #[serde(default)]
    pub streaming: bool,
    /// Can push updates to a webhook.
    #[serde(default)]
    pub push_notifications: bool,
    /// Keeps the history of state changes.
    #[serde(default)]
    pub state_transition_history: bool,
}

/// What an agent publishes at `/.well-known/agent-card.json`: who it is, where to reach it, what it can do.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentCard {
    /// The agent's name.
    pub name: String,
    /// What it does.
    pub description: String,
    /// The JSON-RPC endpoint.
    pub url: String,
    /// The agent's own version.
    pub version: String,
    /// The A2A version it speaks.
    pub protocol_version: String,
    /// Optional features.
    #[serde(default)]
    pub capabilities: Capabilities,
    /// Media types it accepts.
    #[serde(default)]
    pub default_input_modes: Vec<String>,
    /// Media types it produces.
    #[serde(default)]
    pub default_output_modes: Vec<String>,
    /// What it is good at.
    #[serde(default)]
    pub skills: Vec<Skill>,
    /// How to authenticate, as OpenAPI security schemes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub security_schemes: Option<Value>,
    /// Which schemes are required.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub security: Option<Value>,
}
