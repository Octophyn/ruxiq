//! What a streaming run reports while it works.

use std::collections::BTreeSet;
use std::str::FromStr;

use ruxiq_agent::AgentEvent;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;

use crate::checkpoint::Interrupt;

/// Which events a stream carries. Choose any number with [`RunConfig::modes`](crate::RunConfig::modes); the default
/// is [`Updates`](StreamMode::Updates).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum StreamMode {
    /// The whole state after every step.
    Values,
    /// What each node changed.
    Updates,
    /// Text from models, token by token.
    Messages,
    /// Whatever nodes send with [`NodeCtx::emit`](crate::NodeCtx::emit).
    Custom,
    /// Every task, retry, checkpoint and agent event.
    Debug,
}

impl FromStr for StreamMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "values" => Ok(StreamMode::Values),
            "updates" => Ok(StreamMode::Updates),
            "messages" => Ok(StreamMode::Messages),
            "custom" => Ok(StreamMode::Custom),
            "debug" => Ok(StreamMode::Debug),
            _ => Err(format!(
                "`{s}` is not one of values, updates, messages, custom, debug"
            )),
        }
    }
}

/// One thing that happened in a run.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[non_exhaustive]
pub struct GraphEvent {
    /// The nodes whose subgraphs the event comes from, outermost first. Empty for the graph itself.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub path: Vec<String>,
    /// The step it belongs to; 0 is the input.
    pub step: u64,
    /// What happened.
    #[serde(flatten)]
    pub data: EventData,
}

/// What a [`GraphEvent`] reports; which events a stream carries depends on its modes.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
#[non_exhaustive]
pub enum EventData {
    /// Mode `values`.
    Values {
        /// The whole state.
        state: Value,
    },
    /// Mode `updates`: what one node changed.
    Update {
        /// The node.
        node: String,
        /// What it changed.
        update: Value,
    },
    /// Mode `messages`: a piece of a model's reply.
    Message {
        /// The node.
        node: String,
        /// The next piece of text.
        delta: String,
    },
    /// Mode `messages`: a piece of a model's reasoning, when it shares it.
    Reasoning {
        /// The node.
        node: String,
        /// The next piece of text.
        delta: String,
    },
    /// Mode `custom`.
    Custom {
        /// The node.
        node: String,
        /// What the node emitted.
        data: Value,
    },
    /// The run stops here for answers. Sent in every mode.
    Interrupted {
        /// The questions.
        interrupts: Vec<Interrupt>,
    },
    /// Mode `debug`.
    TaskStarted {
        /// The node.
        node: String,
        /// The task's id.
        task: String,
        /// What was sent to it, if anything.
        item: Option<Value>,
    },
    /// Mode `debug`. `error` is set when the node failed.
    TaskFinished {
        /// The node.
        node: String,
        /// The task's id.
        task: String,
        /// How long it took.
        duration_ms: u64,
        /// Why it failed.
        error: Option<String>,
    },
    /// Mode `debug`: the node failed and will be tried again.
    TaskRetried {
        /// The node.
        node: String,
        /// The attempt that comes next, from 2.
        attempt: u32,
        /// Why the last attempt failed.
        error: String,
    },
    /// Mode `debug`.
    Checkpoint {
        /// The checkpoint's id.
        id: String,
        /// Its position in the thread.
        seq: u64,
        /// Nodes of the next step.
        next: Vec<String>,
    },
    /// Mode `debug`: what an agent inside a node did.
    Agent {
        /// The node.
        node: String,
        /// The agent's event.
        detail: AgentEvent,
    },
}

impl EventData {
    /// The event's name, as in its JSON form.
    pub fn name(&self) -> &'static str {
        match self {
            EventData::Values { .. } => "values",
            EventData::Update { .. } => "update",
            EventData::Message { .. } => "message",
            EventData::Reasoning { .. } => "reasoning",
            EventData::Custom { .. } => "custom",
            EventData::Interrupted { .. } => "interrupted",
            EventData::TaskStarted { .. } => "task_started",
            EventData::TaskFinished { .. } => "task_finished",
            EventData::TaskRetried { .. } => "task_retried",
            EventData::Checkpoint { .. } => "checkpoint",
            EventData::Agent { .. } => "agent",
        }
    }

    fn mode(&self) -> Option<StreamMode> {
        match self {
            EventData::Values { .. } => Some(StreamMode::Values),
            EventData::Update { .. } => Some(StreamMode::Updates),
            EventData::Message { .. } | EventData::Reasoning { .. } => Some(StreamMode::Messages),
            EventData::Custom { .. } => Some(StreamMode::Custom),
            EventData::Interrupted { .. } => None,
            _ => Some(StreamMode::Debug),
        }
    }
}

/// Where events go: nowhere, or to the stream, filtered by mode and tagged with the subgraph path.
#[derive(Clone, Default)]
pub(crate) struct Events {
    tx: Option<mpsc::UnboundedSender<GraphEvent>>,
    modes: BTreeSet<StreamMode>,
    pub path: Vec<String>,
}

impl Events {
    pub fn new(tx: mpsc::UnboundedSender<GraphEvent>, modes: BTreeSet<StreamMode>) -> Self {
        Self {
            tx: Some(tx),
            modes,
            path: vec![],
        }
    }

    pub fn wants(&self, mode: StreamMode) -> bool {
        self.tx.is_some() && self.modes.contains(&mode)
    }

    pub fn send(&self, step: u64, data: EventData) {
        if let Some(tx) = &self.tx
            && data.mode().is_none_or(|m| self.modes.contains(&m))
        {
            let _ = tx.send(GraphEvent {
                path: self.path.clone(),
                step,
                data,
            });
        }
    }

    /// The same stream, for the subgraph run by `node`.
    pub fn nested(&self, node: &str) -> Self {
        let mut e = self.clone();
        e.path.push(node.into());
        e
    }
}
