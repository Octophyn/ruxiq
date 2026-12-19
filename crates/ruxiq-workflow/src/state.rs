use std::collections::BTreeMap;
use std::sync::Arc;

use ruxiq_tools::CancelToken;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// What a node can see: the workflow's inputs and the outputs of nodes that have finished.
#[derive(Clone)]
pub struct Ctx {
    /// The run's id.
    pub run_id: String,
    /// The workflow's inputs.
    pub inputs: Value,
    /// Cancelled when the run is cancelled.
    pub cancel: CancelToken,
    pub(crate) outputs: Arc<BTreeMap<String, Value>>,
}

impl Ctx {
    /// The input `key`.
    pub fn input(&self, key: &str) -> Option<&Value> {
        self.inputs.get(key)
    }

    /// The outputs of every finished node, by node id.
    pub fn outputs(&self) -> &BTreeMap<String, Value> {
        &self.outputs
    }

    /// The output of a finished node.
    pub fn output(&self, node: &str) -> Option<&Value> {
        self.outputs.get(node)
    }

    /// The output of a finished node, read as `T`.
    pub fn get<T: serde::de::DeserializeOwned>(&self, node: &str) -> Result<T, String> {
        let v = self
            .output(node)
            .ok_or_else(|| format!("node `{node}` has no output"))?;
        serde_json::from_value(v.clone())
            .map_err(|e| format!("output of `{node}` is not the expected type: {e}"))
    }

    /// The workflow inputs, read as `T`.
    pub fn inputs_as<T: serde::de::DeserializeOwned>(&self) -> Result<T, String> {
        serde_json::from_value(self.inputs.clone())
            .map_err(|e| format!("the workflow inputs are not the expected type: {e}"))
    }
}

/// How a node stands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[non_exhaustive]
pub enum NodeStatus {
    /// Not started.
    Pending,
    /// Running.
    Running,
    /// Finished.
    Succeeded,
    /// Failed after its retries.
    Failed {
        /// The last error.
        error: String,
    },
    /// Not run.
    Skipped {
        /// Why.
        reason: String,
    },
    /// Waiting for a person; see [`Engine::resolve_approval`](crate::Engine::resolve_approval).
    WaitingApproval {
        /// What the person is asked.
        prompt: String,
    },
}

impl NodeStatus {
    /// Nothing more will happen to this node.
    pub fn is_done(&self) -> bool {
        matches!(
            self,
            NodeStatus::Succeeded | NodeStatus::Failed { .. } | NodeStatus::Skipped { .. }
        )
    }
}

/// A node's progress in a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeState {
    /// How it stands.
    pub status: NodeStatus,
    /// What it produced.
    pub output: Option<Value>,
    /// Attempts made.
    pub attempts: u32,
    /// Time spent, over all attempts.
    pub duration_ms: u64,
}

impl NodeState {
    pub(crate) fn pending() -> Self {
        Self {
            status: NodeStatus::Pending,
            output: None,
            attempts: 0,
            duration_ms: 0,
        }
    }
}

/// How a run stands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[non_exhaustive]
pub enum WorkflowStatus {
    /// Nodes are still to run.
    Running,
    /// Every node succeeded or was skipped.
    Completed,
    /// A node failed.
    Failed {
        /// Which node.
        node: String,
        /// Its error.
        error: String,
    },
    /// Cancelled; running nodes were abandoned and run again on resume.
    Cancelled,
    /// Stopped on request between nodes; resume to carry on.
    Paused,
    /// An approval node is waiting for a person.
    WaitingApproval,
}

impl WorkflowStatus {
    /// Whether the run completed, failed or was cancelled (rather than paused or waiting).
    pub fn is_finished(&self) -> bool {
        matches!(
            self,
            WorkflowStatus::Completed | WorkflowStatus::Failed { .. } | WorkflowStatus::Cancelled
        )
    }
}

/// Everything about a run, as plain data: save it to pause for days, then resume with the same
/// workflow definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkflowState {
    /// The run's id.
    pub run_id: String,
    /// The workflow's name.
    pub workflow: String,
    /// The inputs it was started with.
    pub inputs: Value,
    /// How it stands.
    pub status: WorkflowStatus,
    /// Every node's progress.
    pub nodes: BTreeMap<String, NodeState>,
    /// Nodes in the order they succeeded.
    pub completion_order: Vec<String>,
    /// Nodes whose compensation has run.
    pub compensated: Vec<String>,
}

impl WorkflowState {
    /// What node `node` produced.
    pub fn output(&self, node: &str) -> Option<&Value> {
        self.nodes.get(node).and_then(|n| n.output.as_ref())
    }

    /// What every finished node produced.
    pub fn outputs(&self) -> BTreeMap<String, Value> {
        self.nodes
            .iter()
            .filter_map(|(k, n)| n.output.clone().map(|o| (k.clone(), o)))
            .collect()
    }

    /// Nodes waiting for approval, with their prompts.
    pub fn waiting_approval(&self) -> Vec<(&str, &str)> {
        self.nodes
            .iter()
            .filter_map(|(k, n)| match &n.status {
                NodeStatus::WaitingApproval { prompt } => Some((k.as_str(), prompt.as_str())),
                _ => None,
            })
            .collect()
    }
}
