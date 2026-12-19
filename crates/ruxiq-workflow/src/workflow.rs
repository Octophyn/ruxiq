use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::error::{Result, WorkflowError};
use crate::node::Node;
use crate::state::{NodeState, NodeStatus, WorkflowState, WorkflowStatus};

/// A directed acyclic graph of [`Node`]s. Build it with [`Workflow::new`] and [`node`](Self::node),
/// then check it with [`validate`](Self::validate) (the engine does this too).
pub struct Workflow {
    pub(crate) name: String,
    pub(crate) nodes: Vec<Node>,
    pub(crate) max_parallel: usize,
    pub(crate) compensate_on_failure: bool,
}

impl Workflow {
    /// An empty workflow called `name`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            nodes: vec![],
            max_parallel: 8,
            compensate_on_failure: false,
        }
    }

    /// Its name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Adds a node.
    pub fn node(mut self, node: Node) -> Self {
        self.nodes.push(node);
        self
    }

    /// Nodes that may run at the same time (default 8).
    pub fn max_parallel(mut self, n: usize) -> Self {
        self.max_parallel = n.max(1);
        self
    }

    /// When a node fails, undo the nodes that already succeeded, newest first (the saga pattern),
    /// using their `compensate` functions.
    pub fn compensate_on_failure(mut self) -> Self {
        self.compensate_on_failure = true;
        self
    }

    /// Node ids, in the order they were added.
    pub fn node_ids(&self) -> Vec<&str> {
        self.nodes.iter().map(|n| n.id.as_str()).collect()
    }

    /// Checks for duplicate ids, unknown dependencies and cycles.
    pub fn validate(&self) -> Result<()> {
        if self.nodes.is_empty() {
            return Err(WorkflowError::Invalid("the workflow has no nodes".into()));
        }
        let mut ids = BTreeSet::new();
        for n in &self.nodes {
            if n.id.is_empty() || !ids.insert(n.id.as_str()) {
                return Err(WorkflowError::Invalid(format!(
                    "node id `{}` is empty or used twice",
                    n.id
                )));
            }
        }
        for n in &self.nodes {
            for d in &n.deps {
                if !ids.contains(d.as_str()) {
                    return Err(WorkflowError::Invalid(format!(
                        "node `{}` depends on unknown node `{d}`",
                        n.id
                    )));
                }
                if d == &n.id {
                    return Err(WorkflowError::Invalid(format!(
                        "node `{}` depends on itself",
                        n.id
                    )));
                }
            }
        }
        // Kahn's algorithm: whatever cannot be ordered is in a cycle
        let mut indegree: HashMap<&str, usize> = self
            .nodes
            .iter()
            .map(|n| (n.id.as_str(), n.deps.len()))
            .collect();
        let mut queue: Vec<&str> = indegree
            .iter()
            .filter(|(_, d)| **d == 0)
            .map(|(k, _)| *k)
            .collect();
        let mut seen = 0;
        while let Some(id) = queue.pop() {
            seen += 1;
            for n in self.nodes.iter().filter(|n| n.deps.iter().any(|d| d == id)) {
                let e = indegree
                    .get_mut(n.id.as_str())
                    .expect("every node is indexed");
                *e -= 1;
                if *e == 0 {
                    queue.push(n.id.as_str());
                }
            }
        }
        if seen != self.nodes.len() {
            let mut stuck: Vec<_> = indegree
                .iter()
                .filter(|(_, d)| **d > 0)
                .map(|(k, _)| *k)
                .collect();
            stuck.sort();
            return Err(WorkflowError::Invalid(format!(
                "the workflow has a cycle involving {}",
                stuck.join(", ")
            )));
        }
        Ok(())
    }

    pub(crate) fn find(&self, id: &str) -> Option<&Node> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// A node and everything downstream of it.
    pub fn downstream_of(&self, id: &str) -> BTreeSet<String> {
        let mut out = BTreeSet::from([id.to_string()]);
        loop {
            let before = out.len();
            for n in &self.nodes {
                if n.deps.iter().any(|d| out.contains(d)) {
                    out.insert(n.id.clone());
                }
            }
            if out.len() == before {
                return out;
            }
        }
    }

    pub(crate) fn fresh_state(&self, run_id: String, inputs: serde_json::Value) -> WorkflowState {
        WorkflowState {
            run_id,
            workflow: self.name.clone(),
            inputs,
            status: WorkflowStatus::Running,
            nodes: self
                .nodes
                .iter()
                .map(|n| (n.id.clone(), NodeState::pending()))
                .collect::<BTreeMap<_, _>>(),
            completion_order: vec![],
            compensated: vec![],
        }
    }

    /// Rewinds a run to just before `node`: that node and everything after it forgets its result and
    /// will run again on resume. Results of unrelated branches are kept. The run is left `Paused`.
    pub fn rollback(&self, state: &mut WorkflowState, node: &str) -> Result<()> {
        if self.find(node).is_none() {
            return Err(WorkflowError::State(format!("there is no node `{node}`")));
        }
        let affected = self.downstream_of(node);
        for id in &affected {
            state.nodes.insert(id.clone(), NodeState::pending());
        }
        state.completion_order.retain(|id| !affected.contains(id));
        state.compensated.retain(|id| !affected.contains(id));
        state.status = WorkflowStatus::Paused;
        Ok(())
    }
}

impl NodeStatus {
    pub(crate) fn succeeded(&self) -> bool {
        matches!(self, NodeStatus::Succeeded)
    }
}
