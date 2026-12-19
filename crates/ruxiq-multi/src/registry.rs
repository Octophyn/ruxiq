use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use ruxiq_agent::Agent;
use serde::Serialize;

use crate::agent_tool::AgentTool;

/// What an agent is for, so others can find it.
#[derive(Debug, Clone, Serialize)]
pub struct AgentCard {
    /// The agent's unique name.
    pub name: String,
    /// What it does.
    pub description: String,
    /// Keywords others search for.
    pub capabilities: Vec<String>,
}

struct Entry {
    card: AgentCard,
    agent: Arc<Agent>,
}

/// A directory of agents by name and capability. Cheap to clone and share.
#[derive(Clone, Default)]
pub struct AgentRegistry {
    agents: Arc<RwLock<BTreeMap<String, Entry>>>,
}

impl AgentRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds or replaces an agent.
    pub fn register(
        &self,
        name: impl Into<String>,
        description: impl Into<String>,
        capabilities: impl IntoIterator<Item = impl Into<String>>,
        agent: Arc<Agent>,
    ) {
        let name = name.into();
        let card = AgentCard {
            name: name.clone(),
            description: description.into(),
            capabilities: capabilities.into_iter().map(Into::into).collect(),
        };
        self.agents
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name, Entry { card, agent });
    }

    /// Removes the agent `name`; true if it was there.
    pub fn remove(&self, name: &str) -> bool {
        self.agents
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(name)
            .is_some()
    }

    /// The agent `name`.
    pub fn get(&self, name: &str) -> Option<Arc<Agent>> {
        self.agents
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .map(|e| e.agent.clone())
    }

    /// The cards of every agent, by name.
    pub fn cards(&self) -> Vec<AgentCard> {
        self.agents
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|e| e.card.clone())
            .collect()
    }

    /// Agents that declare the capability.
    pub fn with_capability(&self, capability: &str) -> Vec<AgentCard> {
        self.cards()
            .into_iter()
            .filter(|c| {
                c.capabilities
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(capability))
            })
            .collect()
    }

    /// An agent as a tool, described by its card.
    pub fn as_tool(&self, name: &str) -> Option<AgentTool> {
        let g = self.agents.read().unwrap_or_else(|e| e.into_inner());
        let e = g.get(name)?;
        Some(AgentTool::new(
            e.card.name.clone(),
            e.card.description.clone(),
            e.agent.clone(),
        ))
    }
}
