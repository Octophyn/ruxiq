use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_agent::{Guard, Observer};
use ruxiq_models::llm::LLM;
use ruxiq_tools::Tool;

use crate::manifest::Manifest;

/// What a plugin hands to the host while loading.
#[derive(Default)]
pub struct Registrar {
    pub(crate) tools: Vec<Arc<dyn Tool>>,
    pub(crate) models: Vec<(String, Arc<dyn LLM>)>,
    pub(crate) observers: Vec<Arc<dyn Observer>>,
    pub(crate) guards: Vec<Arc<dyn Guard>>,
}

impl Registrar {
    /// A tool agents can use.
    pub fn tool(&mut self, tool: Arc<dyn Tool>) -> &mut Self {
        self.tools.push(tool);
        self
    }

    /// A model, reachable in configuration as `provider = "catalog"`, `model = "<name>"`.
    pub fn model(&mut self, name: impl Into<String>, llm: Arc<dyn LLM>) -> &mut Self {
        self.models.push((name.into(), llm));
        self
    }

    /// Something that watches every agent's events (metrics, audit logs).
    pub fn observer(&mut self, o: Arc<dyn Observer>) -> &mut Self {
        self.observers.push(o);
        self
    }

    /// A guardrail the host may add to agents.
    pub fn guard(&mut self, g: Arc<dyn Guard>) -> &mut Self {
        self.guards.push(g);
        self
    }
}

/// An extension: a bundle of tools, models, observers and guards with a name, a version and requirements.
///
/// In-process plugins implement this trait (a data connector for your database, an organisation's
/// guardrails). Plugins written in any language, or untrusted ones, run as separate processes: see
/// [`ProcessPlugin`](crate::ProcessPlugin).
#[async_trait]
pub trait Plugin: Send + Sync {
    /// The plugin's identity and needs.
    fn manifest(&self) -> Manifest;

    /// Called once when the plugin loads. Fail with a reason if it cannot start (a missing credential, an
    /// unreachable service); nothing it registered is kept.
    async fn register(&self, registrar: &mut Registrar) -> Result<(), String>;

    /// Called when the plugin is unloaded or the host shuts down. Does nothing by default.
    async fn shutdown(&self) {}
}
