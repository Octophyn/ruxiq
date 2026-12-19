use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_agent::{Guard, Observer};
use ruxiq_models::llm::LLM;
use ruxiq_tools::{Health, Tool, ToolContext, ToolError, ToolOutput, ToolRegistry, ToolSpec};
use serde::Serialize;
use serde_json::Value;

use crate::error::{PluginError, Result};
use crate::manifest::{Manifest, PLUGIN_API_VERSION, satisfies};
use crate::plugin::{Plugin, Registrar};

/// A tool under a different name (`{plugin}__{tool}`), so plugins cannot collide.
struct Namespaced {
    inner: Arc<dyn Tool>,
    spec: ToolSpec,
}

#[async_trait]
impl Tool for Namespaced {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }
    async fn call(
        &self,
        ctx: &ToolContext,
        input: Value,
    ) -> std::result::Result<ToolOutput, ToolError> {
        self.inner.call(ctx, input).await
    }
    async fn health(&self) -> Health {
        self.inner.health().await
    }
}

struct Loaded {
    plugin: Arc<dyn Plugin>,
    manifest: Manifest,
    tools: Vec<Arc<dyn Tool>>,
    models: Vec<(String, Arc<dyn LLM>)>,
    observers: Vec<Arc<dyn Observer>>,
    guards: Vec<Arc<dyn Guard>>,
    enabled: bool,
}

/// What a loaded plugin provides.
#[derive(Debug, Clone, Serialize)]
pub struct PluginInfo {
    /// The plugin's manifest.
    pub manifest: Manifest,
    /// Names of the tools it provides.
    pub tools: Vec<String>,
    /// Names of the models it provides.
    pub models: Vec<String>,
    /// Whether its components are in use (disabled plugins stay loaded but contribute nothing).
    pub enabled: bool,
}

/// Loads plugins, checks they fit together, and keeps track of what each one provides.
pub struct PluginManager {
    loaded: Vec<Loaded>,
    registry: ToolRegistry,
    namespace: bool,
}

impl Default for PluginManager {
    fn default() -> Self {
        Self::new()
    }
}

impl PluginManager {
    /// No plugins loaded.
    pub fn new() -> Self {
        Self {
            loaded: vec![],
            registry: ToolRegistry::new(),
            namespace: false,
        }
    }

    /// Prefix every plugin tool with its plugin's name (`weather__forecast`).
    pub fn namespaced(mut self, on: bool) -> Self {
        self.namespace = on;
        self
    }

    fn find(&self, name: &str) -> Option<&Loaded> {
        self.loaded.iter().find(|l| l.manifest.name == name)
    }

    /// Loads one plugin. Everything is checked before anything is kept: on any error the host is unchanged.
    pub async fn load(&mut self, plugin: Arc<dyn Plugin>) -> Result<()> {
        let manifest = plugin.manifest();
        let name = manifest.name.clone();
        if !manifest.valid_name() {
            return Err(PluginError::Failed {
                plugin: name,
                message: "plugin names use letters, digits, `-` and `_` (at most 32)".into(),
            });
        }
        if manifest.api_version != PLUGIN_API_VERSION {
            return Err(PluginError::ApiVersion {
                plugin: name,
                wanted: manifest.api_version,
                have: PLUGIN_API_VERSION,
            });
        }
        if self.find(&name).is_some() {
            return Err(PluginError::Duplicate(name));
        }
        for (dep, req) in &manifest.requires {
            let why = match self.find(dep) {
                None => Some(format!("`{dep}` is not loaded")),
                Some(l) => match satisfies(&l.manifest.version, req) {
                    Ok(true) => None,
                    Ok(false) => Some(format!("`{dep}` is version {}", l.manifest.version)),
                    Err(e) => Some(e),
                },
            };
            if let Some(why) = why {
                return Err(PluginError::Requirement {
                    plugin: name,
                    requirement: format!("{dep} {req}"),
                    why,
                });
            }
        }

        let mut registrar = Registrar::default();
        plugin
            .register(&mut registrar)
            .await
            .map_err(|message| PluginError::Failed {
                plugin: name.clone(),
                message,
            })?;

        let tools: Vec<Arc<dyn Tool>> = registrar
            .tools
            .into_iter()
            .map(|t| {
                if !self.namespace {
                    return t;
                }
                let mut spec = t.spec().clone();
                spec.name = format!("{name}__{}", spec.name);
                Arc::new(Namespaced { inner: t, spec }) as Arc<dyn Tool>
            })
            .collect();
        let mut seen = BTreeSet::new();
        for t in &tools {
            let n = &t.spec().name;
            if self.registry.spec(n).is_some() || !seen.insert(n.clone()) {
                let _ = plugin.shutdown().await;
                return Err(PluginError::Conflict {
                    plugin: name,
                    kind: "tool",
                    name: n.clone(),
                });
            }
        }
        for (m, _) in &registrar.models {
            if self
                .loaded
                .iter()
                .any(|l| l.models.iter().any(|(n, _)| n == m))
                || registrar.models.iter().filter(|(n, _)| n == m).count() > 1
            {
                let _ = plugin.shutdown().await;
                return Err(PluginError::Conflict {
                    plugin: name,
                    kind: "model",
                    name: m.clone(),
                });
            }
        }
        let mut registered: Vec<String> = vec![];
        for t in &tools {
            if let Err(e) = self.registry.register(t.clone()) {
                for n in registered {
                    self.registry.remove(&n);
                }
                let _ = plugin.shutdown().await;
                return Err(PluginError::Failed {
                    plugin: name,
                    message: e.to_string(),
                });
            }
            registered.push(t.spec().name.clone());
        }
        tracing::info!(plugin = %name, version = %manifest.version, tools = tools.len(), "plugin loaded");
        self.loaded.push(Loaded {
            plugin,
            manifest,
            tools,
            models: registrar.models,
            observers: registrar.observers,
            guards: registrar.guards,
            enabled: true,
        });
        Ok(())
    }

    /// Loads several plugins in an order that satisfies their requirements (and those already loaded).
    pub async fn load_all(&mut self, plugins: Vec<Arc<dyn Plugin>>) -> Result<()> {
        let mut pending: Vec<(Manifest, Arc<dyn Plugin>)> =
            plugins.into_iter().map(|p| (p.manifest(), p)).collect();
        while !pending.is_empty() {
            let have: BTreeSet<String> = self
                .loaded
                .iter()
                .map(|l| l.manifest.name.clone())
                .collect();
            let waiting_names: BTreeSet<String> =
                pending.iter().map(|(m, _)| m.name.clone()).collect();
            let pos = pending
                .iter()
                .position(|(m, _)| m.requires.keys().all(|d| have.contains(d)));
            match pos {
                Some(i) => {
                    let (_, p) = pending.remove(i);
                    self.load(p).await?;
                }
                None => {
                    // Nothing can go next. A requirement on something that is neither loaded nor
                    // waiting is the real cause; only when every missing plugin is itself waiting
                    // is there a cycle, which is then named in full.
                    let unmet = |m: &Manifest| {
                        m.requires
                            .keys()
                            .find(|d| !have.contains(*d) && !waiting_names.contains(*d))
                            .cloned()
                    };
                    if let Some((m, missing)) =
                        pending.iter().find_map(|(m, _)| unmet(m).map(|d| (m, d)))
                    {
                        return Err(PluginError::Requirement {
                            plugin: m.name.clone(),
                            requirement: format!("{missing} {}", m.requires[&missing]),
                            why: format!("`{missing}` is not available"),
                        });
                    }
                    let by_name: BTreeMap<&str, &Manifest> =
                        pending.iter().map(|(m, _)| (m.name.as_str(), m)).collect();
                    let first = &pending[0].0;
                    let mut path = vec![first.name.clone()];
                    let mut at = first;
                    let cycle = loop {
                        let next = at
                            .requires
                            .keys()
                            .find(|d| !have.contains(*d))
                            .cloned()
                            .unwrap_or_default();
                        if let Some(start) = path.iter().position(|n| *n == next) {
                            let mut cycle = path[start..].to_vec();
                            cycle.push(next);
                            break cycle;
                        }
                        path.push(next.clone());
                        match by_name.get(next.as_str()) {
                            Some(m) => at = m,
                            None => break path,
                        }
                    };
                    let (from, to) = (&cycle[0], &cycle[1]);
                    let requirement = by_name
                        .get(from.as_str())
                        .and_then(|m| m.requires.get(to))
                        .cloned()
                        .unwrap_or_default();
                    return Err(PluginError::Requirement {
                        plugin: from.clone(),
                        requirement: format!("{to} {requirement}"),
                        why: format!("circular requirement: {}", cycle.join(" → ")),
                    });
                }
            }
        }
        Ok(())
    }

    /// Unloads a plugin, removing what it provided. Refused while another loaded plugin requires it.
    pub async fn unload(&mut self, name: &str) -> Result<()> {
        let idx = self
            .loaded
            .iter()
            .position(|l| l.manifest.name == name)
            .ok_or_else(|| PluginError::NotLoaded(name.into()))?;
        if let Some(dep) = self
            .loaded
            .iter()
            .find(|l| l.manifest.requires.contains_key(name))
        {
            return Err(PluginError::InUse {
                plugin: name.into(),
                dependent: dep.manifest.name.clone(),
            });
        }
        let l = self.loaded.remove(idx);
        for t in &l.tools {
            self.registry.remove(&t.spec().name);
        }
        l.plugin.shutdown().await;
        Ok(())
    }

    /// Switches a plugin's tools and models off or on without unloading it.
    pub fn set_enabled(&mut self, name: &str, enabled: bool) -> Result<()> {
        let l = self
            .loaded
            .iter_mut()
            .find(|l| l.manifest.name == name)
            .ok_or_else(|| PluginError::NotLoaded(name.into()))?;
        l.enabled = enabled;
        for t in &l.tools {
            let _ = self.registry.set_enabled(&t.spec().name, enabled);
        }
        Ok(())
    }

    /// Stops every plugin, newest first.
    pub async fn shutdown(&mut self) {
        while let Some(l) = self.loaded.pop() {
            for t in &l.tools {
                self.registry.remove(&t.spec().name);
            }
            l.plugin.shutdown().await;
        }
    }

    /// What every loaded plugin provides, enabled or not.
    pub fn info(&self) -> Vec<PluginInfo> {
        self.loaded
            .iter()
            .map(|l| PluginInfo {
                manifest: l.manifest.clone(),
                tools: l.tools.iter().map(|t| t.spec().name.clone()).collect(),
                models: l.models.iter().map(|(n, _)| n.clone()).collect(),
                enabled: l.enabled,
            })
            .collect()
    }

    /// A registry holding every enabled plugin tool (cheap to clone; give it to an agent).
    pub fn registry(&self) -> ToolRegistry {
        self.registry.clone()
    }

    /// The tools of every enabled plugin.
    pub fn tools(&self) -> Vec<Arc<dyn Tool>> {
        self.loaded
            .iter()
            .filter(|l| l.enabled)
            .flat_map(|l| l.tools.iter().cloned())
            .collect()
    }

    /// The models of every enabled plugin, by name.
    pub fn models(&self) -> BTreeMap<String, Arc<dyn LLM>> {
        self.loaded
            .iter()
            .filter(|l| l.enabled)
            .flat_map(|l| l.models.iter().cloned())
            .collect()
    }

    /// The observers of every enabled plugin.
    pub fn observers(&self) -> Vec<Arc<dyn Observer>> {
        self.loaded
            .iter()
            .filter(|l| l.enabled)
            .flat_map(|l| l.observers.iter().cloned())
            .collect()
    }

    /// The guards of every enabled plugin.
    pub fn guards(&self) -> Vec<Arc<dyn Guard>> {
        self.loaded
            .iter()
            .filter(|l| l.enabled)
            .flat_map(|l| l.guards.iter().cloned())
            .collect()
    }
}
