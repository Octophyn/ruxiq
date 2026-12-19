use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use ruxiq_tools::{Tool, ToolRegistry};

use crate::bridge::McpTool;
use crate::client::McpClient;
use crate::error::Result;

struct Entry {
    name: String,
    client: Arc<McpClient>,
    /// Names this hub registered for the server: `refresh` removes only these, never a
    /// tool that merely shares the prefix (another server's, a plugin's, a local one).
    registered: Mutex<HashSet<String>>,
}

impl Entry {
    fn registered(&self) -> std::sync::MutexGuard<'_, HashSet<String>> {
        self.registered.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Several MCP servers behind one registry. Each server's tools are named `{server}__{tool}`,
/// so two servers can offer a tool with the same name.
#[derive(Default)]
pub struct McpHub {
    servers: Vec<Entry>,
}

impl McpHub {
    /// No servers yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds the server `name`; its tools are named `{name}__{tool}`.
    pub fn add(&mut self, name: impl Into<String>, client: McpClient) -> &mut Self {
        self.servers.push(Entry {
            name: name.into(),
            client: Arc::new(client),
            registered: Mutex::new(HashSet::new()),
        });
        self
    }

    /// The client of the server `server`.
    pub fn client(&self, server: &str) -> Option<Arc<McpClient>> {
        self.servers
            .iter()
            .find(|e| e.name == server)
            .map(|e| e.client.clone())
    }

    fn prefix(name: &str) -> String {
        format!("{name}__")
    }

    /// Adds every server's tools to the registry. Returns how many.
    ///
    /// All or nothing: every name is checked first — against the registry and across servers
    /// (two servers with the same name, or names that collide once prefixed) — and on a clash
    /// nothing is registered.
    pub async fn register_all(&self, registry: &ToolRegistry) -> Result<usize> {
        let mut planned: Vec<(usize, Arc<dyn Tool>)> = vec![];
        let mut names = HashSet::new();
        for (i, e) in self.servers.iter().enumerate() {
            for tool in McpTool::all(e.client.clone(), &Self::prefix(&e.name)).await? {
                let name = tool.spec().name.clone();
                if registry.spec(&name).is_some() || !names.insert(name.clone()) {
                    return Err(crate::McpError::Protocol(format!(
                        "the tool name `{name}` (server `{}`) is already taken; nothing was registered",
                        e.name
                    )));
                }
                planned.push((i, tool));
            }
        }
        let n = planned.len();
        let mut done: Vec<String> = vec![];
        for (i, tool) in planned {
            let name = tool.spec().name.clone();
            if let Err(err) = registry.register(tool) {
                for d in &done {
                    registry.remove(d);
                }
                for e in &self.servers {
                    e.registered().retain(|r| !done.contains(r));
                }
                return Err(crate::McpError::Protocol(err.to_string()));
            }
            self.servers[i].registered().insert(name.clone());
            done.push(name);
        }
        Ok(n)
    }

    /// Re-reads the tool lists: new tools are added, changed ones updated, vanished ones removed.
    /// Only servers that announced a change are re-read, unless `force` is set.
    pub async fn refresh(&self, registry: &ToolRegistry, force: bool) -> Result<usize> {
        let mut changed = 0;
        for e in &self.servers {
            if !(force || e.client.tools_changed()) {
                continue;
            }
            let prefix = Self::prefix(&e.name);
            let fresh = McpTool::all(e.client.clone(), &prefix).await?;
            let keep: HashSet<String> = fresh.iter().map(|t| t.spec().name.clone()).collect();
            for t in fresh {
                let name = t.spec().name.clone();
                let ours = e.registered().contains(&name);
                if ours {
                    registry
                        .update(t)
                        .map_err(|err| crate::McpError::Protocol(err.to_string()))?;
                } else if registry.spec(&name).is_some() {
                    // someone else's tool: never replace it
                    tracing::warn!(server = %e.name, tool = %name, "an MCP tool name is taken by another tool; skipped");
                    continue;
                } else {
                    registry
                        .register(t)
                        .map_err(|err| crate::McpError::Protocol(err.to_string()))?;
                    e.registered().insert(name);
                }
                changed += 1;
            }
            let gone: Vec<String> = e
                .registered()
                .iter()
                .filter(|n| !keep.contains(*n))
                .cloned()
                .collect();
            for old in gone {
                registry.remove(&old);
                e.registered().remove(&old);
                changed += 1;
            }
        }
        Ok(changed)
    }

    /// Whether each server answers a ping.
    pub async fn health(&self) -> Vec<(String, bool)> {
        let mut out = vec![];
        for e in &self.servers {
            out.push((
                e.name.clone(),
                !e.client.is_closed() && e.client.ping().await.is_ok(),
            ));
        }
        out
    }
}
