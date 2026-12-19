//! Plugins that run as separate processes and speak MCP: any language, and isolated from the host.
//!
//! A plugin is a directory with a `plugin.toml`:
//!
//! ```toml
//! name = "weather"
//! version = "0.2.0"
//! description = "Forecasts"
//! permissions = ["network"]
//!
//! [requires]
//! other-plugin = ">=1.0"
//!
//! [process]
//! command = "python3"
//! args = ["./server.py"]      # paths starting ./ are relative to this directory
//! env = { API_URL = "https://api.example.com" }
//!
//! [sandbox]
//! enabled = true              # the default
//! network = true              # default false
//! memory_mb = 512
//! read_paths = []             # extra host paths made visible read-only
//! ```
//!
//! The process is started inside a Bubblewrap sandbox: only system directories and its own directory are
//! visible (read-only), it has a private scratch directory, a cleared environment and no network. The manifest
//! only *asks*: the host decides. Network access needs the plugin's name in [`ProcessOptions::grant_network`],
//! each extra read path must lie inside one of [`ProcessOptions::grant_read_paths`], and turning the sandbox off
//! (`enabled = false`) — like running where no sandbox exists — needs [`ProcessOptions::allow_unsandboxed`]. A
//! plugin asking for more than it was granted is refused before it starts. Its tools are MCP tools: `Sensitive` unless they declare
//! otherwise, named `{plugin}__{tool}`, and subject to the same validation, timeouts and approvals as any tool.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use ruxiq_mcp::{McpClient, McpTool, StdioConfig};
use ruxiq_tools::builtin::sandbox::{self, Isolation, Limits};
use serde::Deserialize;

use crate::error::{PluginError, Result};
use crate::manifest::Manifest;
use crate::plugin::{Plugin, Registrar};

/// How process plugins are run, and what the host grants them. A plugin's manifest can only ask for
/// network access, extra read paths or no sandbox; nothing is granted unless listed here.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct ProcessOptions {
    /// Run plugins without a sandbox: where the machine cannot provide one, or when a manifest sets
    /// `[sandbox] enabled = false`. They then have the host's full privileges.
    pub allow_unsandboxed: bool,
    /// Names of the plugins allowed network access (when their manifest asks for it).
    pub grant_network: Vec<String>,
    /// Host directories plugins may ask to read (`[sandbox] read_paths`); a requested path must lie inside one.
    pub grant_read_paths: Vec<PathBuf>,
}

#[derive(Deserialize)]
struct File {
    name: String,
    version: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    api_version: Option<u32>,
    #[serde(default)]
    requires: BTreeMap<String, String>,
    #[serde(default)]
    permissions: Vec<String>,
    process: ProcessSection,
    #[serde(default)]
    sandbox: SandboxSection,
}

#[derive(Deserialize)]
struct ProcessSection {
    command: String,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct SandboxSection {
    #[serde(default = "yes")]
    enabled: bool,
    #[serde(default)]
    network: bool,
    #[serde(default = "mem")]
    memory_mb: u64,
    #[serde(default)]
    read_paths: Vec<String>,
}

impl Default for SandboxSection {
    fn default() -> Self {
        Self {
            enabled: true,
            network: false,
            memory_mb: 512,
            read_paths: vec![],
        }
    }
}

fn yes() -> bool {
    true
}

fn mem() -> u64 {
    512
}

/// A plugin that is a program speaking MCP over stdio.
pub struct ProcessPlugin {
    manifest: Manifest,
    dir: PathBuf,
    process: ProcessSection,
    sandbox: SandboxSection,
    options: ProcessOptions,
    scratch: Mutex<Option<PathBuf>>,
}

impl ProcessPlugin {
    /// Reads `dir/plugin.toml`.
    pub fn from_dir(dir: impl AsRef<Path>, options: ProcessOptions) -> Result<Self> {
        let dir = std::fs::canonicalize(dir.as_ref()).map_err(|e| PluginError::Manifest {
            path: dir.as_ref().display().to_string(),
            message: e.to_string(),
        })?;
        let path = dir.join("plugin.toml");
        let fail = |m: String| PluginError::Manifest {
            path: path.display().to_string(),
            message: m,
        };
        let text = std::fs::read_to_string(&path).map_err(|e| fail(e.to_string()))?;
        let file: File = toml::from_str(&text).map_err(|e| fail(e.to_string()))?;
        let mut manifest = Manifest::new(file.name, file.version);
        manifest.description = file.description;
        manifest.requires = file.requires;
        manifest.permissions = file.permissions;
        if let Some(v) = file.api_version {
            manifest.api_version = v;
        }
        Ok(Self {
            manifest,
            dir,
            process: file.process,
            sandbox: file.sandbox,
            options,
            scratch: Mutex::new(None),
        })
    }

    /// Every subdirectory of `root` that has a `plugin.toml`, in name order.
    pub fn discover(root: impl AsRef<Path>, options: ProcessOptions) -> Result<Vec<Self>> {
        let root = root.as_ref();
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(root)
            .map_err(|e| PluginError::Manifest {
                path: root.display().to_string(),
                message: e.to_string(),
            })?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join("plugin.toml").is_file())
            .collect();
        dirs.sort();
        dirs.iter()
            .map(|d| Self::from_dir(d, options.clone()))
            .collect()
    }

    /// Paths written `./x` or `../x` (or that exist inside the plugin directory) become absolute.
    fn resolve(&self, arg: &str) -> String {
        let p = self.dir.join(arg);
        if arg.starts_with("./")
            || arg.starts_with("../")
            || (!Path::new(arg).is_absolute() && p.is_file())
        {
            p.to_string_lossy().into_owned()
        } else {
            arg.to_string()
        }
    }
}

#[async_trait]
impl Plugin for ProcessPlugin {
    fn manifest(&self) -> Manifest {
        self.manifest.clone()
    }

    async fn register(&self, r: &mut Registrar) -> std::result::Result<(), String> {
        let name = self.manifest.name.clone();
        let command = self.resolve(&self.process.command);
        let args: Vec<String> = self.process.args.iter().map(|a| self.resolve(a)).collect();

        self.check_grants()?;
        let transport = if self.sandbox.enabled {
            let isolation = sandbox::detect().await;
            if isolation != Isolation::Bubblewrap && !self.options.allow_unsandboxed {
                return Err(PluginError::Isolation { plugin: name, message: format!("the machine offers only {isolation:?} isolation; install bubblewrap or allow unsandboxed plugins") }.to_string());
            }
            if isolation == Isolation::Bubblewrap {
                let scratch = std::env::temp_dir().join(format!("ruxiq_plugin_{}_{}", self.manifest.name, std::process::id()));
                std::fs::create_dir_all(&scratch).map_err(|e| format!("cannot create a scratch directory: {e}"))?;
                *self.scratch.lock().unwrap_or_else(|e| e.into_inner()) = Some(scratch.clone());
                let mut read_only_paths = vec![self.dir.clone()];
                read_only_paths.extend(self.sandbox.read_paths.iter().map(PathBuf::from));
                let mut limits = Limits::default();
                limits.network = self.sandbox.network;
                limits.memory_mb = self.sandbox.memory_mb;
                limits.cpu_secs = 365 * 24 * 3600; // a server lives long; its time is not capped, only its memory
                limits.max_open_files = 256;
                // a server may run many threads, which count as processes
                limits.max_processes = 512;
                limits.read_only_paths = read_only_paths;
                limits.env = self.process.env.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                let line = sandbox::command_line(Isolation::Bubblewrap, &limits, &scratch, &command, &args);
                StdioConfig::new(line[0].clone(), line[1..].to_vec()).spawn()
            } else {
                self.spawn_plain(&command, &args)
            }
        } else {
            self.spawn_plain(&command, &args)
        }
        .map_err(|e| format!("cannot start the plugin process: {e}"))?;

        let client = McpClient::connect(Arc::new(transport), "ruxiq-plugin")
            .await
            .map_err(|e| format!("the plugin did not complete the MCP handshake: {e}"))?;
        for tool in McpTool::all(Arc::new(client), &format!("{}__", self.manifest.name))
            .await
            .map_err(|e| format!("cannot list the plugin's tools: {e}"))?
        {
            r.tool(tool);
        }
        Ok(())
    }

    async fn shutdown(&self) {
        if let Some(dir) = self
            .scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

impl ProcessPlugin {
    /// Refuses a manifest that asks for more than the host granted.
    fn check_grants(&self) -> std::result::Result<(), String> {
        let name = &self.manifest.name;
        let refuse = |what: String| {
            PluginError::Isolation {
                plugin: name.clone(),
                message: what,
            }
            .to_string()
        };
        if !self.sandbox.enabled && !self.options.allow_unsandboxed {
            return Err(refuse(
                "the manifest turns the sandbox off; the host has not allowed unsandboxed plugins"
                    .into(),
            ));
        }
        if self.sandbox.network && !self.options.grant_network.iter().any(|n| n == name) {
            return Err(refuse(
                "the manifest asks for network access, which the host has not granted to this plugin".into(),
            ));
        }
        let granted: Vec<PathBuf> = self
            .options
            .grant_read_paths
            .iter()
            .filter_map(|p| std::fs::canonicalize(p).ok())
            .collect();
        for wanted in &self.sandbox.read_paths {
            let inside = std::fs::canonicalize(wanted)
                .is_ok_and(|w| granted.iter().any(|g| w.starts_with(g)));
            if !inside {
                return Err(refuse(format!(
                    "the manifest asks to read `{wanted}`, which is outside the paths the host granted"
                )));
            }
        }
        Ok(())
    }

    fn spawn_plain(
        &self,
        command: &str,
        args: &[String],
    ) -> std::result::Result<ruxiq_mcp::StreamTransport, ruxiq_mcp::McpError> {
        let mut c = StdioConfig::new(command, args.to_vec()).cwd(&self.dir);
        for (k, v) in &self.process.env {
            c = c.env(k, v);
        }
        c.spawn()
    }
}
