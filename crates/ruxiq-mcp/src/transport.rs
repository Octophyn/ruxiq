use std::collections::HashMap;
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;

use crate::error::{McpError, Result};
use crate::stream::StreamTransport;

/// How JSON-RPC messages reach a server.
#[async_trait]
pub trait Transport: Send + Sync {
    /// Sends a request and waits for its answer. Dropping the returned future cancels the request.
    async fn request(&self, method: &str, params: Value, timeout: Duration) -> Result<Value>;
    /// Sends a notification, which has no answer.
    async fn notify(&self, method: &str, params: Value) -> Result<()>;
    /// Whether the connection has ended.
    fn is_closed(&self) -> bool;
    /// Whether the server said its tool list changed since last asked (clears the flag). Defaults to `false`.
    fn take_list_changed(&self) -> bool {
        false
    }
}

/// Launches an MCP server as a child process and talks to it over its stdin and stdout.
/// The process is killed when the transport is dropped.
#[non_exhaustive]
pub struct StdioConfig {
    /// The program to start.
    pub command: String,
    /// Its arguments.
    pub args: Vec<String>,
    /// Environment variables set for the server, on top of this process's environment.
    pub env: HashMap<String, String>,
    /// The working directory, when not this process's.
    pub cwd: Option<std::path::PathBuf>,
}

impl StdioConfig {
    /// Runs `command` with `args`.
    pub fn new(
        command: impl Into<String>,
        args: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self {
            command: command.into(),
            args: args.into_iter().map(Into::into).collect(),
            env: HashMap::new(),
            cwd: None,
        }
    }

    /// Sets an environment variable for the server process.
    pub fn env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(key.into(), value.into());
        self
    }

    /// Runs the server in `dir`.
    pub fn cwd(mut self, dir: impl Into<std::path::PathBuf>) -> Self {
        self.cwd = Some(dir.into());
        self
    }

    /// Starts the server process and connects to it over its standard input and output.
    pub fn spawn(&self) -> Result<StreamTransport> {
        let mut cmd = tokio::process::Command::new(&self.command);
        cmd.args(&self.args)
            .envs(&self.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(d) = &self.cwd {
            cmd.current_dir(d);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| McpError::Transport(format!("could not start `{}`: {e}", self.command)))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| McpError::Transport("no stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| McpError::Transport("no stdout".into()))?;
        if let Some(stderr) = child.stderr.take() {
            let name = self.command.clone();
            tokio::spawn(async move {
                use tokio::io::AsyncBufReadExt;
                let mut lines = tokio::io::BufReader::new(stderr).lines();
                while let Ok(Some(l)) = lines.next_line().await {
                    tracing::debug!(server = %name, "{l}");
                }
            });
        }
        Ok(StreamTransport::with_keepalive(
            stdout,
            stdin,
            Some(Box::new(KeepChild(std::sync::Mutex::new(child)))),
        ))
    }
}

struct KeepChild(#[allow(dead_code)] std::sync::Mutex<tokio::process::Child>);
