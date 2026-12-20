use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use tokio::io::AsyncReadExt;

use super::clip;
use crate::{Risk, Tool, ToolContext, ToolError, ToolOutput, ToolSpec, schema_of};

#[derive(Deserialize, JsonSchema)]
struct Args {
    /// Program name, e.g. `git`. Must be on the allow-list.
    program: String,
    /// Arguments, one per element. No shell is involved, so there is no quoting or expansion.
    #[serde(default)]
    args: Vec<String>,
}

/// Variables a program gets from the parent process by default: what programs need to find each other, locate
/// home and temporary directories, and pick a locale. None of them usually holds a secret.
const DEFAULT_INHERITED: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "TMPDIR",
    "TERM",
    // Windows: programs fail to start or find their files without these
    "SYSTEMROOT",
    "WINDIR",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "COMSPEC",
];

/// Runs allow-listed programs directly (never through a shell), in a fixed directory,
/// with a timeout and bounded output. Marked `Dangerous`, so approval policies
/// ask a person by default.
///
/// Programs start with a **cleared environment**: only `PATH`, `HOME`, the locale, temporary-directory and (on
/// Windows) system variables are passed through, so API keys and other secrets in the parent's environment never
/// reach them. Pass more with [`env`](Self::env) and [`inherit_env`](Self::inherit_env).
pub struct ShellTool {
    spec: ToolSpec,
    allowed: Vec<String>,
    cwd: Option<PathBuf>,
    timeout: Duration,
    inherit: Vec<String>,
    env: Vec<(String, String)>,
}

impl ShellTool {
    /// A `run_command` tool that may run only the `allowed` programs.
    pub fn new(allowed: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let mut spec = ToolSpec::new(
            "run_command",
            "Runs a program with arguments and returns its output and exit status.",
            schema_of::<Args>(),
        );
        spec.risk = Risk::Dangerous;
        spec.tags = vec!["shell".into(), "command".into()];
        Self {
            spec,
            allowed: allowed.into_iter().map(Into::into).collect(),
            cwd: None,
            timeout: Duration::from_secs(30),
            inherit: vec![],
            env: vec![],
        }
    }

    /// Sets `key` to `value` in every program's environment (overrides an inherited value).
    pub fn env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.push((key.into(), value.into()));
        self
    }

    /// Also passes these variables through from this process's environment, when set. Only name variables the
    /// programs need: anything passed is visible to whatever the agent runs.
    pub fn inherit_env(mut self, names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.inherit.extend(names.into_iter().map(Into::into));
        self
    }

    /// Runs commands in `dir`.
    pub fn cwd(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cwd = Some(dir.into());
        self
    }

    /// Longest a command may take (default 30 s).
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self.spec.timeout_ms = Some((timeout + Duration::from_secs(1)).as_millis() as u64);
        self
    }
}

async fn read_all(mut r: impl tokio::io::AsyncRead + Unpin) -> Vec<u8> {
    let mut buf = vec![];
    let _ = (&mut r).take(256 * 1024).read_to_end(&mut buf).await;
    // drain the rest so the child is never blocked on a full pipe
    let _ = tokio::io::copy(&mut r, &mut tokio::io::sink()).await;
    buf
}

#[async_trait]
impl Tool for ShellTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, _ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        let a: Args =
            serde_json::from_value(input).map_err(|e| ToolError::InvalidInput(e.to_string()))?;
        if a.program.contains('/') || a.program.contains('\\') || !self.allowed.contains(&a.program)
        {
            return Err(ToolError::InvalidInput(format!(
                "`{}` is not allowed; allowed programs: {}",
                a.program,
                self.allowed.join(", ")
            )));
        }
        let mut cmd = tokio::process::Command::new(&a.program);
        cmd.args(&a.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .env_clear();
        let inherited = DEFAULT_INHERITED
            .iter()
            .copied()
            .chain(self.inherit.iter().map(String::as_str));
        for name in inherited {
            if let Some(v) = std::env::var_os(name) {
                cmd.env(name, v);
            }
        }
        cmd.envs(self.env.iter().map(|(k, v)| (k, v)));
        if let Some(d) = &self.cwd {
            cmd.current_dir(d);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| ToolError::failed(format!("could not start `{}`: {e}", a.program)))?;
        let (out, err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
        let run = async {
            let (o, e, status) = tokio::join!(read_all(out), read_all(err), child.wait());
            (o, e, status)
        };
        let (o, e, status) = match tokio::time::timeout(self.timeout, run).await {
            Ok(r) => r,
            Err(_) => return Err(ToolError::Timeout(self.timeout)),
        };
        let status = status.map_err(|e| ToolError::failed(e.to_string()))?;
        let (stdout, _) = clip(&String::from_utf8_lossy(&o), 16 * 1024);
        let (stderr, _) = clip(&String::from_utf8_lossy(&e), 4 * 1024);
        let mut text = format!(
            "exit status: {}\n",
            status.code().map_or("signal".into(), |c| c.to_string())
        );
        if !stdout.is_empty() {
            text.push_str(&format!("stdout:\n{stdout}\n"));
        }
        if !stderr.is_empty() {
            text.push_str(&format!("stderr:\n{stderr}\n"));
        }
        Ok(ToolOutput::text(text))
    }
}
