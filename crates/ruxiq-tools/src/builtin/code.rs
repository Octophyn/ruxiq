use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::sandbox::{self, Isolation, Limits, Outcome};
use crate::{Risk, Tool, ToolContext, ToolError, ToolOutput, ToolSpec, schema_of};

#[derive(Deserialize, JsonSchema)]
struct CodeArgs {
    /// The program text to run.
    code: String,
}

/// Runs code a model wrote, in a sandbox: Python, shell or Node. Marked `Dangerous`.
///
/// It refuses to run unless the machine offers real isolation (bubblewrap or a network namespace) or you
/// accept the weaker mode with [`allow_weak_isolation`](Self::allow_weak_isolation). See [`sandbox`](super::sandbox)
/// for what each level guarantees.
pub struct CodeTool {
    spec: ToolSpec,
    interpreter: String,
    args: Vec<String>,
    limits: Limits,
    allow_weak: bool,
}

impl CodeTool {
    fn with(name: &str, desc: &str, interpreter: &str, args: &[&str]) -> Self {
        let mut spec = ToolSpec::new(name, desc, schema_of::<CodeArgs>());
        spec.risk = Risk::Dangerous;
        spec.tags = vec!["code".into(), "execute".into()];
        spec.timeout_ms = Some(30_000);
        Self {
            spec,
            interpreter: interpreter.into(),
            args: args.iter().map(|s| s.to_string()).collect(),
            limits: Limits::default(),
            allow_weak: false,
        }
    }

    /// Python 3 in isolated mode (`-I`): no user site packages, no environment influence.
    pub fn python() -> Self {
        Self::with(
            "run_python",
            "Runs Python code and returns what it printed. No network or files outside a scratch directory. Print results to see them.",
            "python3",
            &["-I", "-"],
        )
    }

    /// A POSIX shell (`sh`).
    pub fn shell() -> Self {
        Self::with(
            "run_shell_script",
            "Runs a POSIX shell script and returns its output. No network or files outside a scratch directory.",
            "sh",
            &["-s"],
        )
    }

    /// JavaScript with Node.js.
    pub fn node() -> Self {
        Self::with(
            "run_javascript",
            "Runs JavaScript (Node.js) and returns what it printed. No network or files outside a scratch directory.",
            "node",
            &["-"],
        )
    }

    /// Replaces the resource limits.
    pub fn limits(mut self, limits: Limits) -> Self {
        self.spec.timeout_ms =
            Some((limits.timeout + std::time::Duration::from_secs(2)).as_millis() as u64);
        self.limits = limits;
        self
    }

    /// Accept running with only resource limits when neither bubblewrap nor user namespaces exist.
    /// Code can then read files and (unless the host blocks it) use the network.
    pub fn allow_weak_isolation(mut self) -> Self {
        self.allow_weak = true;
        self
    }
}

pub(crate) fn render(o: &Outcome) -> String {
    let mut text = format!(
        "exit status: {}\n",
        o.exit_code
            .map_or("killed by a signal (a resource limit?)".to_string(), |c| c
                .to_string())
    );
    if !o.stdout.is_empty() {
        text.push_str(&format!("stdout:\n{}\n", o.stdout));
    }
    if !o.stderr.is_empty() {
        text.push_str(&format!("stderr:\n{}\n", o.stderr));
    }
    text
}

#[async_trait]
impl Tool for CodeTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, _ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        let a: CodeArgs =
            serde_json::from_value(input).map_err(|e| ToolError::InvalidInput(e.to_string()))?;
        let isolation = sandbox::detect().await;
        // network is the one thing weak modes cannot take away, so asking for none requires at least `Unshare`
        if isolation == Isolation::Limits && !self.allow_weak {
            return Err(ToolError::Denied("this machine offers no sandbox (install bubblewrap, or enable user namespaces); refusing to run code unsandboxed".into()));
        }
        let outcome = sandbox::run(
            isolation,
            &self.limits,
            &self.interpreter,
            &self.args,
            a.code.as_bytes(),
        )
        .await?;
        Ok(ToolOutput::text(render(&outcome)))
    }
}

/// Runs code in a container (Docker or Podman): no network, read-only root, no privileges, dropped
/// capabilities, memory/CPU/process limits, an unprivileged user. Stronger than the process sandbox
/// when you can run containers; the image decides which languages exist.
pub struct ContainerTool {
    spec: ToolSpec,
    runtime: String,
    image: String,
    command: Vec<String>,
    memory: String,
    cpus: String,
    pids: u32,
    network: bool,
    timeout: std::time::Duration,
    max_output: usize,
}

impl ContainerTool {
    /// `runtime` is `docker` or `podman`; `command` reads the program from standard input
    /// (for example `["python3", "-I", "-"]`).
    pub fn new(
        runtime: impl Into<String>,
        image: impl Into<String>,
        command: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        let mut spec = ToolSpec::new(
            "run_in_container",
            "Runs code in an isolated container and returns its output. No network.",
            schema_of::<CodeArgs>(),
        );
        spec.risk = Risk::Dangerous;
        spec.tags = vec!["code".into(), "container".into()];
        spec.timeout_ms = Some(60_000);
        Self {
            spec,
            runtime: runtime.into(),
            image: image.into(),
            command: command.into_iter().map(Into::into).collect(),
            memory: "512m".into(),
            cpus: "1".into(),
            pids: 128,
            network: false,
            timeout: std::time::Duration::from_secs(30),
            max_output: 64 * 1024,
        }
    }

    /// Renames the tool (default `run_in_container`).
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.spec.name = name.into();
        self
    }

    /// Memory cap in the engine's syntax (default `512m`).
    pub fn memory(mut self, m: impl Into<String>) -> Self {
        self.memory = m.into();
        self
    }

    /// CPU cap in the engine's syntax (default `1`).
    pub fn cpus(mut self, c: impl Into<String>) -> Self {
        self.cpus = c.into();
        self
    }

    /// Gives the container network access (default off).
    pub fn network(mut self, on: bool) -> Self {
        self.network = on;
        self
    }

    /// Longest a run may take (default 30 s).
    pub fn timeout(mut self, t: std::time::Duration) -> Self {
        self.timeout = t;
        self.spec.timeout_ms = Some((t + std::time::Duration::from_secs(10)).as_millis() as u64);
        self
    }

    /// The `run` arguments, so the policy can be inspected and tested without a container engine.
    pub fn run_args(&self) -> Vec<String> {
        let mut a: Vec<String> = [
            "run",
            "--rm",
            "-i",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            "65534:65534",
            "--tmpfs",
            "/tmp:rw,size=64m",
            "--workdir",
            "/tmp",
        ]
        .map(String::from)
        .to_vec();
        a.extend([
            "--memory".into(),
            self.memory.clone(),
            "--cpus".into(),
            self.cpus.clone(),
            "--pids-limit".into(),
            self.pids.to_string(),
        ]);
        a.extend([
            "--network".into(),
            if self.network {
                "bridge".into()
            } else {
                "none".into()
            },
        ]);
        a.push(self.image.clone());
        a.extend(self.command.iter().cloned());
        a
    }
}

#[async_trait]
impl Tool for ContainerTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, _ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        use std::process::Stdio;
        use tokio::io::AsyncWriteExt;
        let a: CodeArgs =
            serde_json::from_value(input).map_err(|e| ToolError::InvalidInput(e.to_string()))?;
        let mut child = tokio::process::Command::new(&self.runtime)
            .args(self.run_args())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| ToolError::failed(format!("could not start `{}`: {e}", self.runtime)))?;
        let mut sin = child.stdin.take().unwrap();
        let code = a.code.into_bytes();
        let max = self.max_output;
        let fut = async {
            let feed = async move {
                let _ = sin.write_all(&code).await;
                let _ = sin.shutdown().await;
            };
            let out = child.stdout.take().unwrap();
            let err = child.stderr.take().unwrap();
            let read = |mut r: Box<dyn tokio::io::AsyncRead + Unpin + Send>| async move {
                use tokio::io::AsyncReadExt;
                let mut b = Vec::new();
                let _ = (&mut r).take(max as u64).read_to_end(&mut b).await;
                let _ = tokio::io::copy(&mut r, &mut tokio::io::sink()).await;
                b
            };
            let (_, o, e, st) =
                tokio::join!(feed, read(Box::new(out)), read(Box::new(err)), child.wait());
            (o, e, st)
        };
        let (o, e, st) = tokio::time::timeout(self.timeout, fut)
            .await
            .map_err(|_| ToolError::Timeout(self.timeout))?;
        let st = st.map_err(|e| ToolError::failed(e.to_string()))?;
        let outcome = Outcome {
            exit_code: st.code(),
            stdout: String::from_utf8_lossy(&o).into_owned(),
            stderr: String::from_utf8_lossy(&e).into_owned(),
            isolation: Isolation::Bubblewrap,
        };
        Ok(ToolOutput::text(render(&outcome)))
    }
}
