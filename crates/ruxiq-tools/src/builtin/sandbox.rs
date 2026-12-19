//! Running untrusted programs with limits.
//!
//! Strongest available isolation is chosen at run time:
//! * **Bubblewrap** (`bwrap`): new mount, PID, IPC, UTS and (unless allowed) network namespaces; only
//!   system directories read-only plus a private scratch directory; dies with its parent.
//! * **Unshare** (`unshare -rn`): only removes network access.
//! * **Limits**: resource limits and a clean environment, nothing more.
//!
//! Every mode adds `ulimit` caps on memory, CPU time, file size and open files (and, with a user namespace, the
//! number of processes), a scratch working
//! directory, a cleared environment, a wall-clock timeout, and bounded output.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::ToolError;

/// How strongly a program is isolated, weakest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Isolation {
    /// Resource limits only: a program can still read files and use the network.
    Limits,
    /// Network removed, filesystem visible.
    Unshare,
    /// Private filesystem view, PID and network namespaces.
    Bubblewrap,
}

fn on_path(program: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|d| d.join(program))
            .find(|p| p.is_file())
    })
}

/// The strongest isolation this machine offers (probed once per call; cheap).
pub async fn detect() -> Isolation {
    if cfg!(target_os = "linux") {
        if on_path("bwrap").is_some() {
            // probe with the exact layout used for real runs, so "available" means "works here"
            let line = command_line(
                Isolation::Bubblewrap,
                &Limits::default(),
                &std::env::temp_dir(),
                "true",
                &[],
            );
            let args: Vec<&str> = line[1..].iter().map(String::as_str).collect();
            if probe("bwrap", &args).await {
                return Isolation::Bubblewrap;
            }
        }
        if on_path("unshare").is_some() && probe("unshare", &["-rn", "true"]).await {
            return Isolation::Unshare;
        }
    }
    Isolation::Limits
}

async fn probe(program: &str, args: &[&str]) -> bool {
    tokio::process::Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await
        .map(|s| s.success())
        .unwrap_or(false)
}

/// What a sandboxed program may use.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Limits {
    /// Wall-clock limit (default 10 s).
    pub timeout: Duration,
    /// Address space cap, MB.
    pub memory_mb: u64,
    /// CPU seconds (default 10).
    pub cpu_secs: u64,
    /// Largest file it may write, MB (default 16).
    pub max_file_mb: u64,
    /// Open files (default 64).
    pub max_open_files: u64,
    /// Processes and threads the program may have at once (default 64), so a fork bomb stops there. Applied in the
    /// `Bubblewrap` mode and in `Unshare` mode without network, whose user namespace makes the count the sandbox's
    /// own; otherwise it would count every process of the user, so it is not set.
    pub max_processes: u64,
    /// Network access (default off).
    pub network: bool,
    /// Bytes of each of stdout and stderr kept.
    pub max_output: usize,
    /// Extra host paths made visible read-only inside a Bubblewrap sandbox, at the same path
    /// (for example the directory a plugin lives in).
    pub read_only_paths: Vec<PathBuf>,
    /// Environment variables set for the program (the environment is otherwise cleared).
    pub env: Vec<(String, String)>,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(10),
            memory_mb: 512,
            cpu_secs: 10,
            max_file_mb: 16,
            max_open_files: 64,
            max_processes: 64,
            network: false,
            max_output: 64 * 1024,
            read_only_paths: vec![],
            env: vec![],
        }
    }
}

/// How a sandboxed run ended.
#[derive(Debug, Clone)]
pub struct Outcome {
    /// The exit code; `None` if it was killed.
    pub exit_code: Option<i32>,
    /// What it printed, cut to the limit.
    pub stdout: String,
    /// Its errors, cut to the limit.
    pub stderr: String,
    /// The isolation it ran with.
    pub isolation: Isolation,
}

/// The shell prologue that applies resource limits, then runs the program with its arguments.
fn limited(isolation: Isolation, l: &Limits) -> String {
    // inside a user namespace the process count is the sandbox's own (see `Limits::max_processes`)
    let own_namespace = match isolation {
        Isolation::Bubblewrap => true,
        // `unshare -rn` is added only when the network is off
        Isolation::Unshare => !l.network,
        Isolation::Limits => false,
    };
    let processes = if own_namespace {
        // bash calls this limit `-u`, dash (`sh` on Debian and Ubuntu) and busybox `-p`. A hard limit that is already
        // as low is fine; with no limit at all the program must not run.
        let n = l.max_processes.max(1);
        format!(
            "ulimit -u {n} 2>/dev/null || ulimit -p {n} 2>/dev/null || \
             [ \"$(ulimit -H -u 2>/dev/null || ulimit -H -p 2>/dev/null)\" -le {n} ] 2>/dev/null || \
             {{ echo 'sandbox: cannot limit the number of processes' >&2; exit 126; }}; "
        )
    } else {
        String::new()
    };
    format!(
        "{processes}ulimit -v {}; ulimit -t {}; ulimit -f {}; ulimit -n {}; exec \"$@\"",
        l.memory_mb * 1024,
        l.cpu_secs,
        l.max_file_mb * 2048, // 512-byte blocks
        l.max_open_files
    )
}

/// The command line that runs `program args...` under `isolation`, with `scratch` as the working directory.
pub fn command_line(
    isolation: Isolation,
    l: &Limits,
    scratch: &Path,
    program: &str,
    args: &[String],
) -> Vec<String> {
    let mut inner: Vec<String> = vec![
        "sh".into(),
        "-c".into(),
        limited(isolation, l),
        "sh".into(),
        program.into(),
    ];
    inner.extend(args.iter().cloned());
    match isolation {
        Isolation::Limits => inner,
        Isolation::Unshare => {
            let mut v: Vec<String> = vec![];
            if !l.network {
                v.extend(["unshare".into(), "-rn".into(), "--".into()]);
            }
            v.extend(inner);
            v
        }
        Isolation::Bubblewrap => {
            let mut v: Vec<String> = vec!["bwrap".into()];
            let a = |v: &mut Vec<String>, xs: &[&str]| v.extend(xs.iter().map(|x| x.to_string()));
            for dir in [
                "/usr",
                "/bin",
                "/sbin",
                "/lib",
                "/lib64",
                "/lib32",
                "/etc/alternatives",
            ] {
                let p = Path::new(dir);
                if !p.exists() {
                    continue;
                }
                match std::fs::read_link(p) {
                    // a merged-/usr link such as /bin -> usr/bin is recreated, not bound
                    Ok(target) => a(&mut v, &["--symlink", &target.to_string_lossy(), dir]),
                    Err(_) => a(&mut v, &["--ro-bind", dir, dir]),
                }
            }
            if l.network {
                // names need resolving and certificates checking
                for f in [
                    "/etc/resolv.conf",
                    "/etc/ssl",
                    "/etc/ca-certificates",
                    "/etc/pki",
                ] {
                    if Path::new(f).exists() {
                        a(&mut v, &["--ro-bind", f, f]);
                    }
                }
            }
            a(
                &mut v,
                &["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"],
            );
            a(
                &mut v,
                &[
                    "--bind",
                    &scratch.to_string_lossy(),
                    "/work",
                    "--chdir",
                    "/work",
                ],
            );
            a(
                &mut v,
                &[
                    "--unshare-all",
                    "--die-with-parent",
                    "--new-session",
                    "--clearenv",
                ],
            );
            if l.network {
                a(&mut v, &["--share-net"]);
            }
            for p in &l.read_only_paths {
                let p = p.to_string_lossy();
                a(&mut v, &["--ro-bind", &p, &p]);
            }
            a(
                &mut v,
                &[
                    "--setenv",
                    "PATH",
                    "/usr/local/bin:/usr/bin:/bin",
                    "--setenv",
                    "HOME",
                    "/work",
                    "--setenv",
                    "LANG",
                    "C.UTF-8",
                ],
            );
            for (k, val) in &l.env {
                a(&mut v, &["--setenv", k, val]);
            }
            a(&mut v, &["--"]);
            v.extend(inner);
            v
        }
    }
}

async fn read_capped(mut r: impl tokio::io::AsyncRead + Unpin, max: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    let _ = (&mut r).take(max as u64).read_to_end(&mut buf).await;
    // keep draining so the child never blocks on a full pipe
    let _ = tokio::io::copy(&mut r, &mut tokio::io::sink()).await;
    buf
}

/// Runs `program args...` with `stdin`, enforcing `limits` under `isolation`.
pub async fn run(
    isolation: Isolation,
    limits: &Limits,
    program: &str,
    args: &[String],
    stdin: &[u8],
) -> Result<Outcome, ToolError> {
    let scratch = std::env::temp_dir().join(format!(
        "ruxiq_sbx_{}_{}",
        std::process::id(),
        SCRATCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    tokio::fs::create_dir_all(&scratch)
        .await
        .map_err(|e| ToolError::failed(format!("cannot create a scratch directory: {e}")))?;
    let result = run_in(isolation, limits, program, args, stdin, &scratch).await;
    let _ = tokio::fs::remove_dir_all(&scratch).await;
    result
}

static SCRATCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

async fn run_in(
    isolation: Isolation,
    limits: &Limits,
    program: &str,
    args: &[String],
    stdin: &[u8],
    scratch: &Path,
) -> Result<Outcome, ToolError> {
    let line = command_line(isolation, limits, scratch, program, args);
    let mut cmd = tokio::process::Command::new(&line[0]);
    cmd.args(&line[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if isolation != Isolation::Bubblewrap {
        cmd.env_clear()
            .env("PATH", "/usr/local/bin:/usr/bin:/bin")
            .env("HOME", scratch)
            .env("LANG", "C.UTF-8")
            .current_dir(scratch);
    }
    let mut child = cmd.spawn().map_err(|e| {
        ToolError::failed(format!("could not start the sandbox (`{}`): {e}", line[0]))
    })?;
    let (mut sin, out, err) = (
        child.stdin.take().unwrap(),
        child.stdout.take().unwrap(),
        child.stderr.take().unwrap(),
    );
    let input = stdin.to_vec();
    let max = limits.max_output;
    let run = async {
        let feed = async move {
            // a program that does not read its input closes the pipe early; that is not an error
            let _ = sin.write_all(&input).await;
            let _ = sin.shutdown().await;
        };
        let (_, o, e, status) = tokio::join!(
            feed,
            read_capped(out, max),
            read_capped(err, max),
            child.wait()
        );
        (o, e, status)
    };
    match tokio::time::timeout(limits.timeout, run).await {
        Err(_) => Err(ToolError::Timeout(limits.timeout)), // dropping the child kills it (and, in bwrap, its whole namespace)
        Ok((o, e, status)) => {
            let status = status.map_err(|e| ToolError::failed(e.to_string()))?;
            Ok(Outcome {
                exit_code: status.code(),
                stdout: String::from_utf8_lossy(&o).into_owned(),
                stderr: String::from_utf8_lossy(&e).into_owned(),
                isolation,
            })
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    fn run_prologue(shell: &[&str], before: &str) -> std::process::Output {
        let limits = Limits {
            max_processes: 16,
            ..Limits::default()
        };
        let script = format!("{before}{}", limited(Isolation::Bubblewrap, &limits));
        std::process::Command::new(shell[0])
            .args(&shell[1..])
            .args(["-c", &script, "sh", "cat", "/proc/self/limits"])
            .output()
            .unwrap()
    }

    #[test]
    fn the_process_limit_is_set_by_every_shell() {
        for shell in [&["sh"][..], &["bash"], &["dash"], &["busybox", "sh"]] {
            if on_path(shell[0]).is_none() {
                continue;
            }
            let o = run_prologue(shell, "");
            let out = String::from_utf8_lossy(&o.stdout);
            let line = out
                .lines()
                .find(|l| l.starts_with("Max processes"))
                .unwrap_or_else(|| panic!("{shell:?}: {}", String::from_utf8_lossy(&o.stderr)));
            let soft = line.split_whitespace().nth(2);
            assert_eq!(soft, Some("16"), "{shell:?}: {line}");
            assert!(o.stderr.is_empty(), "{shell:?}: {:?}", o.stderr);
        }
    }

    #[test]
    fn nothing_runs_when_the_process_limit_cannot_be_set() {
        let o = run_prologue(&["sh"], "ulimit() { return 2; }; ");
        assert_eq!(o.status.code(), Some(126));
        assert!(o.stdout.is_empty());
        assert!(
            String::from_utf8_lossy(&o.stderr).contains("cannot limit the number of processes")
        );
    }
}
