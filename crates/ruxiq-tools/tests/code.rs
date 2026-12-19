#![cfg(feature = "code")]

use std::time::Duration;

use ruxiq_tools::builtin::sandbox::{self, Isolation, Limits};
use ruxiq_tools::builtin::{CodeTool, ContainerTool};
use ruxiq_tools::{Tool, ToolContext, ToolError};
use serde_json::json;

async fn run(tool: &CodeTool, code: &str) -> Result<String, ToolError> {
    tool.call(&ToolContext::default(), json!({"code": code}))
        .await
        .map(|o| o.to_model_text())
}

fn python() -> CodeTool {
    CodeTool::python().allow_weak_isolation()
}

#[tokio::test]
async fn code_runs_and_reports_output_and_exit_status() {
    let out = run(&python(), "print('hello', 6 * 7)").await.unwrap();
    assert!(
        out.contains("exit status: 0") && out.contains("hello 42"),
        "{out}"
    );
    let out = run(
        &python(),
        "import sys; print('oops', file=sys.stderr); sys.exit(3)",
    )
    .await
    .unwrap();
    assert!(
        out.contains("exit status: 3") && out.contains("stderr:\noops"),
        "{out}"
    );
    let out = run(&python(), "raise ValueError('bad')").await.unwrap();
    assert!(out.contains("ValueError: bad"), "{out}");
    let sh = CodeTool::shell().allow_weak_isolation();
    assert!(run(&sh, "echo $((2+3))").await.unwrap().contains("\n5\n"));
}

#[tokio::test(flavor = "multi_thread")]
async fn runaway_programs_are_stopped() {
    let limits = {
        let mut v = Limits::default();
        v.timeout = Duration::from_secs(1);
        v.cpu_secs = 30;
        v
    };
    let tool = CodeTool::python().limits(limits).allow_weak_isolation();
    let started = std::time::Instant::now();
    let err = run(&tool, "while True: pass").await.unwrap_err();
    assert!(matches!(err, ToolError::Timeout(_)), "{err:?}");
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[tokio::test]
async fn memory_hogs_fail() {
    let tool = CodeTool::python()
        .limits({
            let mut v = Limits::default();
            v.memory_mb = 128;
            v
        })
        .allow_weak_isolation();
    let out = run(
        &tool,
        "x = bytearray(1024 * 1024 * 1024); print('allocated')",
    )
    .await
    .unwrap();
    assert!(
        !out.contains("allocated") && !out.contains("exit status: 0"),
        "{out}"
    );
}

#[tokio::test]
async fn output_is_capped() {
    let tool = CodeTool::python()
        .limits({
            let mut v = Limits::default();
            v.max_output = 1000;
            v
        })
        .allow_weak_isolation();
    let out = run(&tool, "print('x' * 1_000_000)").await.unwrap();
    assert!(out.len() < 2000, "{} bytes", out.len());
}

#[tokio::test]
async fn the_environment_is_clean() {
    let out = run(&python(), "import os; print(sorted(os.environ))")
        .await
        .unwrap();
    for leaked in [
        "CARGO_HOME",
        "SSH_AUTH_SOCK",
        "USER",
        "LOGNAME",
        "AWS_SECRET_ACCESS_KEY",
    ] {
        assert!(!out.contains(leaked), "{leaked} leaked: {out}");
    }
}

#[tokio::test]
async fn real_isolation_hides_the_host() {
    let isolation = sandbox::detect().await;
    eprintln!("isolation available: {isolation:?}");
    if isolation == Isolation::Limits {
        return; // nothing to assert on a machine without namespaces
    }
    // the sandbox must not reach a service on the host's loopback
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let code = format!(
        "import socket\ns = socket.socket()\ns.settimeout(2)\ntry:\n    s.connect(('127.0.0.1', {port}))\n    print('CONNECTED')\nexcept Exception as e:\n    print('blocked', type(e).__name__)\n"
    );
    let out = run(&CodeTool::python(), &code).await.unwrap();
    assert!(
        out.contains("blocked") && !out.contains("CONNECTED"),
        "{out}"
    );

    if isolation == Isolation::Bubblewrap {
        let marker = std::env::temp_dir().join(format!("ruxiq_host_marker_{}", std::process::id()));
        std::fs::write(&marker, "host file").unwrap();
        let code = format!(
            "import os\nprint('sees host file:', os.path.exists({:?}))\nopen('/tmp/inside', 'w').write('x')\nprint('home:', os.environ['HOME'], os.listdir('/work'))",
            marker.display().to_string()
        );
        let out = run(&CodeTool::python(), &code).await.unwrap();
        assert!(out.contains("sees host file: False"), "{out}");
        assert!(out.contains("home: /work []"), "{out}");
        assert!(
            !std::path::Path::new("/tmp/inside").exists(),
            "writes stay inside the sandbox"
        );
        let _ = std::fs::remove_file(&marker);
        // and it cannot read the user's home directory
        let home = std::env::var("HOME").unwrap_or_else(|_| "/root".into());
        let out = run(
            &CodeTool::python(),
            &format!("import os\nprint(os.path.exists({home:?}))"),
        )
        .await
        .unwrap();
        assert!(out.contains("False"), "{out}");
    }
}

#[test]
fn the_bubblewrap_policy_is_strict_by_default_and_opens_the_network_only_on_request() {
    let scratch = std::path::Path::new("/tmp/s");
    let args = vec!["-I".to_string(), "-".to_string()];
    let strict = sandbox::command_line(
        Isolation::Bubblewrap,
        &Limits::default(),
        scratch,
        "python3",
        &args,
    );
    let joined = strict.join(" ");
    assert_eq!(strict[0], "bwrap");
    for needle in [
        "--unshare-all",
        "--die-with-parent",
        "--clearenv",
        "--bind /tmp/s /work",
        "ulimit -v 524288",
    ] {
        assert!(joined.contains(needle), "missing {needle}: {joined}");
    }
    assert!(!joined.contains("--share-net"));
    let open = sandbox::command_line(
        Isolation::Bubblewrap,
        &{
            let mut v = Limits::default();
            v.network = true;
            v
        },
        scratch,
        "python3",
        &args,
    )
    .join(" ");
    assert!(open.contains("--share-net") && open.contains("resolv.conf"));
    let weak = sandbox::command_line(
        Isolation::Unshare,
        &Limits::default(),
        scratch,
        "python3",
        &args,
    );
    assert_eq!(&weak[..3], ["unshare", "-rn", "--"]);
    assert_eq!(
        sandbox::command_line(
            Isolation::Limits,
            &Limits::default(),
            scratch,
            "python3",
            &args
        )[0],
        "sh"
    );
}

#[tokio::test]
async fn containers_get_a_locked_down_command_line() {
    let tool = ContainerTool::new(
        "podman",
        "docker.io/library/python:3-slim",
        ["python3", "-I", "-"],
    )
    .memory("256m");
    let args = tool.run_args().join(" ");
    for needle in [
        "--network none",
        "--read-only",
        "--cap-drop ALL",
        "no-new-privileges",
        "--user 65534:65534",
        "--memory 256m",
        "--pids-limit",
        "python:3-slim python3 -I -",
    ] {
        assert!(args.contains(needle), "missing {needle}: {args}");
    }
    assert!(
        ContainerTool::new("podman", "img", ["x"])
            .network(true)
            .run_args()
            .join(" ")
            .contains("--network bridge")
    );

    // a stand-in for the engine: reports its arguments and echoes the program it was fed
    let dir = std::env::temp_dir().join(format!("ruxiq_fake_engine_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let engine = dir.join("engine.sh");
    std::fs::write(&engine, "#!/bin/sh\necho \"ARGS: $*\"\ncat\n").unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&engine, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let tool = ContainerTool::new(engine.to_string_lossy(), "img", ["python3", "-"]);
    // another test thread forking while the script was open for writing makes the first exec fail with
    // "Text file busy"; that is a quirk of the test setup, so retry briefly
    let mut out = String::new();
    for _ in 0..20 {
        match tool
            .call(&ToolContext::default(), json!({"code": "print(1)"}))
            .await
        {
            Ok(o) => {
                out = o.to_model_text();
                break;
            }
            Err(e) if e.to_string().contains("Text file busy") => {
                tokio::time::sleep(Duration::from_millis(50)).await
            }
            Err(e) => panic!("{e}"),
        }
    }
    assert!(
        out.contains("ARGS: run --rm") && out.contains("print(1)"),
        "{out}"
    );
    let missing = ContainerTool::new("/no/such/engine", "img", ["x"])
        .call(&ToolContext::default(), json!({"code": "x"}))
        .await
        .unwrap_err();
    assert!(missing.to_string().contains("could not start"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_sandbox_cannot_start_more_than_max_processes() {
    if sandbox::detect().await != Isolation::Bubblewrap {
        eprintln!("skipped: needs bubblewrap");
        return;
    }
    let limits = {
        let mut v = Limits::default();
        v.timeout = Duration::from_secs(5);
        v.max_processes = 16;
        v
    };
    let tool = CodeTool::shell().limits(limits);
    // a bounded stand-in for a fork bomb: 500 background processes
    let out = run(
        &tool,
        "n=0; for i in $(seq 500); do if sleep 3 2>/dev/null & then n=$((n+1)); fi; done 2>/dev/null; echo started=$n",
    )
    .await
    .unwrap_or_else(|e| e.to_string());
    let started: usize = out
        .split("started=")
        .nth(1)
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    assert!(started < 20, "{started} processes started: {out}");
}
