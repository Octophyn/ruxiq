//! Claims made by modules/cli.md, against the real `ruxiq` binary.
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::OnceLock;

use ruxiq_testkit::ModelServer;

/// `ruxiq init` plus an agent `tester` that talks to a stand-in model server.
fn init(d: &PathBuf) -> Output {
    static SERVER: OnceLock<ModelServer> = OnceLock::new();
    let url = SERVER.get_or_init(|| ModelServer::start().unwrap()).base_url();
    let o = run(d, &["init"]);
    let path = d.join("ruxiq.toml");
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(path, format!("{text}\n[agents.tester.model]\nprovider = \"openai\"\nmodel = \"any\"\napi_key = \"k\"\nbase_url = \"{url}\"\n[agents.tester.tools.files]\nroot = \".\"\n")).unwrap();
    o
}

fn bin() -> PathBuf {
    PathBuf::from(std::env::var("RUXIQ_REPO").expect("set by check_samples.py")).join("target/debug/ruxiq")
}
fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("cli-claims-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}
fn run(d: &PathBuf, args: &[&str]) -> Output {
    Command::new(bin()).args(args).current_dir(d).env_remove("RUXIQ_CONFIG").output().unwrap()
}
fn out(o: &Output) -> String { format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)) }

#[test]
fn init_check_agents_new_and_run() {
    let d = dir("init");
    let o = init(&d);
    assert!(o.status.success(), "{}", out(&o));
    assert!(d.join("ruxiq.toml").exists());
    assert!(run(&d, &["check"]).status.success());
    let agents = out(&run(&d, &["agents"]));
    assert!(agents.contains("assistant") && agents.contains("tester"), "{agents}");

    // the stand-in model repeats plain text and turns /call into a tool call
    std::fs::write(d.join("hello.txt"), "greetings from the file").unwrap();
    let o = run(&d, &["run", "tester", "hello there"]);
    assert!(o.status.success());
    assert!(out(&o).contains("reply: hello there"), "{}", out(&o));
    let o = run(&d, &["run", "tester", r#"/call read_file {"path": "hello.txt"}"#]);
    assert!(out(&o).contains("greetings from the file"), "{}", out(&o));
    let o = run(&d, &["run", "tester", r#"/call read_file {"path": "../etc/passwd"}"#]);
    assert!(!out(&o).contains("root:"), "confined tools stay confined through the CLI");

    // --json prints the report
    let o = run(&d, &["run", "tester", "hi", "--json"]);
    let stdout = String::from_utf8_lossy(&o.stdout).to_string();
    let v: serde_json::Value = serde_json::from_str(stdout.lines().last().unwrap()).unwrap_or_else(|e| panic!("{e}: {}", out(&o)));
    assert_eq!(v["status"], serde_json::json!({"status": "completed"}));

    // new agent / workflow append validated blocks
    assert!(run(&d, &["new", "agent", "researcher", "--model", "llama3.2"]).status.success());
    assert!(run(&d, &["new", "workflow", "triage", "--agent", "assistant"]).status.success());
    assert!(out(&run(&d, &["agents"])).contains("researcher"));
    let listed = out(&run(&d, &["workflow", "list"]));
    assert!(listed.contains("triage"), "{listed}");
    assert!(!run(&d, &["new", "agent", "researcher"]).status.success(), "adding a duplicate fails and leaves the file valid");
    assert!(run(&d, &["check"]).status.success());
}

#[test]
fn exit_codes_distinguish_errors_from_incomplete_runs() {
    let d = dir("codes");
    // no config at all: an error (2)
    let o = run(&d, &["check"]);
    assert_eq!(o.status.code(), Some(2), "{}", out(&o));
    assert!(init(&d).status.success());
    // unknown agent: an error (2)
    assert_eq!(run(&d, &["run", "ghost", "x"]).status.code(), Some(2));
    // a run whose model cannot be reached ends Failed -> exit code 1 (nothing listens on port 1)
    let o = Command::new(bin()).args(["run", "assistant", "hello"]).current_dir(&d).env("RUXIQ__AGENTS__ASSISTANT__MODEL__PORT", "1").output().unwrap();
    assert_eq!(o.status.code(), Some(1), "{}", out(&o));
    // a tool that needs approval with nobody to ask is declined, the model is told, and the run still completes (0)
    std::fs::write(d.join("ruxiq.toml"), format!("{}\n[agents.tester.approval]\nrequire = [\"list_dir\"]\n", std::fs::read_to_string(d.join("ruxiq.toml")).unwrap())).unwrap();
    let o = Command::new(bin()).args(["run", "tester", r#"/call list_dir {"path": "."}"#]).current_dir(&d).stdin(std::process::Stdio::null()).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", out(&o));
    assert!(out(&o).contains("Denied"), "{}", out(&o));
    // --yes approves everything
    let o = Command::new(bin()).args(["run", "tester", r#"/call list_dir {"path": "."}"#, "--yes"]).current_dir(&d).stdin(std::process::Stdio::null()).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", out(&o));
    assert!(!out(&o).contains("Denied"), "{}", out(&o));
}

#[test]
fn a_bad_config_is_reported_with_the_key() {
    let d = dir("bad");
    init(&d);
    let text = std::fs::read_to_string(d.join("ruxiq.toml")).unwrap().replace("max_steps = 8", "max_stepz = 8");
    std::fs::write(d.join("ruxiq.toml"), text).unwrap();
    let o = run(&d, &["check"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(out(&o).contains("max_stepz"), "{}", out(&o));
}

#[test]
fn config_discovery_order_and_env_override() {
    let d = dir("disc");
    init(&d);
    std::fs::copy(d.join("ruxiq.toml"), d.join("other.toml")).unwrap();
    let o = Command::new(bin()).args(["agents"]).current_dir(&d).env("RUXIQ_CONFIG", d.join("other.toml")).output().unwrap();
    assert!(o.status.success() && out(&o).contains("assistant"));
    // environment overrides on any key
    let o = Command::new(bin()).args(["agents"]).current_dir(&d).env("RUXIQ__AGENTS__ASSISTANT__LIMITS__MAX_STEPS", "3").output().unwrap();
    assert!(o.status.success(), "{}", out(&o));
}

#[test]
fn serve_requires_an_auth_choice() {
    let d = dir("serve");
    init(&d);
    let o = Command::new(bin()).args(["serve", "--addr", "127.0.0.1:0"]).current_dir(&d).env_remove("RUXIQ_API_KEY").output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(out(&o).contains("RUXIQ_API_KEY") && out(&o).contains("--no-auth"), "{}", out(&o));
    let o = Command::new(bin()).args(["serve", "--addr", "127.0.0.1:0", "--oidc-issuer", "https://x.invalid"]).current_dir(&d).env_remove("RUXIQ_API_KEY").output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(out(&o).contains("--audience"), "--oidc-issuer needs --audience: {}", out(&o));
}

#[test]
fn serve_runs_http_a2a_and_grpc_with_one_api_key() {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    let d = dir("live");
    init(&d);
    // pick free ports
    let free = || std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let (http, grpc) = (free(), free());
    let mut child = Command::new(bin())
        .args(["serve", "--addr", &format!("127.0.0.1:{http}"), "--grpc-addr", &format!("127.0.0.1:{grpc}"), "--a2a", "--require-permission", "agents:{agent}:run"])
        .current_dir(&d).env("RUXIQ_API_KEY", "claims-key").stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
    let request = |req: String| -> String {
        let t0 = Instant::now();
        loop {
            if let Ok(mut s) = TcpStream::connect(("127.0.0.1", http)) {
                s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
                s.write_all(req.as_bytes()).unwrap();
                let mut buf = String::new();
                let _ = s.read_to_string(&mut buf);
                return buf;
            }
            assert!(t0.elapsed() < Duration::from_secs(20), "server did not start");
            std::thread::sleep(Duration::from_millis(100));
        }
    };
    let get = |path: &str, key: Option<&str>| request(format!("GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n{}\r\n", key.map(|k| format!("Authorization: Bearer {k}\r\n")).unwrap_or_default()));
    assert!(get("/healthz", None).contains("200 OK"));
    assert!(get("/v1/agents", None).contains("401"), "no key, no access");
    assert!(get("/v1/agents", Some("wrong")).contains("401"));
    let agents = get("/v1/agents", Some("claims-key"));
    assert!(agents.contains("assistant") && agents.contains("tester"), "{agents}");
    let body = r#"{"input":"hello"}"#;
    let run_resp = request(format!("POST /v1/agents/tester/run HTTP/1.1\r\nHost: x\r\nConnection: close\r\nAuthorization: Bearer claims-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
    assert!(run_resp.contains("reply: hello"), "{run_resp}");
    let card = get("/a2a/tester/.well-known/agent-card.json", None);
    assert!(card.contains("200 OK") && card.contains("\"name\""), "A2A cards are public: {card}");
    assert!(get("/metrics", Some("claims-key")).contains("ruxiq_runs_started_total"));
    assert!(get("/v1/agents/tester/runs/run_x", Some("claims-key")).contains("501"), "without a [store] section there is no run store: run lookup answers 501");
    assert!(TcpStream::connect(("127.0.0.1", grpc)).is_ok(), "gRPC is listening");
    let _ = child.kill();
    let _ = child.wait();
}
