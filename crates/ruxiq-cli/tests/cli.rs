use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use ruxiq_testkit::ModelServer;

fn ruxiq(dir: &Path) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ruxiq"));
    c.current_dir(dir)
        .env_remove("RUXIQ_CONFIG")
        .env_remove("RUXIQ_API_KEY");
    c
}

fn run(dir: &Path, args: &[&str], stdin: &str) -> Output {
    let mut child = ruxiq(dir)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(stdin.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

/// One stand-in model server for the whole test process; the binary talks to it like any OpenAI-compatible API.
fn model_url() -> String {
    static SERVER: OnceLock<ModelServer> = OnceLock::new();
    SERVER
        .get_or_init(|| ModelServer::start().unwrap())
        .base_url()
}

/// `ruxiq init`, plus an agent `tester` whose model is the stand-in server.
fn project() -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    assert!(run(d.path(), &["init"], "").status.success());
    let path = d.path().join("ruxiq.toml");
    let mut text = std::fs::read_to_string(&path).unwrap();
    text.push_str(&format!(
        "\n[agents.tester]\nsystem_prompt = \"You are a test agent.\"\n[agents.tester.model]\nprovider = \"openai\"\nmodel = \"test-model\"\napi_key = \"test-key\"\nbase_url = \"{}\"\n[agents.tester.tools.files]\nroot = \".\"\nwritable = false\n",
        model_url()
    ));
    std::fs::write(&path, text).unwrap();
    d
}

#[test]
fn init_writes_a_working_starting_point_and_will_not_overwrite_it() {
    let d = tempfile::tempdir().unwrap();
    let o = run(d.path(), &["init"], "");
    assert!(o.status.success(), "{}", err(&o));
    assert!(d.path().join("ruxiq.toml").exists());
    assert!(
        std::fs::read_to_string(d.path().join(".gitignore"))
            .unwrap()
            .contains("ruxiq.local.toml")
    );
    let again = run(d.path(), &["init"], "");
    assert_eq!(again.status.code(), Some(2));
    assert!(err(&again).contains("already exists"));
    assert!(run(d.path(), &["init", "--force"], "").status.success());
    // running init twice does not duplicate the ignore line
    assert_eq!(
        std::fs::read_to_string(d.path().join(".gitignore"))
            .unwrap()
            .matches("ruxiq.local.toml")
            .count(),
        1
    );
    let c = run(d.path(), &["check"], "");
    assert!(c.status.success(), "{}", err(&c));
    assert!(
        out(&c).contains("1 agent(s)") && out(&c).contains("agent assistant: ollama/"),
        "{}",
        out(&c)
    );
}

#[test]
fn check_points_at_the_exact_mistake() {
    let d = project();
    let path = d.path().join("ruxiq.toml");
    let text = std::fs::read_to_string(&path)
        .unwrap()
        .replace("max_steps = 8", "max_stepz = 8");
    std::fs::write(&path, text).unwrap();
    let o = run(d.path(), &["check"], "");
    assert_eq!(o.status.code(), Some(2));
    assert!(
        err(&o).contains("agents.assistant.limits") && err(&o).contains("max_stepz"),
        "{}",
        err(&o)
    );
    let none = tempfile::tempdir().unwrap();
    let o = run(none.path(), &["check"], "");
    assert!(err(&o).contains("ruxiq init"), "{}", err(&o));
}

#[test]
fn new_agents_and_workflows_are_added_safely() {
    let d = project();
    let o = run(
        d.path(),
        &["new", "agent", "researcher", "--model", "llama3.2"],
        "",
    );
    assert!(o.status.success(), "{}", err(&o));
    let o = run(d.path(), &["check"], "");
    assert!(
        out(&o).contains("3 agent(s)") && out(&o).contains("ollama/llama3.2"),
        "{}",
        out(&o)
    );
    assert!(err(&run(d.path(), &["new", "agent", "researcher"], "")).contains("already exists"));
    assert!(err(&run(d.path(), &["new", "agent", "bad name!"], "")).contains("not a valid name"));
    assert!(
        run(
            d.path(),
            &["new", "workflow", "review", "--agent", "assistant"],
            ""
        )
        .status
        .success()
    );
    let o = run(d.path(), &["check", "--build"], "");
    assert!(o.status.success(), "{}", err(&o));
    assert!(
        out(&o).contains("workflow review: 2 node(s)"),
        "{}",
        out(&o)
    );
    assert!(out(&run(d.path(), &["workflow", "list"], "")).contains("review: draft → review"));
}

#[test]
fn run_prints_the_answer_and_tool_calls_go_to_stderr() {
    let d = project();
    std::fs::write(d.path().join("hello.txt"), "hi").unwrap();
    let o = run(d.path(), &["run", "tester", "hello there"], "");
    assert!(o.status.success(), "{}", err(&o));
    assert_eq!(out(&o).trim(), "reply: hello there");
    let o = run(
        d.path(),
        &[
            "run",
            "tester",
            "/call list_dir {\"path\": \".\"}",
            "--verbose",
        ],
        "",
    );
    assert!(
        out(&o).contains("the tool returned:") && out(&o).contains("hello.txt"),
        "{}",
        out(&o)
    );
    assert!(
        err(&o).contains("→ list_dir") && err(&o).contains("← list_dir"),
        "{}",
        err(&o)
    );
    // the task can come from standard input, and --json makes stdout one JSON document (for scripts)
    for extra in [None, Some("--stream")] {
        let mut args = vec!["run", "tester", "--json"];
        args.extend(extra);
        let o = run(d.path(), &args, "from stdin\n");
        let report: serde_json::Value = serde_json::from_str(&out(&o))
            .unwrap_or_else(|e| panic!("stdout is not JSON ({e}): {}", out(&o)));
        assert_eq!(report["output"], "reply: from stdin");
        assert_eq!(report["status"]["status"], "completed");
    }
    let o = run(d.path(), &["run", "ghost", "x"], "");
    assert_eq!(o.status.code(), Some(2));
    assert!(
        err(&o).contains("no agent `ghost`") && err(&o).contains("tester"),
        "{}",
        err(&o)
    );
}

#[test]
fn environment_variables_override_the_file() {
    let d = project();
    let o = ruxiq(d.path())
        .args(["check"])
        .env("RUXIQ__AGENTS__TESTER__MODEL__MODEL", "other-model")
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", err(&o));
    assert!(out(&o).contains("openai/other-model"), "{}", out(&o));
}

fn approval_project() -> tempfile::TempDir {
    let d = project();
    let path = d.path().join("ruxiq.toml");
    let mut text = std::fs::read_to_string(&path)
        .unwrap()
        .replace("writable = false", "writable = true");
    text.push_str("\n[agents.tester.approval]\nrequire = [\"write_file\"]\n");
    std::fs::write(&path, text).unwrap();
    d
}

const WRITE: &str = "/call write_file {\"path\": \"made.txt\", \"content\": \"hello\"}";

#[test]
fn tool_calls_that_need_approval_ask_at_the_terminal() {
    let yes = approval_project();
    let o = run(yes.path(), &["run", "tester", WRITE], "y\n");
    assert!(o.status.success(), "{}", err(&o));
    assert!(
        err(&o).contains("`write_file` wants to run") && err(&o).contains("Allow?"),
        "{}",
        err(&o)
    );
    assert_eq!(
        std::fs::read_to_string(yes.path().join("made.txt")).unwrap(),
        "hello"
    );

    let no = approval_project();
    let o = run(no.path(), &["run", "tester", WRITE], "n\n");
    assert!(out(&o).contains("Denied"), "{}", out(&o));
    assert!(!no.path().join("made.txt").exists());

    // no answer at all counts as no
    let silent = approval_project();
    run(silent.path(), &["run", "tester", WRITE], "");
    assert!(!silent.path().join("made.txt").exists());

    // --yes skips the question
    let auto = approval_project();
    let o = run(auto.path(), &["run", "tester", WRITE, "--yes"], "");
    assert!(
        auto.path().join("made.txt").exists() && err(&o).contains("approved `write_file` (--yes)")
    );
}

#[test]
fn chat_keeps_a_conversation_going_until_exit() {
    let d = project();
    let o = run(
        d.path(),
        &["chat", "tester"],
        "first\nsecond\n/reset\nthird\n/exit\nnever\n",
    );
    let text = out(&o);
    for want in ["reply: first", "reply: second", "reply: third"] {
        assert!(text.contains(want), "{want} missing from {text}");
    }
    assert!(!text.contains("never") && err(&o).contains("conversation cleared"));
}

fn read_until(reader: &mut BufReader<std::process::ChildStdout>, needle: &str) -> String {
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut seen = String::new();
    while Instant::now() < deadline {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }
        seen.push_str(&line);
        if line.contains(needle) {
            return seen;
        }
    }
    panic!("never saw {needle:?}; got {seen:?}");
}

#[test]
fn dev_mode_picks_up_configuration_edits_between_messages() {
    let d = project();
    let mut child = ruxiq(d.path())
        .args(["dev", "tester"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    writeln!(stdin, "hello").unwrap();
    read_until(&mut stdout, "reply: hello");

    // tighten the guard: the same message is now refused
    let path = d.path().join("ruxiq.toml");
    std::thread::sleep(Duration::from_millis(1100)); // file times have one-second resolution on some systems
    let mut text = std::fs::read_to_string(&path).unwrap();
    text.push_str("\n[agents.tester.guards]\nmax_input_chars = 3\n");
    std::fs::write(&path, text).unwrap();
    writeln!(stdin, "hello").unwrap();
    drop(stdin);
    let _ = stdout.read_line(&mut String::new());
    let mut rest = String::new();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut rest)
        .unwrap();
    let status = child.wait().unwrap();
    assert!(status.success());
    assert!(
        rest.contains("configuration reloaded") && rest.contains("blocked by a guardrail"),
        "{rest}"
    );
}

#[test]
fn workflows_run_from_the_command_line_with_approvals() {
    let d = project();
    let path = d.path().join("ruxiq.toml");
    let mut text = std::fs::read_to_string(&path).unwrap();
    text.push_str(
        "\n[workflows.greet]\n[[workflows.greet.nodes]]\nid = \"say\"\nset = \"hello {{inputs.who}}\"\n\n[[workflows.greet.nodes]]\nid = \"ok\"\nafter = [\"say\"]\napproval = \"Send '{{nodes.say}}'?\"\n\n[[workflows.greet.nodes]]\nid = \"done\"\nafter = [\"ok\"]\nset = \"sent: {{nodes.say}}\"\n",
    );
    std::fs::write(&path, text).unwrap();
    let o = run(
        d.path(),
        &["workflow", "run", "greet", "--input", "{\"who\": \"ada\"}"],
        "y\n",
    );
    assert!(o.status.success(), "{} {}", out(&o), err(&o));
    let v: serde_json::Value = serde_json::from_str(out(&o).trim()).unwrap();
    assert_eq!(v["status"]["status"], "completed");
    assert_eq!(v["outputs"]["done"], "sent: hello ada");
    assert!(err(&o).contains("Send 'hello ada'?"));
    let declined = run(
        d.path(),
        &["workflow", "run", "greet", "--input", "{\"who\": \"ada\"}"],
        "n\n",
    );
    assert_eq!(declined.status.code(), Some(1));
    assert!(
        out(&declined).contains("\"failed\":[\"ok\"]"),
        "{}",
        out(&declined)
    );
    assert!(err(&run(d.path(), &["workflow", "run", "nope"], "")).contains("no workflow `nope`"));
    assert!(
        err(&run(
            d.path(),
            &["workflow", "run", "greet", "--input", "{bad"],
            ""
        ))
        .contains("not valid JSON")
    );
}

/// `project()` with a scaffolded graph whose writer is the stand-in model, keeping threads in a file.
fn graph_project() -> tempfile::TempDir {
    let d = project();
    let added = run(d.path(), &["new", "graph", "post", "--agent", "tester"], "");
    assert!(added.status.success(), "{}", err(&added));
    let path = d.path().join("ruxiq.toml");
    let mut text = std::fs::read_to_string(&path).unwrap();
    text.push_str("\n[store]\nthreads = \"threads.db\"\n");
    std::fs::write(&path, text).unwrap();
    d
}

#[test]
fn graphs_run_from_the_command_line_and_continue_later() {
    let d = graph_project();
    let check = out(&run(d.path(), &["check", "--build"], ""));
    assert!(
        check.contains("graph post: 2 node(s)") && check.contains("1 graph(s)"),
        "{check}"
    );
    assert!(out(&run(d.path(), &["graph", "list"], "")).contains("post: write, review"));
    let drawing = out(&run(d.path(), &["graph", "mermaid", "post"], ""));
    assert!(
        drawing.contains("write") && drawing.contains("-->"),
        "{drawing}"
    );
    assert!(err(&run(d.path(), &["new", "graph", "post"], "")).contains("already exists"));

    // one change is asked for, then the draft is accepted
    let input = ["--input", "{\"task\": \"a poem\"}"];
    let o = run(
        d.path(),
        &[&["graph", "run", "post", "-v"][..], &input[..]].concat(),
        "shorter\nok\n",
    );
    assert!(o.status.success(), "{} {}", out(&o), err(&o));
    let v: serde_json::Value = serde_json::from_str(out(&o).trim()).unwrap();
    assert_eq!(v["status"], "completed");
    assert_eq!(v["state"]["draft"], "reply: a poem shorter");
    assert!(err(&o).contains("· write:") && err(&o).contains("Answer ok to accept"));

    // nobody answers now; another process does later
    let args = [&["graph", "run", "post", "--thread", "t1"][..], &input[..]].concat();
    let o = run(d.path(), &args, "");
    assert_eq!(o.status.code(), Some(1), "{}", err(&o));
    let v: serde_json::Value = serde_json::from_str(out(&o).trim()).unwrap();
    assert_eq!(
        (v["status"].as_str(), v["thread"].as_str()),
        (Some("interrupted"), Some("t1"))
    );
    assert_eq!(v["interrupts"][0]["node"], "review");
    let o = run(
        d.path(),
        &[
            "graph", "run", "post", "--thread", "t1", "--resume", "\"ok\"",
        ],
        "",
    );
    assert!(o.status.success(), "{} {}", out(&o), err(&o));

    for (args, needle) in [
        (&["nope"][..], "no graph `nope`"),
        (&["post", "--input", "{\"x\": 1}"], "`x` is not a field"),
        (&["post", "--input", "{bad"], "not valid JSON"),
        (&["post", "--resume", "1"], "need --thread"),
    ] {
        let o = run(d.path(), &[&["graph", "run"], args].concat(), "");
        assert!(err(&o).contains(needle), "{needle}: {}", err(&o));
    }
}

#[test]
fn serve_offers_the_configured_graphs() {
    let d = graph_project();
    let addr = free_addr();
    let _server = Running::serve(d.path(), &addr);
    assert!(http_get(&addr, "/v1/graphs", None).starts_with("HTTP/1.1 401"));
    assert!(http_get(&addr, "/v1/graphs", Some("sekret")).contains("post"));
    let runs = "/v1/graphs/post/threads/web/runs";
    let stopped = body_of(&http_post(
        &addr,
        runs,
        "sekret",
        "{\"input\": {\"task\": \"a poem\"}}",
    ));
    assert_eq!(stopped["status"], "interrupted", "{stopped}");
    let done = body_of(&http_post(&addr, runs, "sekret", "{\"resume\": \"ok\"}"));
    assert_eq!(done["status"], "completed", "{done}");
    assert_eq!(done["state"]["draft"], "reply: a poem ");
}

fn http_get(addr: &str, path: &str, key: Option<&str>) -> String {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let auth = key
        .map(|k| format!("Authorization: Bearer {k}\r\n"))
        .unwrap_or_default();
    let request = format!("GET {path} HTTP/1.1\r\nHost: x\r\n{auth}Connection: close\r\n\r\n");
    // a TLS port may hang up on plaintext before all of it is sent; callers judge by what came back
    let _ = s.write_all(request.as_bytes());
    let mut out = String::new();
    let _ = s.read_to_string(&mut out);
    out
}

#[test]
fn serve_requires_a_key_and_serves_the_configured_agents() {
    let d = project();
    let no_key = run(d.path(), &["serve"], "");
    assert_eq!(no_key.status.code(), Some(2));
    assert!(err(&no_key).contains("RUXIQ_API_KEY"));

    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let addr = format!("127.0.0.1:{port}");
    let mut child = ruxiq(d.path())
        .args(["serve", "--addr", &addr])
        .env("RUXIQ_API_KEY", "sekret")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while std::net::TcpStream::connect(&addr).is_err() {
        assert!(Instant::now() < deadline, "the server never came up");
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(http_get(&addr, "/healthz", None).ends_with("ok"));
    assert!(http_get(&addr, "/v1/agents", None).starts_with("HTTP/1.1 401"));
    let listed = http_get(&addr, "/v1/agents", Some("sekret"));
    assert!(
        listed.contains("200 OK") && listed.contains("assistant") && listed.contains("tester"),
        "{listed}"
    );
    child.kill().unwrap();
    let _ = child.wait();
}

#[test]
fn plugins_in_the_configured_directories_are_listed_without_starting_them() {
    let d = project();
    assert!(out(&run(d.path(), &["plugins"], "")).contains("no plugin directories"));
    let plug = d.path().join("plugins/weather");
    std::fs::create_dir_all(&plug).unwrap();
    std::fs::write(plug.join("plugin.toml"), "name = \"weather\"\nversion = \"0.2.0\"\ndescription = \"Forecasts\"\npermissions = [\"network\"]\n[requires]\ncore = \">=1.0\"\n[process]\ncommand = \"python3\"\n").unwrap();
    let path = d.path().join("ruxiq.toml");
    let text = format!(
        "[plugins]\ndirs = [\"plugins\"]\n\n{}",
        std::fs::read_to_string(&path).unwrap()
    );
    std::fs::write(&path, text).unwrap();
    let o = run(d.path(), &["plugins"], "");
    assert!(o.status.success(), "{}", err(&o));
    let listing = out(&o);
    assert!(
        listing.contains("plugins: 1 plugin(s)")
            && listing.contains("weather 0.2.0  Forecasts")
            && listing.contains("requires core >=1.0")
            && listing.contains("permissions: network"),
        "{listing}"
    );
}

fn http_post(addr: &str, path: &str, key: &str, body: &str) -> String {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    write!(s, "POST {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    let mut out = String::new();
    let _ = s.read_to_string(&mut out);
    out
}

#[test]
fn serve_can_also_speak_a2a() {
    let d = project();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let addr = format!("127.0.0.1:{port}");
    let mut child = ruxiq(d.path())
        .args(["serve", "--addr", &addr, "--a2a"])
        .env("RUXIQ_API_KEY", "sekret")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while std::net::TcpStream::connect(&addr).is_err() {
        assert!(Instant::now() < deadline, "the server never came up");
        std::thread::sleep(Duration::from_millis(50));
    }
    let card = http_get(&addr, "/a2a/tester/.well-known/agent-card.json", None);
    assert!(
        card.contains("200 OK")
            && card.contains("\"name\":\"tester\"")
            && card.contains(&format!("http://{addr}/a2a/tester"))
            && card.contains("\"bearer\""),
        "{card}"
    );
    let body = r#"{"jsonrpc":"2.0","id":1,"method":"message/send","params":{"message":{"role":"user","messageId":"m1","parts":[{"kind":"text","text":"hi there"}]},"configuration":{"blocking":true}}}"#;
    assert!(http_post(&addr, "/a2a/tester", "wrong", body).starts_with("HTTP/1.1 401"));
    let reply = http_post(&addr, "/a2a/tester", "sekret", body);
    assert!(
        reply.contains("reply: hi there") && reply.contains("\"completed\""),
        "{reply}"
    );
    child.kill().unwrap();
    let _ = child.wait();
}

fn queue_project() -> tempfile::TempDir {
    let d = project();
    let path = d.path().join("ruxiq.toml");
    let mut text = std::fs::read_to_string(&path).unwrap();
    text.push_str("\n[queue]\npath = \"jobs.db\"\nworkers = 2\n");
    std::fs::write(&path, text).unwrap();
    d
}

#[test]
fn jobs_are_enqueued_run_by_a_worker_and_listed() {
    let d = queue_project();
    let id = out(&run(
        d.path(),
        &[
            "enqueue",
            "tester",
            "background hello",
            "--tenant",
            "acme",
            "--idempotency-key",
            "k1",
        ],
        "",
    ))
    .trim()
    .to_string();
    assert!(id.starts_with("job_"), "{id}");
    // the same key is the same job
    assert_eq!(
        out(&run(
            d.path(),
            &["enqueue", "tester", "again", "--idempotency-key", "k1"],
            ""
        ))
        .trim(),
        id
    );
    assert!(out(&run(d.path(), &["jobs"], "")).contains("queued 1"));

    let w = run(d.path(), &["worker", "--exit-when-idle", "1"], "");
    assert!(w.status.success(), "{}", err(&w));
    assert!(err(&w).contains("1 completed"), "{}", err(&w));

    let listing = out(&run(d.path(), &["jobs"], ""));
    assert!(
        listing.contains("completed 1") && listing.contains("reply: background hello"),
        "{listing}"
    );
    let one = out(&run(d.path(), &["jobs", &id], ""));
    assert!(
        one.contains("\"status\": \"completed\"") && one.contains("\"tenant\": \"acme\""),
        "{one}"
    );
    assert!(out(&run(d.path(), &["jobs", "--status", "dead"], "")).contains("dead 0"));
    assert!(err(&run(d.path(), &["jobs", "--status", "weird"], "")).contains("not a status"));
    assert!(err(&run(d.path(), &["enqueue", "ghost", "x"], "")).contains("no agent `ghost`"));
}

#[test]
fn queue_settings_are_validated_with_the_rest_of_the_configuration() {
    let d = queue_project();
    let path = d.path().join("ruxiq.toml");
    let base = std::fs::read_to_string(&path).unwrap();
    for (extra, needle) in [
        (
            "\n[[queue.schedules]]\nname = \"s\"\nagent = \"tester\"\ninput = \"x\"\n",
            "exactly one of `cron` or `every_secs`",
        ),
        (
            "\n[[queue.schedules]]\nname = \"s\"\ncron = \"* * * * *\"\nevery_secs = 5\nagent = \"tester\"\ninput = \"x\"\n",
            "exactly one of",
        ),
        (
            "\n[[queue.schedules]]\nname = \"s\"\ncron = \"* * * * *\"\nagent = \"nobody\"\ninput = \"x\"\n",
            "not defined",
        ),
        (
            "\n[queue.fallbacks]\ntester = \"ghost\"\n",
            "not a defined agent",
        ),
    ] {
        std::fs::write(&path, format!("{base}{extra}")).unwrap();
        let o = run(d.path(), &["check"], "");
        assert!(
            !o.status.success() && err(&o).contains(needle),
            "{needle}: {}",
            err(&o)
        );
    }
    // a worker with a bad cron expression says which schedule
    std::fs::write(&path, format!("{base}\n[[queue.schedules]]\nname = \"broken\"\ncron = \"99 * * * *\"\nagent = \"tester\"\ninput = \"x\"\n")).unwrap();
    let o = run(d.path(), &["worker", "--exit-when-idle", "0"], "");
    assert!(
        err(&o).contains("schedule `broken`") && err(&o).contains("outside 0-59"),
        "{}",
        err(&o)
    );
    // without a [queue] section the queue commands explain what to add
    let none = project();
    assert!(err(&run(none.path(), &["jobs"], "")).contains("[queue]"));
}

#[test]
fn serve_can_also_speak_grpc() {
    let d = project();
    let free = || {
        std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    };
    let (http_port, grpc_port) = (free(), free());
    let (http, grpc) = (
        format!("127.0.0.1:{http_port}"),
        format!("127.0.0.1:{grpc_port}"),
    );
    let mut child = ruxiq(d.path())
        .args(["serve", "--addr", &http, "--grpc-addr", &grpc])
        .env("RUXIQ_API_KEY", "sekret")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while std::net::TcpStream::connect(&grpc).is_err()
        || std::net::TcpStream::connect(&http).is_err()
    {
        assert!(Instant::now() < deadline, "the servers never came up");
        std::thread::sleep(Duration::from_millis(50));
    }
    // an HTTP/2 connection preface is enough to see a gRPC server answer (it speaks HTTP/2, the HTTP/1 server does not)
    let mut s = std::net::TcpStream::connect(&grpc).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n").unwrap();
    let mut buf = [0u8; 9];
    assert!(
        s.read(&mut buf).unwrap() >= 9,
        "an HTTP/2 SETTINGS frame is expected"
    );
    assert_eq!(buf[3], 0x4, "the first frame is SETTINGS");
    child.kill().unwrap();
    let _ = child.wait();
}

// ---------------------------------------------------------------- operating it

fn free_addr() -> String {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    format!("127.0.0.1:{}", l.local_addr().unwrap().port())
}

/// A running `ruxiq`, killed when dropped so a failing assertion leaves nothing behind.
struct Running(Option<std::process::Child>);

impl Running {
    fn spawn(dir: &Path, args: &[&str]) -> Self {
        Self(Some(
            ruxiq(dir)
                .args(args)
                .env("RUXIQ_API_KEY", "sekret")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        ))
    }

    fn serve(dir: &Path, addr: &str) -> Self {
        let server = Self::spawn(dir, &["serve", "--addr", addr]);
        let deadline = Instant::now() + Duration::from_secs(20);
        while std::net::TcpStream::connect(addr).is_err() {
            assert!(Instant::now() < deadline, "the server never came up");
            std::thread::sleep(Duration::from_millis(50));
        }
        server
    }

    /// Sends SIGTERM and waits; returns the exit status and what was written to standard error.
    #[cfg(unix)]
    fn terminate(mut self) -> Output {
        let mut child = self.0.take().unwrap();
        let sent = Command::new("kill")
            .args(["-TERM", &child.id().to_string()])
            .status()
            .unwrap();
        assert!(sent.success());
        let deadline = Instant::now() + Duration::from_secs(15);
        while child.try_wait().unwrap().is_none() {
            if Instant::now() > deadline {
                let _ = child.kill();
                panic!("the process ignored SIGTERM");
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        child.wait_with_output().unwrap()
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn body_of(response: &str) -> serde_json::Value {
    let body = response.split_once("\r\n\r\n").map_or("", |(_, b)| b);
    serde_json::from_str(body).unwrap_or_else(|e| panic!("not JSON ({e}): {response}"))
}

#[cfg(unix)]
#[test]
fn sigterm_stops_the_server_and_the_worker_cleanly() {
    let d = queue_project();
    let addr = free_addr();
    let server = Running::serve(d.path(), &addr);
    let o = server.terminate();
    assert!(o.status.success(), "{:?} {}", o.status, err(&o));
    assert!(err(&o).contains("stopping"), "{}", err(&o));

    // the worker prints its banner once it is ready
    let mut worker = Running::spawn(d.path(), &["worker"]);
    let mut stderr = BufReader::new(worker.0.as_mut().unwrap().stderr.take().unwrap());
    let mut banner = String::new();
    stderr.read_line(&mut banner).unwrap();
    assert!(banner.contains("working:"), "{banner}");
    let o = worker.terminate();
    let mut rest = String::new();
    stderr.read_to_string(&mut rest).unwrap();
    assert!(o.status.success(), "{:?} {rest}", o.status);
    assert!(rest.contains("done:"), "{rest}");
}

#[test]
fn an_empty_api_key_is_refused() {
    let d = project();
    let o = ruxiq(d.path())
        .args(["serve", "--addr", &free_addr()])
        .env("RUXIQ_API_KEY", "")
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(err(&o).contains("set but empty"), "{}", err(&o));
}

#[test]
fn hosted_providers_are_built_in() {
    let d = project();
    let path = d.path().join("ruxiq.toml");
    let mut text = std::fs::read_to_string(&path).unwrap();
    for provider in ["openai", "anthropic"] {
        text.push_str(&format!(
            "\n[agents.{provider}.model]\nprovider = \"{provider}\"\nmodel = \"some-model\"\napi_key = \"k\"\n"
        ));
    }
    std::fs::write(&path, text).unwrap();
    let o = run(d.path(), &["check", "--build"], "");
    assert!(o.status.success(), "{}", err(&o));
    assert!(out(&o).contains("built 4 agent(s)"), "{}", out(&o));
}

#[test]
fn logs_can_be_json_and_a_bad_filter_is_reported() {
    let d = project();
    let o = ruxiq(d.path())
        .args(["--log-format", "json", "run", "tester", "hi"])
        .env("RUXIQ_LOG", "trace")
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", err(&o));
    assert_eq!(out(&o).trim(), "reply: hi", "logs must stay off stdout");
    let lines: Vec<String> = err(&o).lines().map(String::from).collect();
    assert!(!lines.is_empty(), "nothing was logged at trace level");
    for line in &lines {
        let v: serde_json::Value =
            serde_json::from_str(line).unwrap_or_else(|e| panic!("not JSON ({e}): {line}"));
        assert!(v["level"].is_string(), "{line}");
    }
    let o = ruxiq(d.path())
        .args(["agents"])
        .env("RUXIQ_LOG", "a=b=c")
        .output()
        .unwrap();
    assert!(err(&o).contains("not a valid log filter"), "{}", err(&o));
}

#[test]
fn store_settings_are_checked() {
    let d = project();
    let path = d.path().join("ruxiq.toml");
    let base = std::fs::read_to_string(&path).unwrap();
    for (extra, needle) in [
        ("\n[store]\n", "exactly one of `runs_dir` or `postgres`"),
        (
            "\n[store]\nruns_dir = \"r\"\npostgres = \"host=x\"\n",
            "exactly one of",
        ),
        (
            "\n[store]\nruns_dir = \"r\"\nschema = \"s\"\n",
            "only applies to `postgres`",
        ),
        (
            "\n[store]\npostgres = \"host=x\"\nthreads = \"t.db\"\n",
            "remove `threads`",
        ),
        (
            "\n[store]\npostgres = \"host=x\"\n[queue]\npath = \"jobs.db\"\n",
            "remove `path`",
        ),
    ] {
        std::fs::write(&path, format!("{base}{extra}")).unwrap();
        let o = run(d.path(), &["check"], "");
        assert!(
            !o.status.success() && err(&o).contains(needle),
            "{needle}: {}",
            err(&o)
        );
    }
    // an unreachable database is reported without echoing the password
    std::fs::write(
        &path,
        format!("{base}\n[store]\npostgres = \"postgres://u:hunter2@127.0.0.1:1/db\"\n"),
    )
    .unwrap();
    let o = run(d.path(), &["run", "tester", "x"], "");
    assert_eq!(o.status.code(), Some(2));
    assert!(
        err(&o).contains("cannot use the PostgreSQL store") && !err(&o).contains("hunter2"),
        "{}",
        err(&o)
    );
}

/// Approve a tool call over HTTP: possible only because the runs are saved.
fn approve_over_http(d: &Path) {
    let addr = free_addr();
    let _server = Running::serve(d, &addr);
    let started = body_of(&http_post(
        &addr,
        "/v1/agents/tester/run",
        "sekret",
        &serde_json::json!({"input": WRITE}).to_string(),
    ));
    assert_eq!(started["status"]["status"], "waiting_approval", "{started}");
    assert!(!d.join("made.txt").exists());
    let id = started["run_id"].as_str().unwrap();
    let call = started["pending_approvals"][0]["call_id"].as_str().unwrap();

    // a second process finds the same run
    let other = free_addr();
    let _second = Running::serve(d, &other);
    let seen = http_get(
        &other,
        &format!("/v1/agents/tester/runs/{id}"),
        Some("sekret"),
    );
    assert!(seen.starts_with("HTTP/1.1 200"), "{seen}");

    let done = body_of(&http_post(
        &other,
        &format!("/v1/agents/tester/runs/{id}/approvals"),
        "sekret",
        &serde_json::json!({"decisions": [{"call_id": call, "decision": "approve"}]}).to_string(),
    ));
    assert_eq!(done["status"]["status"], "completed", "{done}");
    assert_eq!(
        std::fs::read_to_string(d.join("made.txt")).unwrap(),
        "hello"
    );
}

#[test]
fn saved_runs_let_approvals_be_answered_over_http() {
    let d = approval_project();
    let path = d.path().join("ruxiq.toml");
    let mut text = std::fs::read_to_string(&path).unwrap();
    text.push_str("\n[store]\nruns_dir = \"runs\"\n");
    std::fs::write(&path, text).unwrap();
    approve_over_http(d.path());
}

/// Needs a database: `RUXIQ_TEST_POSTGRES=postgres://user:pw@host/db`.
#[test]
fn postgres_holds_the_runs_and_the_queue() {
    let Ok(url) = std::env::var("RUXIQ_TEST_POSTGRES") else {
        eprintln!("skipped: set RUXIQ_TEST_POSTGRES to run");
        return;
    };
    let d = approval_project();
    let path = d.path().join("ruxiq.toml");
    let mut text = std::fs::read_to_string(&path).unwrap();
    let schema = format!("cli_test_{}", std::process::id());
    text.push_str(&format!(
        "\n[store]\npostgres = \"{url}\"\nschema = \"{schema}\"\n[queue]\nworkers = 2\n"
    ));
    std::fs::write(&path, text).unwrap();
    approve_over_http(d.path());

    let id = out(&run(d.path(), &["enqueue", "tester", "from postgres"], ""))
        .trim()
        .to_string();
    assert!(id.starts_with("job_"), "{id}");
    let w = run(d.path(), &["worker", "--exit-when-idle", "1"], "");
    assert!(w.status.success(), "{}", err(&w));
    assert!(err(&w).contains("queue PostgreSQL"), "{}", err(&w));
    let one = out(&run(d.path(), &["jobs", &id], ""));
    assert!(one.contains("reply: from postgres"), "{one}");
    assert!(
        !d.path().join("ruxiq-jobs.db").exists(),
        "no local queue file should appear"
    );
}

#[test]
fn serve_refuses_plaintext_off_loopback() {
    let d = project();
    let o = ruxiq(d.path())
        .args(["serve", "--addr", "0.0.0.0:0"])
        .env("RUXIQ_API_KEY", "sekret")
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(
        err(&o).contains("refusing to serve plaintext on 0.0.0.0:0"),
        "{}",
        err(&o)
    );

    let o = ruxiq(d.path())
        .args(["serve", "--addr", "127.0.0.1:0", "--grpc-addr", "0.0.0.0:0"])
        .env("RUXIQ_API_KEY", "sekret")
        .output()
        .unwrap();
    assert!(
        err(&o).contains("refusing to serve plaintext on 0.0.0.0:0"),
        "{}",
        err(&o)
    );

    let o = ruxiq(d.path())
        .args(["serve", "--tls-cert", "/nonexistent/tls.crt"])
        .env("RUXIQ_API_KEY", "sekret")
        .output()
        .unwrap();
    assert!(
        err(&o).contains("--tls-cert and --tls-key go together"),
        "{}",
        err(&o)
    );
}

#[test]
fn serve_over_tls() {
    let d = project();
    let pki = ruxiq_testkit::pki::TestPki::new(d.path());
    let cert = pki.server("server", &["localhost"]);
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let addr = format!("127.0.0.1:{port}");
    let mut child = ruxiq(d.path())
        .args(["serve", "--addr", &addr])
        .arg("--tls-cert")
        .arg(&cert.cert)
        .arg("--tls-key")
        .arg(&cert.key)
        .env("RUXIQ_API_KEY", "sekret")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while std::net::TcpStream::connect(&addr).is_err() {
        assert!(Instant::now() < deadline, "the server never came up");
        std::thread::sleep(Duration::from_millis(50));
    }
    let client = reqwest::blocking::Client::builder()
        .tls_certs_only([reqwest::Certificate::from_pem(pki.ca_pem().as_bytes()).unwrap()])
        .build()
        .unwrap();
    let res = client
        .get(format!("https://localhost:{port}/v1/agents"))
        .bearer_auth("sekret")
        .send()
        .unwrap();
    assert_eq!(res.status(), 200);
    assert!(res.text().unwrap().contains("assistant"));
    // plaintext to the TLS port gets no HTTP answer
    assert!(!http_get(&addr, "/healthz", None).contains("200 OK"));
    child.kill().unwrap();
    let _ = child.wait();
}

#[test]
fn eval_runs_a_set_reports_and_fails_on_regressions() {
    let d = project();
    std::fs::write(
        d.path().join("set.yaml"),
        r#"
name: smoke
cases:
  - name: greets
    input: hello
    expect:
      contains: ["reply: hello"]
  - name: lists files
    input: '/call list_dir {"path": "."}'
    expect:
      trajectory:
        mode: exact
        calls: [{tool: list_dir, args: {path: "."}}]
      forbid_tools: [read_file]
"#,
    )
    .unwrap();
    let o = run(
        d.path(),
        &[
            "eval",
            "run",
            "set.yaml",
            "--agent",
            "tester",
            "--out",
            "base.json",
        ],
        "",
    );
    assert!(o.status.success(), "{}{}", out(&o), err(&o));
    assert!(
        out(&o).contains("greets") && out(&o).contains("lists files"),
        "{}",
        out(&o)
    );
    let report: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(d.path().join("base.json")).unwrap())
            .unwrap();
    assert_eq!(report["summary"]["passed"], 2, "{report}");

    // a case that now fails: without a baseline that fails the run; against a baseline it is a regression
    let broken = std::fs::read_to_string(d.path().join("set.yaml"))
        .unwrap()
        .replace("reply: hello", "bonjour");
    std::fs::write(d.path().join("set.yaml"), broken).unwrap();
    let o = run(
        d.path(),
        &["eval", "run", "set.yaml", "--agent", "tester"],
        "",
    );
    assert_eq!(o.status.code(), Some(1), "{}", out(&o));
    let o = run(
        d.path(),
        &[
            "eval",
            "run",
            "set.yaml",
            "--agent",
            "tester",
            "--baseline",
            "base.json",
        ],
        "",
    );
    assert_eq!(o.status.code(), Some(1));
    assert!(out(&o).contains("regressions: greets"), "{}", out(&o));

    // mistakes in the set are reported before anything runs
    std::fs::write(
        d.path().join("bad.yaml"),
        "cases: [{name: a, input: x, expect: {contians: [y]}}]",
    )
    .unwrap();
    let o = run(
        d.path(),
        &["eval", "run", "bad.yaml", "--agent", "tester"],
        "",
    );
    assert_eq!(o.status.code(), Some(2));
    assert!(err(&o).contains("contians"), "{}", err(&o));
}
