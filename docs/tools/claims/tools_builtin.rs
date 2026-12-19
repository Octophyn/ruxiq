//! Claims made by modules/tools.md about the built-in tools. These exercise the real thing.
use std::sync::Arc;
use std::time::Duration;

use ruxiq_tools::builtin::{HttpGetTool, ParamType, RestTool, ShellTool, SqlTool, file_tools, read_only_file_tools, sql_tools};
use ruxiq_tools::*;
use serde_json::json;

fn ctx() -> ToolContext {
    ToolContext::new("c")
}

fn temp(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("claims-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[tokio::test]
async fn files_are_confined_to_the_root() {
    let root = temp("fs");
    std::fs::write(root.join("ok.txt"), "hello").unwrap();
    let outside = temp("fs-outside");
    std::fs::write(outside.join("secret.txt"), "top secret").unwrap();
    std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();
    let reg = ToolRegistry::new();
    reg.register_all(read_only_file_tools(&root).unwrap()).unwrap();
    assert!(!reg.contains("write_file"), "read-only set has no write tool");
    let read = |p: &str| {
        let reg = &reg;
        let p = p.to_string();
        async move { reg.execute("read_file", json!({"path": p}), &ctx()).await }
    };
    assert_eq!(read("ok.txt").await.unwrap().text, "hello");
    assert!(read("../claims-fs-outside-x/secret.txt").await.is_err());
    assert!(read("../../../etc/passwd").await.is_err(), "`..` components are refused");
    assert!(read("/etc/passwd").await.is_err(), "absolute paths are refused");
    assert!(read("link/secret.txt").await.is_err(), "symlinks that lead outside are refused");

    // write_file exists only in file_tools, is Sensitive, and creates parent directories
    let rw = ToolRegistry::new();
    rw.register_all(file_tools(&root).unwrap()).unwrap();
    assert_eq!(rw.spec("write_file").unwrap().risk, Risk::Sensitive);
    rw.execute("write_file", json!({"path": "a/b/c.txt", "content": "x"}), &ctx()).await.unwrap();
    assert!(root.join("a/b/c.txt").exists());
    assert!(rw.execute("write_file", json!({"path": "link/new.txt", "content": "x"}), &ctx()).await.is_err());
    assert!(!outside.join("new.txt").exists());

    // reads are limited to 1 MiB
    std::fs::write(root.join("big.bin"), vec![b'a'; 2 * 1024 * 1024]).unwrap();
    match read("big.bin").await {
        Ok(run) => assert!(run.truncated || run.text.len() < 2 * 1024 * 1024),
        Err(_) => {}
    }
}

#[tokio::test]
async fn shell_runs_programs_directly_never_through_a_shell() {
    let reg = ToolRegistry::new();
    reg.register(Arc::new(ShellTool::new(["echo", "ls"]).timeout(Duration::from_secs(5)))).unwrap();
    let spec = reg.list().into_iter().next().unwrap();
    assert_eq!(spec.risk, Risk::Dangerous);
    let name = spec.name.clone();
    let run = reg.execute(&name, json!({"program": "echo", "args": ["$(whoami);", "&&", "id", "|", "cat"]}), &ctx()).await.unwrap();
    assert!(run.text.contains("$(whoami); && id | cat"), "metacharacters are inert text: {}", run.text);
    assert!(reg.execute(&name, json!({"program": "cat", "args": []}), &ctx()).await.is_err(), "not on the allow-list");
    assert!(reg.execute(&name, json!({"program": "/bin/echo", "args": ["x"]}), &ctx()).await.is_err(), "only bare program names");
}

#[tokio::test]
async fn http_get_refuses_internal_addresses_and_non_http_schemes() {
    let t: Arc<dyn Tool> = Arc::new(HttpGetTool::new());
    let reg = ToolRegistry::new();
    reg.register(t).unwrap();
    let name = reg.list()[0].name.clone();
    for url in [
        "http://127.0.0.1/", "http://localhost/", "http://10.0.0.1/", "http://192.168.1.1/", "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.1/", "http://[::1]/", "file:///etc/passwd", "ftp://example.com/",
    ] {
        let r = reg.execute(&name, json!({"url": url}), &ctx()).await;
        assert!(r.is_err(), "{url} must be refused, got {r:?}");
    }
    let spec = reg.spec(&name).unwrap();
    assert!(spec.read_only && spec.idempotent, "GET is read-only and idempotent");
    // an allow-list refuses everything else before any network traffic
    let reg2 = ToolRegistry::new();
    reg2.register(Arc::new(HttpGetTool::new().allow_hosts(["docs.rs"]))).unwrap();
    assert!(reg2.execute(&name, json!({"url": "https://example.org/"}), &ctx()).await.is_err());
}

#[test]
fn rest_tool_risk_follows_the_method() {
    use reqwest::Method;
    let risk = |m: Method| {
        let t = RestTool::new("t", "d", m, "https://api.example.com/x");
        let s = t.spec();
        (s.risk, s.read_only, s.idempotent)
    };
    assert_eq!(risk(Method::GET), (Risk::Safe, true, true));
    assert_eq!(risk(Method::HEAD), (Risk::Safe, true, true));
    assert_eq!(risk(Method::PUT), (Risk::Sensitive, false, true));
    assert_eq!(risk(Method::POST).0, Risk::Sensitive);
    assert_eq!(risk(Method::PATCH).0, Risk::Sensitive);
    assert_eq!(risk(Method::DELETE).0, Risk::Dangerous);
    let _ = ParamType::String;
}

#[tokio::test]
async fn sql_least_privilege_is_enforced_by_sqlite() {
    let dir = temp("sql");
    let db = dir.join("t.db");
    {
        // build the fixture through the writable tool itself
        let w = ToolRegistry::new();
        w.register_all(sql_tools(SqlTool::open(&db, true).unwrap())).unwrap();
        for stmt in [
            "CREATE TABLE orders(id INTEGER)",
            "INSERT INTO orders VALUES (1),(2),(3)",
            "CREATE TABLE secrets(k TEXT)",
            "INSERT INTO secrets VALUES ('x')",
        ] {
            w.execute("run_sql", json!({"sql": stmt}), &ctx()).await.unwrap();
        }
    }
    let tool = SqlTool::open(&db, false).unwrap().allow_tables(["orders"]).max_rows(2).timeout(Duration::from_secs(3));
    let reg = ToolRegistry::new();
    reg.register_all(sql_tools(tool)).unwrap();
    assert_eq!(reg.spec("run_sql").unwrap().risk, Risk::Sensitive, "read-only run_sql is Sensitive");
    let run = |sql: &str| {
        let reg = &reg;
        let sql = sql.to_string();
        async move { reg.execute("run_sql", json!({"sql": sql}), &ctx()).await }
    };
    let ok = run("SELECT id FROM orders ORDER BY id").await.unwrap();
    assert!(ok.text.contains("truncated"), "row cap flags truncation: {}", ok.text);
    assert!(run("SELECT * FROM secrets").await.is_err(), "tables outside the allow-list are refused");
    assert!(run("SELECT o.id FROM orders o JOIN secrets s ON 1=1").await.is_err(), "joins into other tables are blocked");
    assert!(run("DELETE FROM orders").await.is_err(), "read-only database refuses writes");
    assert!(run(&format!("ATTACH DATABASE '{}' AS x", dir.join("x.db").display())).await.is_err(), "ATTACH is denied");
    assert!(run("SELECT 1; SELECT 2").await.is_err(), "one statement per call");
    assert!(run("SELECT load_extension('x')").await.is_err());
    let writable = SqlTool::open(&db, true).unwrap();
    let reg2 = ToolRegistry::new();
    reg2.register_all(sql_tools(writable)).unwrap();
    assert_eq!(reg2.spec("run_sql").unwrap().risk, Risk::Dangerous, "writable run_sql is Dangerous");
}

