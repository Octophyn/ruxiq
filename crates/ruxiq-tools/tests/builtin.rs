#![cfg(feature = "builtin")]

use std::sync::Arc;

use ruxiq_tools::builtin::{HttpGetTool, ShellTool, file_tools, read_only_file_tools};
use ruxiq_tools::{ToolContext, ToolError, ToolRegistry};
use serde_json::json;

fn reg(tools: Vec<Arc<dyn ruxiq_tools::Tool>>) -> ToolRegistry {
    let r = ToolRegistry::new();
    r.register_all(tools).unwrap();
    r
}

async fn run(r: &ToolRegistry, name: &str, args: serde_json::Value) -> Result<String, ToolError> {
    r.execute(name, args, &ToolContext::default())
        .await
        .map(|x| x.text)
}

#[tokio::test]
async fn files_are_read_written_and_listed_inside_the_root() {
    let dir = tempfile::tempdir().unwrap();
    let r = reg(file_tools(dir.path()).unwrap());
    run(
        &r,
        "write_file",
        json!({"path": "notes/a.txt", "content": "hello"}),
    )
    .await
    .unwrap();
    run(
        &r,
        "write_file",
        json!({"path": "notes/a.txt", "content": " world", "append": true}),
    )
    .await
    .unwrap();
    assert_eq!(
        run(&r, "read_file", json!({"path": "notes/a.txt"}))
            .await
            .unwrap(),
        "hello world"
    );
    assert_eq!(
        run(&r, "list_dir", json!({"path": "."})).await.unwrap(),
        "notes/"
    );
}

#[tokio::test]
async fn paths_cannot_escape_the_root() {
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    std::fs::write(outside.path().join("secret"), "x").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(outside.path(), dir.path().join("link")).unwrap();
    let r = reg(file_tools(dir.path()).unwrap());
    for p in ["../x", "/etc/passwd", "a/../../x"] {
        assert!(
            matches!(
                run(&r, "read_file", json!({"path": p})).await,
                Err(ToolError::InvalidInput(_))
            ),
            "{p}"
        );
    }
    #[cfg(unix)]
    {
        assert!(
            run(&r, "read_file", json!({"path": "link/secret"}))
                .await
                .is_err()
        );
        assert!(
            run(
                &r,
                "write_file",
                json!({"path": "link/new", "content": "x"})
            )
            .await
            .is_err()
        );
        assert!(!outside.path().join("new").exists());
    }
}

#[tokio::test]
async fn read_only_set_has_no_writer() {
    let dir = tempfile::tempdir().unwrap();
    let r = reg(read_only_file_tools(dir.path()).unwrap());
    assert!(matches!(
        run(&r, "write_file", json!({"path": "a", "content": "b"})).await,
        Err(ToolError::NotFound(_))
    ));
}

#[tokio::test]
async fn only_listed_programs_run_and_without_a_shell() {
    let r = reg(vec![Arc::new(ShellTool::new(["echo"]))]);
    let out = run(
        &r,
        "run_command",
        json!({"program": "echo", "args": ["hi", "$HOME; rm -rf /"]}),
    )
    .await
    .unwrap();
    assert!(
        out.contains("exit status: 0") && out.contains("hi $HOME; rm -rf /"),
        "{out}"
    );
    for p in ["ls", "/bin/echo", "../echo"] {
        assert!(
            matches!(
                run(&r, "run_command", json!({"program": p})).await,
                Err(ToolError::InvalidInput(_))
            ),
            "{p}"
        );
    }
}

#[tokio::test]
async fn slow_programs_time_out() {
    let r = reg(vec![Arc::new(
        ShellTool::new(["sleep"]).timeout(std::time::Duration::from_millis(200)),
    )]);
    let err = run(
        &r,
        "run_command",
        json!({"program": "sleep", "args": ["5"]}),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, ToolError::Timeout(_)), "{err:?}");
}

async fn serve_once(body: &'static str) -> u16 {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    tokio::spawn(async move {
        if let Ok((mut s, _)) = l.accept().await {
            let mut b = [0u8; 1024];
            let _ = s.read(&mut b).await;
            let _ = s
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await;
        }
    });
    port
}

#[tokio::test]
async fn http_fetches_and_blocks_private_targets() {
    let port = serve_once("pong").await;
    let url = format!("http://127.0.0.1:{port}/");
    let blocked = reg(vec![Arc::new(HttpGetTool::new())]);
    assert!(matches!(
        run(&blocked, "http_get", json!({"url": url})).await,
        Err(ToolError::Denied(_))
    ));

    let open = reg(vec![Arc::new(HttpGetTool::new().allow_private_addresses())]);
    let out = run(&open, "http_get", json!({"url": url})).await.unwrap();
    assert!(out.contains("status: 200") && out.contains("pong"), "{out}");
}

#[tokio::test]
async fn http_rejects_bad_schemes_and_unlisted_hosts() {
    let r = reg(vec![Arc::new(
        HttpGetTool::new().allow_hosts(["example.com"]),
    )]);
    for u in ["file:///etc/passwd", "ftp://example.com/", "not a url"] {
        assert!(
            matches!(
                run(&r, "http_get", json!({"url": u})).await,
                Err(ToolError::InvalidInput(_))
            ),
            "{u}"
        );
    }
    assert!(matches!(
        run(&r, "http_get", json!({"url": "http://other.test/"})).await,
        Err(ToolError::InvalidInput(_))
    ));
}

/// A symlink whose target does not exist yet must not let `write_file` create a file outside the root.
#[cfg(unix)]
#[tokio::test]
async fn dangling_symlinks_cannot_write_outside_the_root() {
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().join("planted");
    std::os::unix::fs::symlink(&target, dir.path().join("dangling")).unwrap();
    let r = reg(file_tools(dir.path()).unwrap());
    for append in [false, true] {
        let res = run(
            &r,
            "write_file",
            json!({"path": "dangling", "content": "x", "append": append}),
        )
        .await;
        assert!(res.is_err(), "append={append}: {res:?}");
        assert!(!target.exists(), "append={append}: wrote outside the root");
    }
    assert!(
        run(&r, "read_file", json!({"path": "dangling"}))
            .await
            .is_err()
    );
}
