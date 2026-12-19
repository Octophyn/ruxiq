//! Every built-in tool that works offline passes `ruxiq_testkit::conformance::tool`.

use std::sync::Arc;
use std::time::Duration;

use ruxiq_testkit::conformance::{ToolOptions, tool};
use ruxiq_tools::{FnTool, NoArgs, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize, JsonSchema)]
struct Add {
    a: f64,
    b: f64,
}

#[derive(Deserialize, JsonSchema)]
struct Wait {
    /// How long to work, in milliseconds.
    ms: u64,
}

#[tokio::test]
async fn fn_tools_conform() {
    let add = FnTool::new("add", "Adds two numbers", |a: Add| async move {
        Ok::<_, ToolError>(a.a + a.b)
    });
    tool(
        Arc::new(add),
        ToolOptions::new()
            .example(json!({"a": 1, "b": 2.5}))
            .example(json!({"a": -1, "b": 0}))
            .invalid(json!({"a": 1, "b": "two"})),
    )
    .await;

    let now = FnTool::new("now", "The current time", |_: NoArgs| async move {
        Ok::<_, ToolError>("12:00")
    });
    tool(Arc::new(now), ToolOptions::new().example(json!({}))).await;
}

#[tokio::test]
async fn a_tool_that_watches_cancellation_conforms() {
    let slow = FnTool::with_context("work", "Works for a while", |ctx, w: Wait| async move {
        tokio::select! {
            _ = ctx.cancel.cancelled() => Err(ToolError::Cancelled),
            _ = tokio::time::sleep(Duration::from_millis(w.ms)) => Ok("done"),
        }
    });
    tool(
        Arc::new(slow),
        ToolOptions::new()
            .example(json!({"ms": 1}))
            .cancellable(json!({"ms": 60_000})),
    )
    .await;
}

#[tokio::test]
#[should_panic(expected = "[cancel] a call cancelled mid-way returns Cancelled")]
async fn ignoring_cancellation_is_caught() {
    let stubborn = FnTool::new("work", "Works for a while", |w: Wait| async move {
        tokio::time::sleep(Duration::from_millis(w.ms)).await;
        Ok::<_, ToolError>("done")
    });
    tool(
        Arc::new(stubborn),
        ToolOptions::new().cancellable(json!({"ms": 300})),
    )
    .await;
}

#[tokio::test]
#[should_panic(expected = "[spec]")]
async fn a_bad_name_is_caught() {
    let t = FnTool::new("has space", "Bad name", |_: NoArgs| async move {
        Ok::<_, ToolError>(())
    });
    tool(Arc::new(t), ToolOptions::new()).await;
}

#[tokio::test]
#[should_panic(expected = "[invalid] your invalid sample")]
async fn a_schema_that_admits_bad_input_is_caught() {
    let t = FnTool::new("add", "Adds two numbers", |a: Add| async move {
        Ok::<_, ToolError>(a.a + a.b)
    });
    tool(
        Arc::new(t),
        ToolOptions::new().invalid(json!({"a": 1, "b": 2})),
    )
    .await;
}

#[cfg(feature = "fs")]
#[tokio::test]
async fn file_tools_conform() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("notes.txt"), "hello").unwrap();
    for t in ruxiq_tools::builtin::file_tools(dir.path()).unwrap() {
        let opts = match t.spec().name.as_str() {
            "read_file" => ToolOptions::new().example(json!({"path": "notes.txt"})),
            "list_dir" => ToolOptions::new()
                .example(json!({"path": "."}))
                .example(json!({"path": ""})),
            "write_file" => ToolOptions::new()
                .example(json!({"path": "out/a.txt", "content": "héllo 🌍"}))
                .example(json!({"path": "out/b.txt", "content": "", "append": true})),
            other => panic!("unexpected file tool {other}"),
        };
        tool(t, opts).await;
    }
}

#[cfg(feature = "shell")]
#[tokio::test]
async fn the_shell_tool_conforms() {
    let shell = ruxiq_tools::builtin::ShellTool::new(["echo"]);
    tool(
        Arc::new(shell),
        ToolOptions::new()
            .example(json!({"program": "echo", "args": ["hi"]}))
            .example(json!({"program": "echo"})),
    )
    .await;
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn sql_tools_conform() {
    use ruxiq_tools::builtin::{SqlTool, sql_tools};
    let dir = tempfile::tempdir().unwrap();
    let db = SqlTool::open(dir.path().join("conformance.db"), true).unwrap();
    db.execute("CREATE TABLE t (id INTEGER, name TEXT)", &[])
        .unwrap();
    for t in sql_tools(db) {
        let opts = match t.spec().name.as_str() {
            "run_sql" => ToolOptions::new()
                .example(json!({"sql": "SELECT 1"}))
                .example(json!({"sql": "SELECT * FROM t WHERE id = ?", "params": [1]})),
            "describe_database" => ToolOptions::new().example(json!({})),
            other => panic!("unexpected sql tool {other}"),
        };
        tool(t, opts).await;
    }
}

#[cfg(feature = "http")]
#[tokio::test]
async fn the_http_tool_conforms() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        while let Ok((mut s, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut b = [0u8; 2048];
                let _ = s.read(&mut b).await;
                let _ = s
                    .write_all(
                        b"HTTP/1.1 200 OK\r\ncontent-length: 4\r\nconnection: close\r\n\r\npong",
                    )
                    .await;
            });
        }
    });
    let http = ruxiq_tools::builtin::HttpGetTool::new().allow_private_addresses();
    tool(
        Arc::new(http),
        ToolOptions::new().example(json!({"url": format!("http://127.0.0.1:{port}/")})),
    )
    .await;
}

#[cfg(feature = "code")]
#[tokio::test]
async fn code_tools_have_valid_specs() {
    // running code needs a sandbox on the host, so only the spec, schema and health are checked here
    for t in [
        ruxiq_tools::builtin::CodeTool::python(),
        ruxiq_tools::builtin::CodeTool::shell(),
        ruxiq_tools::builtin::CodeTool::node(),
    ] {
        tool(Arc::new(t), ToolOptions::new()).await;
    }
}

#[tokio::test]
async fn local_limits_pass_the_rate_limit_backend_suite() {
    ruxiq_testkit::conformance::rate_limit_backend(|| async { ruxiq_tools::LocalLimits::new() })
        .await;
}

#[tokio::test]
async fn registries_sharing_a_backend_share_each_tool_s_budget_and_breaker() {
    use ruxiq_tools::{
        FnTool, LocalLimits, NoArgs, RegistryConfig, ToolContext, ToolError, ToolRegistry,
    };
    use std::sync::Arc;
    let backend = Arc::new(LocalLimits::new());
    let make = || {
        let r = ToolRegistry::with_limits(
            {
                let mut v = RegistryConfig::default();
                v.breaker_threshold = 1;
                v
            },
            backend.clone(),
        );
        r.register(Arc::new(
            FnTool::new("ping", "Pings", |_: NoArgs| async {
                Ok::<_, ToolError>("pong")
            })
            .rate_limit(0.001, 2),
        ))
        .unwrap();
        r.register(Arc::new(FnTool::new("flaky", "Fails", |_: NoArgs| async {
            Err::<String, _>(ToolError::transient("down"))
        })))
        .unwrap();
        r
    };
    let (a, b) = (make(), make());
    let ctx = ToolContext::default();
    a.execute("ping", serde_json::json!({}), &ctx)
        .await
        .unwrap();
    b.execute("ping", serde_json::json!({}), &ctx)
        .await
        .unwrap();
    assert!(
        matches!(
            a.execute("ping", serde_json::json!({}), &ctx).await,
            Err(ToolError::RateLimited { .. })
        ),
        "the two registries drew from one bucket"
    );
    assert!(
        a.execute("flaky", serde_json::json!({}), &ctx)
            .await
            .is_err()
    );
    assert!(
        matches!(
            b.execute("flaky", serde_json::json!({}), &ctx).await,
            Err(ToolError::CircuitOpen { .. })
        ),
        "a failure seen by one registry opened the circuit for the other"
    );
}
