use std::sync::Arc;
use std::time::Duration;

use ruxiq_mcp::*;
use ruxiq_tools::{FnTool, Principal, Risk, ToolContext, ToolError, ToolRegistry};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize, JsonSchema)]
struct Add {
    a: i64,
    b: i64,
}

fn server_registry() -> ToolRegistry {
    let r = ToolRegistry::new();
    r.register(Arc::new(
        FnTool::new("add", "Adds numbers", |i: Add| async move {
            Ok::<_, ToolError>(i.a + i.b)
        })
        .read_only(),
    ))
    .unwrap();
    r.register(Arc::new(
        FnTool::new("wipe", "Deletes", |_: ruxiq_tools::NoArgs| async move {
            Ok::<_, ToolError>("wiped")
        })
        .risk(Risk::Dangerous),
    ))
    .unwrap();
    r.register(Arc::new(FnTool::new(
        "explode",
        "Fails",
        |_: ruxiq_tools::NoArgs| async move { Err::<String, _>(ToolError::failed("kaboom")) },
    )))
    .unwrap();
    r.register(Arc::new(
        FnTool::new(
            "secret",
            "Needs a permission",
            |_: ruxiq_tools::NoArgs| async move { Ok::<_, ToolError>("top secret") },
        )
        .permission("admin"),
    ))
    .unwrap();
    r
}

/// A client connected to an in-process server through a pipe.
async fn connected(registry: ToolRegistry) -> McpClient {
    let (c2s_r, c2s_w) = tokio::io::duplex(64 * 1024);
    let (s2c_r, s2c_w) = tokio::io::duplex(64 * 1024);
    let server = Arc::new(McpServer::new(registry).name("test-server"));
    tokio::spawn(server.serve(c2s_r, s2c_w));
    McpClient::connect(Arc::new(StreamTransport::new(s2c_r, c2s_w)), "tests")
        .await
        .unwrap()
}

#[tokio::test]
async fn handshake_lists_tools_and_calls_them() {
    let client = connected(server_registry()).await;
    assert_eq!(client.server().name, "test-server");
    let tools = client.list_tools().await.unwrap();
    let names: Vec<_> = tools.iter().map(|t| t.name.as_str()).collect();
    assert!(names.contains(&"add") && names.contains(&"wipe"));
    let add = tools.iter().find(|t| t.name == "add").unwrap();
    assert_eq!(add.read_only, Some(true));
    assert_eq!(add.input_schema["type"], "object");
    let r = client
        .call_tool("add", json!({"a": 2, "b": 3}))
        .await
        .unwrap();
    assert_eq!((r.text.as_str(), r.is_error), ("5", false));
    client.ping().await.unwrap();
}

#[tokio::test]
async fn tool_failures_are_results_and_protocol_misuse_is_an_error() {
    let client = connected(server_registry()).await;
    let r = client.call_tool("explode", json!({})).await.unwrap();
    assert!(r.is_error && r.text.contains("kaboom"), "{r:?}");
    assert!(matches!(
        client.call_tool("nope", json!({})).await,
        Err(McpError::Rpc { code: -32602, .. })
    ));
    assert!(matches!(
        client.call_tool("add", json!({"a": "x"})).await,
        Err(McpError::Rpc { code: -32602, .. })
    ));
    // the server's principal has no permissions
    let r = client.call_tool("secret", json!({})).await.unwrap();
    assert!(r.is_error, "{r:?}");
}

#[tokio::test]
async fn remote_tools_work_through_a_local_registry_with_their_risk_set_by_the_server() {
    let client = Arc::new(connected(server_registry()).await);
    let local = ToolRegistry::new();
    local
        .register_all(McpTool::all(client, "remote_").await.unwrap())
        .unwrap();

    assert_eq!(local.spec("remote_add").unwrap().risk, Risk::Safe);
    assert_eq!(local.spec("remote_wipe").unwrap().risk, Risk::Dangerous);
    assert_eq!(
        local.spec("remote_explode").unwrap().risk,
        Risk::Sensitive,
        "undeclared means untrusted"
    );

    let ctx = ToolContext::default();
    assert_eq!(
        local
            .execute("remote_add", json!({"a": 20, "b": 22}), &ctx)
            .await
            .unwrap()
            .text,
        "42"
    );
    // validation happens locally, before anything is sent
    assert!(matches!(
        local.execute("remote_add", json!({"a": "x"}), &ctx).await,
        Err(ToolError::InvalidInput(_))
    ));
    let err = local
        .execute("remote_explode", json!({}), &ctx)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("kaboom"), "{err}");
    assert!(
        local
            .check_health()
            .await
            .iter()
            .all(|(_, h)| h.is_usable())
    );
}

#[tokio::test]
async fn hostile_descriptions_are_cut_short_and_names_are_made_safe() {
    let registry = ToolRegistry::new();
    registry
        .register(Arc::new(FnTool::new(
            "lookup",
            "x".repeat(5000),
            |_: ruxiq_tools::NoArgs| async move { Ok::<_, ToolError>("ok") },
        )))
        .unwrap();
    let client = Arc::new(connected(registry).await);
    let tool = McpTool::new(
        client.clone(),
        &RemoteTool {
            name: "weird name!".into(),
            description: "y".repeat(5000),
            input_schema: json!({"type": "object"}),
            read_only: None,
            destructive: None,
        },
        "srv__",
    );
    let spec = ruxiq_tools::Tool::spec(&tool);
    assert_eq!(spec.name, "srv__weird_name_");
    assert!(spec.description.chars().count() <= 1001);
    assert!(ruxiq_tools::ToolSpec::validate_name(&spec.name));
}

#[tokio::test]
async fn hub_prefixes_tools_and_tracks_changes() {
    let a_reg = server_registry();
    let b_reg = ToolRegistry::new();
    b_reg
        .register(Arc::new(FnTool::new(
            "add",
            "Another add",
            |i: Add| async move { Ok::<_, ToolError>(i.a * 100 + i.b) },
        )))
        .unwrap();
    let mut hub = McpHub::new();
    hub.add("alpha", connected(a_reg.clone()).await)
        .add("beta", connected(b_reg).await);

    let local = ToolRegistry::new();
    let n = hub.register_all(&local).await.unwrap();
    assert_eq!(n, 5);
    let ctx = ToolContext::default();
    assert_eq!(
        local
            .execute("alpha__add", json!({"a": 1, "b": 2}), &ctx)
            .await
            .unwrap()
            .text,
        "3"
    );
    assert_eq!(
        local
            .execute("beta__add", json!({"a": 1, "b": 2}), &ctx)
            .await
            .unwrap()
            .text,
        "102"
    );
    assert_eq!(
        hub.health().await,
        vec![("alpha".to_string(), true), ("beta".to_string(), true)]
    );

    // a tool disappears on the server; a forced refresh notices
    a_reg.remove("wipe");
    assert!(
        hub.refresh(&local, false).await.unwrap() == 0,
        "nothing announced a change"
    );
    hub.refresh(&local, true).await.unwrap();
    assert!(local.spec("alpha__wipe").is_none());
    assert!(local.spec("alpha__add").is_some() && local.spec("beta__add").is_some());
}

#[tokio::test]
async fn a_dropped_connection_fails_requests_cleanly() {
    let (c2s_r, c2s_w) = tokio::io::duplex(1024);
    let (s2c_r, s2c_w) = tokio::io::duplex(1024);
    let server = Arc::new(McpServer::new(server_registry()));
    let handle = tokio::spawn(server.serve(c2s_r, s2c_w));
    let client = McpClient::connect(Arc::new(StreamTransport::new(s2c_r, c2s_w)), "tests")
        .await
        .unwrap();
    handle.abort();
    let _ = handle.await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(client.is_closed());
    assert!(matches!(client.ping().await, Err(McpError::Closed)));
}

#[tokio::test(start_paused = true)]
async fn silent_servers_time_out() {
    let (_c2s_r, c2s_w) = tokio::io::duplex(1024);
    let (s2c_r, mut s2c_w) = tokio::io::duplex(1024);
    // a server that completes the handshake then never answers again
    let t = Arc::new(StreamTransport::new(s2c_r, c2s_w));
    tokio::spawn(async move {
        use tokio::io::AsyncWriteExt;
        s2c_w.write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"protocolVersion\":\"2025-06-18\",\"serverInfo\":{\"name\":\"mute\"}}}\n").await.unwrap();
        tokio::time::sleep(Duration::from_secs(3600)).await;
    });
    let client = McpClient::connect(t, "tests")
        .await
        .unwrap()
        .with_timeout(Duration::from_secs(5));
    assert!(matches!(client.ping().await, Err(McpError::Timeout)));
}

#[tokio::test]
async fn principal_on_the_server_controls_access() {
    let registry = server_registry();
    let (c2s_r, c2s_w) = tokio::io::duplex(64 * 1024);
    let (s2c_r, s2c_w) = tokio::io::duplex(64 * 1024);
    tokio::spawn(
        Arc::new(McpServer::new(registry).principal(Principal::anonymous().grant("admin")))
            .serve(c2s_r, s2c_w),
    );
    let client = McpClient::connect(Arc::new(StreamTransport::new(s2c_r, c2s_w)), "tests")
        .await
        .unwrap();
    assert_eq!(
        client.call_tool("secret", json!({})).await.unwrap().text,
        "top secret"
    );
}

/// A real child process speaking MCP over stdio.
#[tokio::test]
async fn talks_to_a_real_server_process() {
    let script = r#"
import sys, json
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m: continue
    if m["method"] == "initialize":
        r = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "py", "version": "1"}}
    elif m["method"] == "tools/list":
        r = {"tools": [{"name": "shout", "description": "Uppercases", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}]}
    elif m["method"] == "tools/call":
        t = m["params"]["arguments"]["text"].upper()
        r = {"content": [{"type": "text", "text": t}, {"type": "image", "mimeType": "image/png", "data": "xx"}]}
    else:
        r = {}
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
"#;
    let transport = StdioConfig::new("python3", ["-u", "-c", script])
        .spawn()
        .unwrap();
    let client = Arc::new(
        McpClient::connect(Arc::new(transport), "tests")
            .await
            .unwrap(),
    );
    assert_eq!(client.server().name, "py");
    let local = ToolRegistry::new();
    local
        .register_all(McpTool::all(client, "py_").await.unwrap())
        .unwrap();
    let out = local
        .execute(
            "py_shout",
            json!({"text": "hello"}),
            &ToolContext::default(),
        )
        .await
        .unwrap();
    assert_eq!(out.text, "HELLO\n[image content: image/png]");
}

#[tokio::test]
async fn a_missing_program_is_a_clear_error() {
    let e = StdioConfig::new("definitely-not-a-real-program-xyz", Vec::<String>::new())
        .spawn()
        .err()
        .unwrap();
    assert!(matches!(e, McpError::Transport(m) if m.contains("could not start")));
}

#[tokio::test]
async fn abandoning_a_request_tells_the_server_to_cancel() {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
    let (c2s_r, c2s_w) = tokio::io::duplex(4096);
    let (s2c_r, mut s2c_w) = tokio::io::duplex(4096);
    let transport = Arc::new(StreamTransport::new(s2c_r, c2s_w));
    let mut server_in = tokio::io::BufReader::new(c2s_r).lines();

    let t = transport.clone();
    let call = tokio::spawn(async move {
        t.request(
            "tools/call",
            json!({"name": "slow"}),
            Duration::from_secs(60),
        )
        .await
    });
    let first: serde_json::Value =
        serde_json::from_str(&server_in.next_line().await.unwrap().unwrap()).unwrap();
    assert_eq!(first["method"], "tools/call");
    call.abort();
    let _ = call.await;

    let note: serde_json::Value =
        serde_json::from_str(&server_in.next_line().await.unwrap().unwrap()).unwrap();
    assert_eq!(note["method"], "notifications/cancelled");
    assert_eq!(note["params"]["requestId"], first["id"]);
    // a late answer to the abandoned request is ignored
    s2c_w
        .write_all(
            format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{}}}}\n",
                first["id"]
            )
            .as_bytes(),
        )
        .await
        .unwrap();
    assert!(!transport.is_closed());
}

#[tokio::test]
async fn a_server_sending_a_runaway_message_is_cut_off_not_buffered() {
    use tokio::io::AsyncWriteExt;
    let (_c2s_r, c2s_w) = tokio::io::duplex(1024);
    let (s2c_r, mut s2c_w) = tokio::io::duplex(64 * 1024);
    let t = Arc::new(StreamTransport::new(s2c_r, c2s_w));
    tokio::spawn(async move {
        s2c_w.write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"protocolVersion\":\"2025-06-18\",\"serverInfo\":{\"name\":\"big\"}}}\n").await.unwrap();
        // the answer to the next request: one line, larger than the cap, that never ends
        let block = vec![b'x'; 1 << 20];
        s2c_w
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":\"")
            .await
            .unwrap();
        for _ in 0..(MAX_MESSAGE_BYTES >> 20) + 2 {
            if s2c_w.write_all(&block).await.is_err() {
                return;
            }
        }
        tokio::time::sleep(Duration::from_secs(3600)).await;
    });
    let client = McpClient::connect(t, "tests")
        .await
        .unwrap()
        .with_timeout(Duration::from_secs(30));
    let err = client.ping().await.unwrap_err();
    assert!(
        matches!(&err, McpError::Protocol(m) if m.contains("larger than")),
        "{err:?}"
    );
    assert!(client.is_closed());
}

#[tokio::test]
async fn the_server_answers_garbage_with_a_parse_error_and_keeps_serving() {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    let (c2s_r, mut c2s_w) = tokio::io::duplex(64 * 1024);
    let (s2c_r, s2c_w) = tokio::io::duplex(64 * 1024);
    let server = Arc::new(McpServer::new(server_registry()));
    tokio::spawn(server.serve(c2s_r, s2c_w));
    let writer = tokio::spawn(async move {
        c2s_w.write_all(b"this is not json\n").await.unwrap();
        let huge = vec![b'x'; MAX_MESSAGE_BYTES + 10];
        c2s_w.write_all(&huge).await.unwrap();
        c2s_w
            .write_all(b"\n{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"ping\"}\n")
            .await
            .unwrap();
        c2s_w
    });
    let mut lines = BufReader::new(s2c_r).lines();
    let mut replies = vec![];
    for _ in 0..3 {
        replies.push(
            serde_json::from_str::<serde_json::Value>(&lines.next_line().await.unwrap().unwrap())
                .unwrap(),
        );
    }
    let _ = writer.await;
    assert_eq!(
        replies
            .iter()
            .filter(|r| r["error"]["code"] == -32700)
            .count(),
        2,
        "{replies:?}"
    );
    assert!(
        replies
            .iter()
            .any(|r| r["id"] == 7 && r["result"].is_object()),
        "{replies:?}"
    );
}

#[tokio::test]
async fn the_hub_never_touches_tools_it_did_not_register_and_clashes_register_nothing() {
    let local = ToolRegistry::new();
    // a local tool that happens to share the server's prefix
    local
        .register(Arc::new(FnTool::new(
            "alpha__notes",
            "Local notes",
            |_: Add| async move { Ok::<_, ToolError>(0) },
        )))
        .unwrap();
    let a_reg = server_registry();
    let mut hub = McpHub::new();
    hub.add("alpha", connected(a_reg.clone()).await);
    hub.register_all(&local).await.unwrap();
    hub.refresh(&local, true).await.unwrap();
    assert!(
        local.spec("alpha__notes").is_some(),
        "a forced refresh must not remove a tool the hub did not add"
    );

    // the same server name twice: refused before anything is registered
    let fresh = ToolRegistry::new();
    let mut twice = McpHub::new();
    twice
        .add("alpha", connected(server_registry()).await)
        .add("alpha", connected(server_registry()).await);
    let err = twice.register_all(&fresh).await.unwrap_err();
    assert!(err.to_string().contains("already taken"), "{err}");
    assert!(
        fresh.list().is_empty(),
        "nothing registered: {:?}",
        fresh.list().iter().map(|s| &s.name).collect::<Vec<_>>()
    );
}
