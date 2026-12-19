#![cfg(feature = "http")]

use std::sync::Arc;
use std::sync::Mutex;

use ruxiq_mcp::*;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// A minimal HTTP MCP server: answers the first tool call as an event stream, the rest as JSON.
/// Records the headers each request carried.
async fn serve() -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(vec![]));
    let log = seen.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = listener.accept().await else {
                return;
            };
            let log = log.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let mut n = 0;
                let (head, body) = loop {
                    let k = s.read(&mut buf[n..]).await.unwrap_or(0);
                    if k == 0 {
                        return;
                    }
                    n += k;
                    let text = String::from_utf8_lossy(&buf[..n]).to_string();
                    if let Some(i) = text.find("\r\n\r\n") {
                        let head = text[..i].to_string();
                        let len: usize = head
                            .lines()
                            .find_map(|l| {
                                l.to_lowercase()
                                    .strip_prefix("content-length:")
                                    .map(|v| v.trim().parse().unwrap())
                            })
                            .unwrap_or(0);
                        if text.len() >= i + 4 + len {
                            break (head, text[i + 4..i + 4 + len].to_string());
                        }
                    }
                };
                log.lock().unwrap().push(head.to_lowercase());
                let msg: Value = serde_json::from_str(&body).unwrap();
                let (status, ctype, payload, extra) = match (msg["method"].as_str().unwrap(), msg.get("id")) {
                    (_, None) => ("202 Accepted", "text/plain", String::new(), ""),
                    ("initialize", Some(id)) => (
                        "200 OK",
                        "application/json",
                        json!({"jsonrpc": "2.0", "id": id, "result": {"protocolVersion": "2025-06-18", "serverInfo": {"name": "http-srv", "version": "1"}}}).to_string(),
                        "Mcp-Session-Id: sess-42\r\n",
                    ),
                    ("tools/list", Some(id)) => ("200 OK", "application/json", json!({"jsonrpc": "2.0", "id": id, "result": {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]}}).to_string(), ""),
                    ("tools/call", Some(id)) => {
                        let reply = json!({"jsonrpc": "2.0", "id": id, "result": {"content": [{"type": "text", "text": "pong"}]}});
                        let note = json!({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}});
                        ("200 OK", "text/event-stream", format!("event: message\ndata: {note}\n\nevent: message\ndata: {reply}\n\n"), "")
                    }
                    (_, Some(id)) => ("200 OK", "application/json", json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": "nope"}}).to_string(), ""),
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = s.write_all(resp.as_bytes()).await;
            });
        }
    });
    (url, seen)
}

#[tokio::test]
async fn http_transport_handles_json_event_streams_sessions_and_auth() {
    let (url, seen) = serve().await;
    let transport = HttpTransport::new(url).bearer_token("s3cret");
    let client = McpClient::connect(Arc::new(transport), "tests")
        .await
        .unwrap();
    assert_eq!(client.server().name, "http-srv");
    assert_eq!(client.list_tools().await.unwrap()[0].name, "echo");
    // the answer arrives after an unrelated notification in the same stream
    assert_eq!(
        client.call_tool("echo", json!({})).await.unwrap().text,
        "pong"
    );
    assert!(matches!(
        client.ping().await,
        Err(McpError::Rpc { code: -32601, .. })
    ));

    let log = seen.lock().unwrap().clone();
    assert!(
        log.iter()
            .all(|h| h.contains("authorization: bearer s3cret"))
    );
    assert!(
        !log[0].contains("mcp-session-id"),
        "no session before the server assigns one"
    );
    assert!(
        log[1..]
            .iter()
            .all(|h| h.contains("mcp-session-id: sess-42")),
        "{log:?}"
    );
}

#[tokio::test]
async fn unreachable_servers_and_http_errors_are_transport_errors() {
    let t = HttpTransport::new("http://127.0.0.1:1/mcp");
    assert!(matches!(
        McpClient::connect(Arc::new(t), "tests").await,
        Err(McpError::Transport(_))
    ));
}

#[tokio::test]
async fn an_event_stream_left_open_after_the_answer_does_not_hold_the_call() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    tokio::spawn(async move {
        while let Ok((mut s, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16 * 1024];
                let n = s.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let body = req.split("\r\n\r\n").nth(1).unwrap_or("");
                let msg: Value = serde_json::from_str(body).unwrap_or_default();
                let Some(id) = msg.get("id").cloned() else {
                    let _ = s
                        .write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n")
                        .await;
                    return;
                };
                let result = if msg["method"] == "initialize" {
                    json!({"protocolVersion": "2025-06-18", "serverInfo": {"name": "open-sse", "version": "1"}})
                } else {
                    json!({})
                };
                let event = format!(
                    "event: message\ndata: {}\n\n",
                    json!({"jsonrpc": "2.0", "id": id, "result": result})
                );
                // chunked, and the stream is never closed
                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
                let _ = s.write_all(head.as_bytes()).await;
                let _ = s
                    .write_all(format!("{:x}\r\n{event}\r\n", event.len()).as_bytes())
                    .await;
                tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
            });
        }
    });
    let started = std::time::Instant::now();
    let client = McpClient::connect(Arc::new(HttpTransport::new(&url)), "tests")
        .await
        .unwrap()
        .with_timeout(std::time::Duration::from_secs(20));
    client.ping().await.unwrap();
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn an_oversized_http_answer_is_refused() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    tokio::spawn(async move {
        while let Ok((mut s, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16 * 1024];
                let _ = s.read(&mut buf).await;
                let head = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n";
                let _ = s.write_all(head.as_bytes()).await;
                let block = vec![b' '; 1 << 20];
                for _ in 0..(MAX_MESSAGE_BYTES >> 20) + 2 {
                    let mut chunk = format!("{:x}\r\n", block.len()).into_bytes();
                    chunk.extend_from_slice(&block);
                    chunk.extend_from_slice(b"\r\n");
                    if s.write_all(&chunk).await.is_err() {
                        return;
                    }
                }
            });
        }
    });
    let Err(err) = McpClient::connect(Arc::new(HttpTransport::new(&url)), "tests").await else {
        panic!("an oversized answer must fail the handshake")
    };
    assert!(
        matches!(&err, McpError::Protocol(m) if m.contains("larger than")),
        "{err:?}"
    );
}
