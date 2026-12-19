use std::sync::Arc;

use ruxiq_tools::{CancelToken, Principal, ToolContext, ToolError, ToolRegistry};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;

use crate::client::PROTOCOL_VERSION;

/// Exposes a [`ToolRegistry`] as an MCP server, so other agents and IDEs can use Ruxiq tools.
/// Calls run with the permissions of `principal` (anonymous by default, which can only use tools
/// that require no permission).
pub struct McpServer {
    registry: ToolRegistry,
    principal: Principal,
    name: String,
    version: String,
}

impl McpServer {
    /// Serves the tools of `registry`.
    pub fn new(registry: ToolRegistry) -> Self {
        Self {
            registry,
            principal: Principal::anonymous(),
            name: "ruxiq".into(),
            version: env!("CARGO_PKG_VERSION").into(),
        }
    }

    /// Who calls run as (default: anonymous, so only tools that need no permission work).
    pub fn principal(mut self, principal: Principal) -> Self {
        self.principal = principal;
        self
    }

    /// The name this server reports (default `ruxiq`).
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    fn error(id: &Value, code: i64, message: impl Into<String>) -> Value {
        json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
    }

    /// Handles one incoming message; notifications have no reply.
    pub async fn handle(&self, msg: Value) -> Option<Value> {
        let method = msg.get("method")?.as_str()?.to_string();
        let id = msg.get("id")?.clone(); // no id: a notification, nothing to answer
        let params = msg.get("params").cloned().unwrap_or(Value::Null);
        Some(match method.as_str() {
            "initialize" => json!({"jsonrpc": "2.0", "id": id, "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": false}},
                "serverInfo": {"name": self.name, "version": self.version},
            }}),
            "ping" => json!({"jsonrpc": "2.0", "id": id, "result": {}}),
            "tools/list" => {
                let tools: Vec<Value> = self
                    .registry
                    .list()
                    .into_iter()
                    .map(|s| json!({
                        "name": s.name,
                        "description": s.description,
                        "inputSchema": s.input_schema,
                        "annotations": {"readOnlyHint": s.read_only, "destructiveHint": s.risk == ruxiq_tools::Risk::Dangerous},
                    }))
                    .collect();
                json!({"jsonrpc": "2.0", "id": id, "result": {"tools": tools}})
            }
            "tools/call" => {
                let Some(name) = params["name"].as_str() else {
                    return Some(Self::error(&id, -32602, "`name` is required"));
                };
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let ctx = ToolContext::new(id.to_string())
                    .with_cancel(CancelToken::new())
                    .with_principal(self.principal.clone());
                match self.registry.execute(name, args, &ctx).await {
                    Ok(run) => {
                        json!({"jsonrpc": "2.0", "id": id, "result": {"content": [{"type": "text", "text": run.text}], "isError": false}})
                    }
                    Err(ToolError::NotFound(n)) => {
                        Self::error(&id, -32602, format!("unknown tool `{n}`"))
                    }
                    Err(ToolError::InvalidInput(m)) => Self::error(&id, -32602, m),
                    // a failure inside the tool is a tool result, so the model can see it and adapt
                    Err(e) => {
                        json!({"jsonrpc": "2.0", "id": id, "result": {"content": [{"type": "text", "text": e.to_string()}], "isError": true}})
                    }
                }
            }
            other => Self::error(&id, -32601, format!("method `{other}` is not supported")),
        })
    }

    /// Serves newline-delimited JSON-RPC until the input ends. Requests run concurrently.
    pub async fn serve<R, W>(self: Arc<Self>, reader: R, mut writer: W)
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let writer_task = tokio::spawn(async move {
            while let Some(line) = rx.recv().await {
                if writer.write_all(line.as_bytes()).await.is_err()
                    || writer.write_all(b"\n").await.is_err()
                    || writer.flush().await.is_err()
                {
                    break;
                }
            }
        });
        let mut reader = BufReader::new(reader);
        let mut tasks = tokio::task::JoinSet::new();
        loop {
            let line = match crate::stream::read_message(&mut reader, crate::MAX_MESSAGE_BYTES)
                .await
            {
                Ok(crate::stream::Line::Message(line)) => line,
                Ok(crate::stream::Line::TooLarge) => {
                    if crate::stream::skip_line(&mut reader).await.is_err() {
                        break;
                    }
                    let _ = tx.send(
                        json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": format!("message larger than {} bytes", crate::MAX_MESSAGE_BYTES)}})
                            .to_string(),
                    );
                    continue;
                }
                Ok(crate::stream::Line::End) | Err(_) => break,
            };
            if line.trim().is_empty() {
                continue;
            }
            let Ok(msg) = serde_json::from_str::<Value>(&line) else {
                let _ = tx.send(
                    json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": "parse error: not JSON"}})
                        .to_string(),
                );
                continue;
            };
            let (server, tx) = (self.clone(), tx.clone());
            tasks.spawn(async move {
                if let Some(reply) = server.handle(msg).await {
                    let _ = tx.send(reply.to_string());
                }
            });
        }
        while tasks.join_next().await.is_some() {}
        drop(tx);
        let _ = writer_task.await;
    }

    /// Serves over this process's stdin and stdout.
    pub async fn serve_stdio(self: Arc<Self>) {
        self.serve(tokio::io::stdin(), tokio::io::stdout()).await;
    }
}
