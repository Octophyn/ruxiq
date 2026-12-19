use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::{McpError, Result};
use crate::transport::Transport;

/// The MCP protocol version this client asks for.
pub const PROTOCOL_VERSION: &str = "2025-06-18";

/// What a server said about itself when the connection was set up.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerInfo {
    /// The server's name.
    pub name: String,
    /// The server's version.
    pub version: String,
    /// The protocol version both sides agreed on.
    pub protocol_version: String,
}

/// A tool a server offers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RemoteTool {
    /// The tool's name on that server.
    pub name: String,
    /// What the tool does, as the server describes it.
    pub description: String,
    /// The JSON Schema of its arguments.
    pub input_schema: Value,
    /// The server's hint that the tool changes nothing (not a guarantee).
    pub read_only: Option<bool>,
    /// The server's hint that the tool may destroy data (not a guarantee).
    pub destructive: Option<bool>,
}

/// What a tool call returned.
#[derive(Debug, Clone, PartialEq)]
pub struct CallResult {
    /// All text blocks joined; other content is described in brackets.
    pub text: String,
    /// The server reported the call as failed.
    pub is_error: bool,
    /// Structured content, when the server sent any.
    pub structured: Option<Value>,
}

/// A connection to one MCP server.
pub struct McpClient {
    transport: Arc<dyn Transport>,
    info: ServerInfo,
    timeout: Duration,
}

impl McpClient {
    /// Performs the MCP handshake over `transport`.
    pub async fn connect(transport: Arc<dyn Transport>, client_name: &str) -> Result<Self> {
        let timeout = Duration::from_secs(30);
        let init = transport
            .request(
                "initialize",
                json!({"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": client_name, "version": env!("CARGO_PKG_VERSION")}}),
                timeout,
            )
            .await?;
        let info = ServerInfo {
            name: init["serverInfo"]["name"]
                .as_str()
                .unwrap_or("unknown")
                .to_string(),
            version: init["serverInfo"]["version"]
                .as_str()
                .unwrap_or("")
                .to_string(),
            protocol_version: init["protocolVersion"]
                .as_str()
                .ok_or_else(|| {
                    McpError::Protocol("the server did not report a protocol version".into())
                })?
                .to_string(),
        };
        transport
            .notify("notifications/initialized", json!({}))
            .await?;
        Ok(Self {
            transport,
            info,
            timeout,
        })
    }

    /// How long each request may take (default 30 seconds).
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// What the server said about itself.
    pub fn server(&self) -> &ServerInfo {
        &self.info
    }

    /// Whether the connection has ended.
    pub fn is_closed(&self) -> bool {
        self.transport.is_closed()
    }

    /// Whether the server announced a change to its tools since this was last asked.
    pub fn tools_changed(&self) -> bool {
        self.transport.take_list_changed()
    }

    /// Checks that the server answers.
    pub async fn ping(&self) -> Result<()> {
        self.transport
            .request("ping", json!({}), self.timeout)
            .await
            .map(|_| ())
    }

    /// The tools the server offers, all pages.
    pub async fn list_tools(&self) -> Result<Vec<RemoteTool>> {
        let mut tools = vec![];
        let mut cursor: Option<String> = None;
        for _ in 0..50 {
            let params = cursor.as_ref().map_or(json!({}), |c| json!({"cursor": c}));
            let page = self
                .transport
                .request("tools/list", params, self.timeout)
                .await?;
            for t in page["tools"]
                .as_array()
                .ok_or_else(|| McpError::Protocol("tools/list returned no `tools` array".into()))?
            {
                let Some(name) = t["name"].as_str() else {
                    continue;
                };
                tools.push(RemoteTool {
                    name: name.to_string(),
                    description: t["description"].as_str().unwrap_or("").to_string(),
                    input_schema: t
                        .get("inputSchema")
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                    read_only: t["annotations"]["readOnlyHint"].as_bool(),
                    destructive: t["annotations"]["destructiveHint"].as_bool(),
                });
            }
            match page["nextCursor"].as_str() {
                Some(c) => cursor = Some(c.to_string()),
                None => return Ok(tools),
            }
        }
        Err(McpError::Protocol(
            "the server's tool list has too many pages".into(),
        ))
    }

    /// Calls the tool `name` with `arguments`.
    pub async fn call_tool(&self, name: &str, arguments: Value) -> Result<CallResult> {
        let r = self
            .transport
            .request(
                "tools/call",
                json!({"name": name, "arguments": arguments}),
                self.timeout,
            )
            .await?;
        let mut parts = vec![];
        for block in r["content"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default()
        {
            match block["type"].as_str() {
                Some("text") => parts.push(block["text"].as_str().unwrap_or("").to_string()),
                Some("resource") => parts.push(
                    block["resource"]["text"]
                        .as_str()
                        .map(String::from)
                        .unwrap_or_else(|| {
                            format!(
                                "[resource {}]",
                                block["resource"]["uri"].as_str().unwrap_or("?")
                            )
                        }),
                ),
                Some(other) => parts.push(format!(
                    "[{other} content: {}]",
                    block["mimeType"].as_str().unwrap_or("unknown type")
                )),
                None => {}
            }
        }
        Ok(CallResult {
            text: parts.join("\n"),
            is_error: r["isError"].as_bool().unwrap_or(false),
            structured: r.get("structuredContent").cloned(),
        })
    }
}
