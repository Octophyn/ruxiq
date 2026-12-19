use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_tools::{Health, Risk, Tool, ToolContext, ToolError, ToolOutput, ToolSpec};
use serde_json::Value;

use crate::client::{McpClient, RemoteTool};

/// Descriptions come from the server and go straight into the model's prompt, so a hostile
/// server could plant instructions there. Keep them short.
const MAX_DESCRIPTION: usize = 1000;

/// A tool on an MCP server, usable like any other Ruxiq tool.
///
/// Servers are untrusted: their tools default to `Sensitive`, become `Safe` only if the server
/// declares them read-only, and `Dangerous` if it declares them destructive.
pub struct McpTool {
    client: Arc<McpClient>,
    remote_name: String,
    spec: ToolSpec,
}

/// A name every model provider accepts.
fn sanitize(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    s.chars().take(64).collect()
}

impl McpTool {
    /// Wraps `tool`, naming it `{prefix}{name}`.
    pub fn new(client: Arc<McpClient>, tool: &RemoteTool, prefix: &str) -> Self {
        let mut description: String = tool.description.chars().take(MAX_DESCRIPTION).collect();
        if tool.description.chars().count() > MAX_DESCRIPTION {
            description.push('…');
        }
        let schema = if tool.input_schema.get("type").is_some() {
            tool.input_schema.clone()
        } else {
            serde_json::json!({"type": "object", "properties": {}})
        };
        let mut spec = ToolSpec::new(
            sanitize(&format!("{prefix}{}", tool.name)),
            description,
            schema,
        );
        spec.tags = vec!["mcp".into(), client.server().name.clone()];
        spec.read_only = tool.read_only == Some(true);
        spec.risk = match (tool.read_only, tool.destructive) {
            (_, Some(true)) => Risk::Dangerous,
            (Some(true), _) => Risk::Safe,
            _ => Risk::Sensitive,
        };
        Self {
            client,
            remote_name: tool.name.clone(),
            spec,
        }
    }

    /// All of a server's tools, named `{prefix}{name}`.
    pub async fn all(
        client: Arc<McpClient>,
        prefix: &str,
    ) -> crate::error::Result<Vec<Arc<dyn Tool>>> {
        let tools = client.list_tools().await?;
        Ok(tools
            .iter()
            .map(|t| Arc::new(Self::new(client.clone(), t, prefix)) as Arc<dyn Tool>)
            .collect())
    }
}

#[async_trait]
impl Tool for McpTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, _ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        let r = self
            .client
            .call_tool(&self.remote_name, input)
            .await
            .map_err(|e| match e {
                crate::McpError::Rpc {
                    code: -32602,
                    message,
                } => ToolError::InvalidInput(message),
                // transport trouble may pass; the server's own errors are reported to the model as they are
                crate::McpError::Rpc { message, .. } => ToolError::failed(message),
                other => ToolError::transient(other.to_string()),
            })?;
        if r.is_error {
            return Err(ToolError::failed(if r.text.is_empty() {
                "the tool reported an error".to_string()
            } else {
                r.text
            }));
        }
        Ok(match r.structured {
            Some(v) if r.text.is_empty() => ToolOutput::json(v),
            _ => ToolOutput::text(if r.text.is_empty() {
                "(no output)".to_string()
            } else {
                r.text
            }),
        })
    }

    async fn health(&self) -> Health {
        match self.client.ping().await {
            Ok(()) => Health::Healthy,
            Err(e) => Health::Unhealthy(e.to_string()),
        }
    }
}
