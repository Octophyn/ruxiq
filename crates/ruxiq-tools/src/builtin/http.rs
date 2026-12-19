use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::clip;
use super::egress::Egress;
use crate::{Risk, Tool, ToolContext, ToolError, ToolOutput, ToolSpec, schema_of};

#[derive(Deserialize, JsonSchema)]
struct Args {
    /// An http or https URL.
    url: String,
}

/// Fetches a URL with GET. Refuses loopback, private, link-local and metadata addresses
/// (checked after DNS resolution), does not follow redirects, and bounds time and size.
/// Optionally restricted to a list of hosts.
pub struct HttpGetTool {
    spec: ToolSpec,
    client: reqwest::Client,
    egress: Egress,
    max_bytes: usize,
}

impl HttpGetTool {
    /// An `http_get` tool that refuses private addresses, keeping up to 256 KiB.
    pub fn new() -> Self {
        let mut spec = ToolSpec::new(
            "http_get",
            "Fetches a web page or API response with an HTTP GET and returns the body as text.",
            schema_of::<Args>(),
        );
        spec.tags = vec!["http".into(), "web".into(), "fetch".into()];
        spec.read_only = true;
        spec.idempotent = true;
        spec.risk = Risk::Safe;
        spec.retry = crate::RetryPolicy::exponential(2, Duration::from_millis(200));
        Self {
            spec,
            client: Egress::default().client(Duration::from_secs(20)),
            egress: Egress::default(),
            max_bytes: 256 * 1024,
        }
    }

    /// Only these hosts (exact match) may be fetched.
    pub fn allow_hosts(mut self, hosts: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.egress.hosts = Some(hosts.into_iter().map(Into::into).collect());
        self
    }

    /// Longest response kept (default 256 KiB).
    pub fn max_bytes(mut self, n: usize) -> Self {
        self.max_bytes = n.max(1);
        self
    }

    /// Permits loopback and private addresses. Only for tests and trusted internal use.
    pub fn allow_private_addresses(mut self) -> Self {
        self.egress.allow_private = true;
        self.client = self.egress.client(Duration::from_secs(20));
        self
    }
}

impl Default for HttpGetTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for HttpGetTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, _ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        let a: Args =
            serde_json::from_value(input).map_err(|e| ToolError::InvalidInput(e.to_string()))?;
        let url = self.egress.check(&a.url).await?;
        let resp = self
            .client
            .get(url)
            .send()
            .await
            .map_err(|e| ToolError::transient(format!("request failed: {e}")))?;
        let status = resp.status();
        if status.is_redirection() {
            let to = resp
                .headers()
                .get("location")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("?");
            return Err(ToolError::failed(format!(
                "redirected to {to}; call http_get again with that URL if it is wanted"
            )));
        }
        let mut body = Vec::new();
        let mut stream = resp.bytes_stream();
        let mut truncated = false;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|e| ToolError::transient(format!("read failed: {e}")))?;
            body.extend_from_slice(&chunk);
            if body.len() > self.max_bytes {
                truncated = true;
                break;
            }
        }
        let (text, clipped) = clip(&String::from_utf8_lossy(&body), self.max_bytes);
        let mut out = format!("status: {}\n\n{text}", status.as_u16());
        if truncated || clipped {
            out.push_str("\n[truncated]");
        }
        if status.is_server_error() {
            return Err(ToolError::transient(out));
        }
        Ok(ToolOutput::text(out))
    }
}
