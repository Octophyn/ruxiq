use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::error::{McpError, Result};
use crate::transport::Transport;

/// MCP over HTTP ("streamable HTTP"): each message is a POST; the answer is JSON or a short
/// server-sent-event stream. Keeps the session id the server hands out.
///
/// Answers are read to the end before returning, so progress notifications are not surfaced.
pub struct HttpTransport {
    client: reqwest::Client,
    url: String,
    headers: HashMap<String, String>,
    session: Mutex<Option<String>>,
    next_id: AtomicU64,
}

/// Follows redirects only within the origin of the original request (at most
/// five): credentials sent as custom headers (`x-api-key`, `api-key`, …) are not
/// stripped by the HTTP client on a redirect, so another host must never get them.
fn same_origin_redirects() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        let same = attempt
            .previous()
            .first()
            .is_some_and(|first| first.origin() == attempt.url().origin());
        if same && attempt.previous().len() <= 5 {
            attempt.follow()
        } else {
            attempt.stop()
        }
    })
}

impl HttpTransport {
    /// A transport for the server at `url` (Streamable HTTP).
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            // `Client::builder().build()` only fails on TLS backend misconfiguration
            client: reqwest::Client::builder()
                .redirect(same_origin_redirects())
                .build()
                .unwrap_or_default(),
            url: url.into(),
            headers: HashMap::new(),
            session: Mutex::new(None),
            next_id: AtomicU64::new(1),
        }
    }

    /// An extra header on every request, e.g. an API key.
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(name.into(), value.into());
        self
    }

    /// `Authorization: Bearer <token>`.
    pub fn bearer_token(self, token: &str) -> Self {
        self.header("Authorization", format!("Bearer {token}"))
    }

    async fn post(&self, body: Value, timeout: Duration) -> Result<reqwest::Response> {
        let mut req = self
            .client
            .post(&self.url)
            .timeout(timeout)
            .header("Accept", "application/json, text/event-stream")
            .header("Content-Type", "application/json")
            .header("MCP-Protocol-Version", crate::PROTOCOL_VERSION)
            .body(body.to_string());
        for (k, v) in &self.headers {
            req = req.header(k, v);
        }
        if let Some(s) = self
            .session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            req = req.header("Mcp-Session-Id", s);
        }
        let resp = req.send().await.map_err(|e| {
            if e.is_timeout() {
                McpError::Timeout
            } else {
                McpError::Transport(e.to_string())
            }
        })?;
        if let Some(s) = resp
            .headers()
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
        {
            *self.session.lock().unwrap_or_else(|e| e.into_inner()) = Some(s.to_string());
        }
        if !resp.status().is_success() {
            return Err(McpError::Transport(format!(
                "the server answered HTTP {}",
                resp.status()
            )));
        }
        Ok(resp)
    }
}

/// Length of the prefix of `bytes` that holds only complete events (up to the last blank line).
fn last_event_end(bytes: &[u8]) -> Option<usize> {
    let lf = bytes.windows(2).rposition(|w| w == b"\n\n").map(|i| i + 2);
    let crlf = bytes
        .windows(4)
        .rposition(|w| w == b"\r\n\r\n")
        .map(|i| i + 4);
    lf.max(crlf)
}

/// Finds the JSON-RPC response with `id` in a server-sent-event body.
fn from_sse(body: &str, id: u64) -> Option<Value> {
    body.replace("\r\n", "\n").split("\n\n").find_map(|event| {
        let data: String = event
            .lines()
            .filter_map(|l| l.strip_prefix("data:"))
            .map(str::trim_start)
            .collect::<Vec<_>>()
            .join("\n");
        let v: Value = serde_json::from_str(&data).ok()?;
        (v.get("id").and_then(Value::as_u64) == Some(id) && v.get("method").is_none()).then_some(v)
    })
}

#[async_trait]
impl Transport for HttpTransport {
    async fn request(&self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let resp = self
            .post(
                json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}),
                timeout,
            )
            .await?;
        let is_sse = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|c| c.starts_with("text/event-stream"));
        let too_large = || {
            McpError::Protocol(format!(
                "the answer is larger than {} bytes",
                crate::MAX_MESSAGE_BYTES
            ))
        };
        if resp
            .content_length()
            .is_some_and(|n| n > crate::MAX_MESSAGE_BYTES as u64)
        {
            return Err(too_large());
        }
        let mut resp = resp;
        let mut bytes: Vec<u8> = Vec::new();
        let mut answer = None;
        let mut parsed = 0; // bytes of complete events already searched
        // read incrementally: never more than the cap, and an event stream the server keeps open
        // after answering does not hold the call until the timeout
        while let Some(chunk) = resp.chunk().await.map_err(|e| {
            if e.is_timeout() {
                McpError::Timeout
            } else {
                McpError::Transport(e.to_string())
            }
        })? {
            if bytes.len() + chunk.len() > crate::MAX_MESSAGE_BYTES {
                return Err(too_large());
            }
            bytes.extend_from_slice(&chunk);
            if is_sse
                && chunk.contains(&b'\n')
                && let Some(end) = last_event_end(&bytes[parsed..])
            {
                answer = from_sse(&String::from_utf8_lossy(&bytes[parsed..parsed + end]), id);
                parsed += end;
                if answer.is_some() {
                    break;
                }
            }
        }
        let body = String::from_utf8_lossy(&bytes);
        let msg: Value = if is_sse {
            match answer.or_else(|| from_sse(&String::from_utf8_lossy(&bytes[parsed..]), id)) {
                Some(v) => v,
                None => {
                    return Err(McpError::Protocol(
                        "the event stream ended without an answer".into(),
                    ));
                }
            }
        } else {
            serde_json::from_str(&body)
                .map_err(|e| McpError::Protocol(format!("the answer is not JSON: {e}")))?
        };
        match msg.get("error") {
            Some(e) => Err(McpError::Rpc {
                code: e["code"].as_i64().unwrap_or(-32000),
                message: e["message"].as_str().unwrap_or("unknown error").to_string(),
            }),
            None => Ok(msg.get("result").cloned().unwrap_or(Value::Null)),
        }
    }

    async fn notify(&self, method: &str, params: Value) -> Result<()> {
        self.post(
            json!({"jsonrpc": "2.0", "method": method, "params": params}),
            Duration::from_secs(30),
        )
        .await
        .map(|_| ())
    }

    fn is_closed(&self) -> bool {
        false
    }
}
