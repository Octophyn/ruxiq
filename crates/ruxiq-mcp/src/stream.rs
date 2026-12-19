use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, oneshot};

use crate::error::{McpError, Result};
use crate::transport::Transport;

/// One newline-delimited message read with [`read_message`].
pub(crate) enum Line {
    /// A complete message (without the newline).
    Message(String),
    /// The message passed the cap. Nothing after the cap was read: call
    /// [`skip_line`] to resynchronise, or give up on the connection.
    TooLarge,
    /// The input ended.
    End,
}

/// Reads the next newline-delimited message, never holding more than `max` bytes of it.
pub(crate) async fn read_message<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max: usize,
) -> std::io::Result<Line> {
    let mut buf: Vec<u8> = Vec::new();
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(if buf.is_empty() {
                Line::End
            } else {
                Line::Message(String::from_utf8_lossy(&buf).into_owned())
            });
        }
        let (take, done) = match available.iter().position(|b| *b == b'\n') {
            Some(i) => (i, true),
            None => (available.len(), false),
        };
        if buf.len() + take > max {
            return Ok(Line::TooLarge);
        }
        buf.extend_from_slice(&available[..take]);
        reader.consume(if done { take + 1 } else { take });
        if done {
            return Ok(Line::Message(String::from_utf8_lossy(&buf).into_owned()));
        }
    }
}

/// Discards input up to and including the next newline, without buffering it.
pub(crate) async fn skip_line<R: AsyncBufRead + Unpin>(reader: &mut R) -> std::io::Result<()> {
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(());
        }
        match available.iter().position(|b| *b == b'\n') {
            Some(i) => {
                reader.consume(i + 1);
                return Ok(());
            }
            None => {
                let n = available.len();
                reader.consume(n);
            }
        }
    }
}

type Pending = Mutex<HashMap<u64, oneshot::Sender<Result<Value>>>>;

struct Shared {
    pending: Pending,
    next_id: AtomicU64,
    out: mpsc::UnboundedSender<String>,
    closed: AtomicBool,
    list_changed: AtomicBool,
}

/// Newline-delimited JSON-RPC over any byte stream: a child process's pipes, a socket, or an
/// in-memory pipe in tests.
pub struct StreamTransport {
    shared: Arc<Shared>,
    // keeps a spawned process alive (and kills it on drop)
    _keep: Option<Box<dyn std::any::Any + Send + Sync>>,
}

impl StreamTransport {
    /// A transport over a reader and writer of newline-delimited JSON-RPC (pipes, sockets).
    pub fn new<R, W>(reader: R, writer: W) -> Self
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        Self::with_keepalive(reader, writer, None)
    }

    pub(crate) fn with_keepalive<R, W>(
        reader: R,
        mut writer: W,
        keep: Option<Box<dyn std::any::Any + Send + Sync>>,
    ) -> Self
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let (out, mut rx) = mpsc::unbounded_channel::<String>();
        let shared = Arc::new(Shared {
            pending: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            out,
            closed: AtomicBool::new(false),
            list_changed: AtomicBool::new(false),
        });

        tokio::spawn(async move {
            while let Some(line) = rx.recv().await {
                if writer.write_all(line.as_bytes()).await.is_err()
                    || writer.write_all(b"\n").await.is_err()
                    || writer.flush().await.is_err()
                {
                    break;
                }
            }
        });

        let s = shared.clone();
        tokio::spawn(async move {
            let mut reader = BufReader::new(reader);
            let mut failure = McpError::Closed;
            loop {
                let line = match read_message(&mut reader, crate::MAX_MESSAGE_BYTES).await {
                    Ok(Line::Message(line)) => line,
                    Ok(Line::TooLarge) => {
                        tracing::warn!(
                            "the MCP server sent a message over the size limit; closing"
                        );
                        failure = McpError::Protocol(format!(
                            "the server sent a message larger than {} bytes",
                            crate::MAX_MESSAGE_BYTES
                        ));
                        break;
                    }
                    Ok(Line::End) | Err(_) => break,
                };
                if line.trim().is_empty() {
                    continue;
                }
                let Ok(msg) = serde_json::from_str::<Value>(&line) else {
                    tracing::debug!("ignoring a line that is not JSON");
                    continue;
                };
                s.dispatch(msg);
            }
            s.closed.store(true, Ordering::SeqCst);
            for (_, tx) in s.pending.lock().unwrap_or_else(|e| e.into_inner()).drain() {
                let _ = tx.send(Err(match &failure {
                    McpError::Protocol(m) => McpError::Protocol(m.clone()),
                    _ => McpError::Closed,
                }));
            }
        });

        Self {
            shared,
            _keep: keep,
        }
    }
}

impl Shared {
    fn dispatch(&self, msg: Value) {
        let id = msg.get("id");
        let method = msg.get("method").and_then(Value::as_str);
        match (id, method) {
            // a response to one of our requests
            (Some(id), None) => {
                let Some(id) = id.as_u64() else { return };
                if let Some(tx) = self
                    .pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&id)
                {
                    let result = match msg.get("error") {
                        Some(e) => Err(McpError::Rpc {
                            code: e.get("code").and_then(Value::as_i64).unwrap_or(-32000),
                            message: e
                                .get("message")
                                .and_then(Value::as_str)
                                .unwrap_or("unknown error")
                                .to_string(),
                        }),
                        None => Ok(msg.get("result").cloned().unwrap_or(Value::Null)),
                    };
                    let _ = tx.send(result);
                }
            }
            // the server asking us something: answer pings, decline the rest
            (Some(id), Some(method)) => {
                let reply = if method == "ping" {
                    json!({"jsonrpc": "2.0", "id": id, "result": {}})
                } else {
                    json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": format!("`{method}` is not supported by this client")}})
                };
                let _ = self.out.send(reply.to_string());
            }
            (None, Some("notifications/tools/list_changed")) => {
                self.list_changed.store(true, Ordering::SeqCst)
            }
            _ => {}
        }
    }
}

/// Tells the server to stop working on a request nobody is waiting for any more.
struct CancelOnDrop {
    shared: Arc<Shared>,
    id: u64,
    armed: bool,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.shared
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.id);
            let note = json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": self.id, "reason": "the caller stopped waiting"}});
            let _ = self.shared.out.send(note.to_string());
        }
    }
}

#[async_trait]
impl Transport for StreamTransport {
    async fn request(&self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        if self.shared.closed.load(Ordering::SeqCst) {
            return Err(McpError::Closed);
        }
        let id = self.shared.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.shared
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, tx);
        let mut guard = CancelOnDrop {
            shared: self.shared.clone(),
            id,
            armed: true,
        };
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        self.shared
            .out
            .send(msg.to_string())
            .map_err(|_| McpError::Closed)?;
        let result = tokio::time::timeout(timeout, rx).await;
        match result {
            Ok(Ok(r)) => {
                guard.armed = false;
                r
            }
            Ok(Err(_)) => {
                guard.armed = false;
                Err(McpError::Closed)
            }
            Err(_) => Err(McpError::Timeout), // the guard cancels the request
        }
    }

    async fn notify(&self, method: &str, params: Value) -> Result<()> {
        let msg = json!({"jsonrpc": "2.0", "method": method, "params": params});
        self.shared
            .out
            .send(msg.to_string())
            .map_err(|_| McpError::Closed)
    }

    fn is_closed(&self) -> bool {
        self.shared.closed.load(Ordering::SeqCst)
    }

    fn take_list_changed(&self) -> bool {
        self.shared.list_changed.swap(false, Ordering::SeqCst)
    }
}
