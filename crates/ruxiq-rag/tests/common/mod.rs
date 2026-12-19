//! Tiny programmable HTTP server for provider/backend integration tests.
#![allow(dead_code)]

use std::sync::{Arc, Mutex};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

#[derive(Debug, Clone)]
pub struct Recorded {
    pub method: String,
    pub path: String,
    pub headers: String,
    pub body: String,
}

impl Recorded {
    pub fn json(&self) -> serde_json::Value {
        serde_json::from_str(&self.body).unwrap_or_default()
    }
}

pub struct Canned {
    pub status: u16,
    pub body: String,
    pub content_type: String,
    /// Extra response headers as (name, value).
    pub headers: Vec<(String, String)>,
}

impl Canned {
    pub fn header(mut self, name: &str, value: &str) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }
}

pub fn json(status: u16, body: serde_json::Value) -> Canned {
    with_type(status, "application/json", body.to_string())
}

pub fn with_type(status: u16, content_type: &str, body: impl Into<String>) -> Canned {
    Canned {
        status,
        body: body.into(),
        content_type: content_type.into(),
        headers: vec![],
    }
}

pub fn html(body: &str) -> Canned {
    with_type(200, "text/html; charset=utf-8", body)
}

pub struct MockServer {
    pub addr: std::net::SocketAddr,
    pub requests: Arc<Mutex<Vec<Recorded>>>,
}

impl MockServer {
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn recorded(&self) -> Vec<Recorded> {
        self.requests.lock().unwrap().clone()
    }
}

/// Answers every request by calling `handler`, and records each one.
pub async fn serve<F>(handler: F) -> MockServer
where
    F: Fn(&Recorded) -> Canned + Send + Sync + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let log = requests.clone();
    let handler = Arc::new(handler);

    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            let (log, handler) = (log.clone(), handler.clone());
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 8192];
                let (head_end, content_length) = loop {
                    let n = sock.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&buf[..pos]).to_lowercase();
                        let len = head
                            .lines()
                            .find_map(|l| l.strip_prefix("content-length:"))
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        break (pos + 4, len);
                    }
                };
                while buf.len() < head_end + content_length {
                    let n = sock.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }
                let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
                let mut first = head.lines().next().unwrap_or_default().split_whitespace();
                let recorded = Recorded {
                    method: first.next().unwrap_or_default().to_owned(),
                    path: first.next().unwrap_or_default().to_owned(),
                    headers: head.to_lowercase(),
                    body: String::from_utf8_lossy(&buf[head_end..]).to_string(),
                };
                let canned = handler(&recorded);
                log.lock().unwrap().push(recorded);
                let extra: String = canned
                    .headers
                    .iter()
                    .map(|(k, v)| format!("{k}: {v}\r\n"))
                    .collect();
                let reply = format!(
                    "HTTP/1.1 {} X\r\ncontent-type: {}\r\n{extra}content-length: {}\r\nconnection: close\r\n\r\n{}",
                    canned.status,
                    canned.content_type,
                    canned.body.len(),
                    canned.body
                );
                let _ = sock.write_all(reply.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });

    MockServer { addr, requests }
}

// ------------------------------------------------------------------ scripted LLM

use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use ruxiq_models::error::ModelError;
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::Prompt;
use ruxiq_models::response::{ChatResponse, ChatStream};
use serde_json::Value;

type Script = dyn Fn(&Prompt, &Value) -> std::result::Result<Value, ModelError> + Send + Sync;

/// A model whose structured answers come from a closure, recording every prompt it sees.
pub struct FnLlm {
    script: Box<Script>,
    pub prompts: Mutex<Vec<Prompt>>,
    calls: AtomicUsize,
}

impl FnLlm {
    pub fn new(
        script: impl Fn(&Prompt, &Value) -> std::result::Result<Value, ModelError>
        + Send
        + Sync
        + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            script: Box::new(script),
            prompts: Mutex::new(vec![]),
            calls: AtomicUsize::new(0),
        })
    }

    /// Always answers with `value`.
    pub fn fixed(value: Value) -> Arc<Self> {
        Self::new(move |_, _| Ok(value.clone()))
    }

    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    pub fn last_prompt(&self) -> Prompt {
        self.prompts
            .lock()
            .unwrap()
            .last()
            .cloned()
            .expect("the model was called")
    }
}

#[async_trait]
impl LLM for FnLlm {
    fn provider(&self) -> &str {
        "fn"
    }
    fn model(&self) -> &str {
        "fn-1"
    }
    async fn run(&self, prompt: Prompt) -> std::result::Result<ChatResponse, ModelError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let answer = (self.script)(&prompt, &Value::Null)?;
        self.prompts.lock().unwrap().push(prompt);
        let text = match answer {
            Value::String(s) => s,
            other => other.to_string(),
        };
        Ok(ChatResponse::new(text, "fn-1"))
    }
    async fn stream(&self, _: Prompt) -> std::result::Result<ChatStream, ModelError> {
        Err(ModelError::Unsupported("stream".into()))
    }
    async fn run_json(
        &self,
        prompt: Prompt,
        schema: Value,
    ) -> std::result::Result<ChatResponse, ModelError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let answer = (self.script)(&prompt, &schema)?;
        self.prompts.lock().unwrap().push(prompt);
        Ok(ChatResponse::new(answer.to_string(), "fn-1"))
    }
}
