//! HTTP plumbing the built-in providers use, public so custom providers can reuse it (feature `http`).
//!
//! * [`build_client`] — a `reqwest::Client` with the crate's TLS setup.
//! * [`check_status`] — passes successful responses through and maps the rest to the right [`ModelError`]
//!   (401/403 → `Auth`, 429 → `RateLimited` with `Retry-After`, other statuses → `Provider`).
//! * [`sse_events`] / [`SseParser`] — Server-Sent Events, tolerant of arbitrary chunk splits.
//! * [`ndjson_values`] — newline-delimited JSON streams.
//!
//! Pair them with [`crate::reliability::with_retry`] for the per-attempt timeout and retries. `reqwest` is
//! re-exported so your provider uses the same version.

pub use reqwest;

use std::time::Duration;

use async_stream::try_stream;
use futures_util::{Stream, StreamExt};

use crate::error::ModelError;

/// A client for provider APIs. Redirects are followed only within the original
/// origin, so API keys never reach another host.
pub fn build_client() -> Result<reqwest::Client, ModelError> {
    reqwest::Client::builder()
        .redirect(same_origin_redirects())
        .build()
        .map_err(|e| ModelError::Config(format!("failed to build http client: {e}")))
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

/// Pulls a human readable message out of a provider error body.
fn error_message(body: &str) -> String {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| {
            // `{"error": {"message": ..}}` (OpenAI, Anthropic, Gemini) or `{"error": ".."}` (Ollama)
            v.pointer("/error/message")
                .or_else(|| v.get("error"))
                .and_then(|m| m.as_str())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| body.trim().to_owned())
}

/// Passes successful responses through; converts the rest into a [`ModelError`].
pub async fn check_status(resp: reqwest::Response) -> Result<reqwest::Response, ModelError> {
    if resp.status().is_success() {
        return Ok(resp);
    }
    let status = resp.status().as_u16();
    let retry_after = resp
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(Duration::from_secs);
    let body = resp.text().await.unwrap_or_default();
    Err(ModelError::from_status(
        status,
        error_message(&body),
        retry_after,
    ))
}

/// One Server-Sent Event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    /// The `event:` field.
    pub event: Option<String>,
    /// The `data:` lines, joined.
    pub data: String,
}

/// Incremental Server-Sent-Events parser; tolerant of arbitrary chunk splits.
#[derive(Default)]
pub struct SseParser {
    buf: Vec<u8>,
    event: Option<String>,
    data: Vec<String>,
}

impl SseParser {
    /// Feeds bytes in; returns the events they completed.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<SseEvent> {
        self.buf.extend_from_slice(bytes);
        let mut events = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let raw: Vec<u8> = self.buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&raw);
            let line = line.trim_end_matches(['\n', '\r']);
            if line.is_empty() {
                if !self.data.is_empty() {
                    events.push(SseEvent {
                        event: self.event.take(),
                        data: self.data.join("\n"),
                    });
                    self.data.clear();
                }
                self.event = None;
            } else if line.starts_with(':') {
                // comment / keep-alive
            } else if let Some(v) = line.strip_prefix("data:") {
                self.data.push(v.strip_prefix(' ').unwrap_or(v).to_owned());
            } else if let Some(v) = line.strip_prefix("event:") {
                self.event = Some(v.trim().to_owned());
            }
        }
        events
    }
}

/// Turns an HTTP response body into a stream of SSE events.
pub fn sse_events(
    resp: reqwest::Response,
) -> impl Stream<Item = Result<SseEvent, ModelError>> + Send {
    try_stream! {
        let mut parser = SseParser::default();
        let mut bytes = resp.bytes_stream();
        while let Some(chunk) = bytes.next().await {
            let chunk = chunk.map_err(|e| ModelError::Stream(e.to_string()))?;
            for event in parser.push(&chunk) {
                yield event;
            }
        }
        // flush a trailing event that was not terminated by a blank line
        for event in parser.push(b"\n\n") {
            yield event;
        }
    }
}

/// Turns a newline-delimited JSON body into a stream of values (Ollama streams this way).
pub fn ndjson_values(
    resp: reqwest::Response,
) -> impl Stream<Item = Result<serde_json::Value, ModelError>> + Send {
    try_stream! {
        let mut buf: Vec<u8> = Vec::new();
        let mut bytes = resp.bytes_stream();
        while let Some(chunk) = bytes.next().await {
            let chunk = chunk.map_err(|e| ModelError::Stream(e.to_string()))?;
            buf.extend_from_slice(&chunk);
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                if line.iter().any(|b| !b.is_ascii_whitespace()) {
                    yield serde_json::from_slice(&line)?;
                }
            }
        }
        if buf.iter().any(|b| !b.is_ascii_whitespace()) {
            yield serde_json::from_slice(&buf)?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_events_split_across_chunks() {
        let mut p = SseParser::default();
        assert!(p.push(b"event: message_st").is_empty());
        assert!(p.push(b"art\r\ndata: {\"a\":").is_empty());
        let ev = p.push(b"1}\r\n\r\ndata: [DONE]\n\n");
        assert_eq!(
            ev,
            vec![
                SseEvent {
                    event: Some("message_start".into()),
                    data: "{\"a\":1}".into()
                },
                SseEvent {
                    event: None,
                    data: "[DONE]".into()
                },
            ]
        );
    }

    #[test]
    fn ignores_comments_and_joins_multiline_data() {
        let mut p = SseParser::default();
        let ev = p.push(b": ping\ndata: a\ndata: b\n\n");
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].data, "a\nb");
    }

    #[test]
    fn handles_multibyte_split() {
        let mut p = SseParser::default();
        let bytes = "data: h\u{e9}llo\n\n".as_bytes();
        let (a, b) = bytes.split_at(8); // splits inside the 2-byte char
        assert!(p.push(a).is_empty());
        assert_eq!(p.push(b)[0].data, "h\u{e9}llo");
    }

    #[test]
    fn extracts_error_message() {
        assert_eq!(error_message(r#"{"error":{"message":"nope"}}"#), "nope");
        assert_eq!(error_message("  plain "), "plain");
        assert_eq!(
            error_message(r#"{"error":"model not found"}"#),
            "model not found"
        );
    }
}
