//! A tiny OpenAI-compatible server on the loopback interface, for testing programs (the `ruxiq` binary, a service of
//! yours) that talk to a model over HTTP.
//!
//! Its replies are fixed rules, so tests are repeatable:
//!
//! * a message is answered with `reply: <message>`;
//! * `/call <tool> <json arguments>` asks for that tool call (if the tool was offered), and the tool's result is then
//!   reported as `the tool returned: <result>`.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};

use serde_json::{Value, json};

/// The running server. Its threads end with the process.
pub struct ModelServer {
    addr: SocketAddr,
}

impl ModelServer {
    /// Starts listening on a free loopback port.
    pub fn start() -> std::io::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                std::thread::spawn(move || {
                    // a client that hangs up early is not an error worth reporting
                    let _ = serve(stream);
                });
            }
        });
        Ok(Self { addr })
    }

    /// What to configure as the OpenAI `base_url`.
    pub fn base_url(&self) -> String {
        format!("http://{}/v1", self.addr)
    }
}

fn serve(stream: TcpStream) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut out = stream;
    let mut request_line = String::new();
    reader.read_line(&mut request_line)?;
    let mut length = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 || line.trim().is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            length = value.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body)?;
    if !request_line.starts_with("POST /v1/chat/completions ") {
        return respond(&mut out, "404 Not Found", "application/json", "{}");
    }
    let Ok(request) = serde_json::from_slice::<Value>(&body) else {
        return respond(&mut out, "400 Bad Request", "application/json", "{}");
    };
    let (text, call) = reply(&request);
    let model = request["model"].clone();
    let usage = json!({"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2});
    let tool_calls = call.map(|(name, arguments)| {
        json!([{"index": 0, "id": "call_1", "type": "function", "function": {"name": name, "arguments": arguments}}])
    });
    if request["stream"] == true {
        let mut events = String::new();
        let mut push = |v: Value| events.push_str(&format!("data: {v}\n\n"));
        for word in text.split_inclusive(' ') {
            push(json!({"model": model, "choices": [{"delta": {"content": word}}]}));
        }
        if let Some(calls) = tool_calls {
            push(json!({"model": model, "choices": [{"delta": {"tool_calls": calls}}]}));
        }
        push(json!({"model": model, "choices": [], "usage": usage}));
        events.push_str("data: [DONE]\n\n");
        respond(&mut out, "200 OK", "text/event-stream", &events)
    } else {
        let mut message = json!({"role": "assistant", "content": text});
        if let Some(calls) = tool_calls {
            message["tool_calls"] = calls;
        }
        let v = json!({"model": model, "choices": [{"message": message}], "usage": usage});
        respond(&mut out, "200 OK", "application/json", &v.to_string())
    }
}

/// The text to answer with, and the tool to call (name, arguments as a JSON string).
fn reply(request: &Value) -> (String, Option<(String, String)>) {
    let Some(last) = request["messages"].as_array().and_then(|m| m.last()) else {
        return ("reply: ".into(), None);
    };
    let content = last["content"].as_str().unwrap_or_default();
    if last["role"] == "tool" {
        return (format!("the tool returned: {content}"), None);
    }
    let Some(rest) = content.trim().strip_prefix("/call ") else {
        return (format!("reply: {content}"), None);
    };
    let (name, arguments) = rest.split_once(' ').unwrap_or((rest, "{}"));
    let offered: Vec<&str> = request["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|t| t["function"]["name"].as_str())
        .collect();
    if offered.contains(&name) {
        (String::new(), Some((name.into(), arguments.into())))
    } else {
        (
            format!("no tool called `{name}`; available: {}", offered.join(", ")),
            None,
        )
    }
}

fn respond(out: &mut TcpStream, status: &str, kind: &str, body: &str) -> std::io::Result<()> {
    write!(
        out,
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    out.flush()
}
