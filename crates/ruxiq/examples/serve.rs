//! Serving agents over HTTP with API keys and per-agent permissions.
//!
//! ```text
//! cargo run -p ruxiq --example serve --features serve                 # starts, calls itself once, stops
//! RUXIQ_API_KEY=... cargo run -p ruxiq --example serve --features serve -- --listen 127.0.0.1:8080
//! ```
//!
//! With `--listen` it keeps serving until Ctrl-C; try
//! `curl localhost:8080/v1/agents/assistant/run -H "Authorization: Bearer $RUXIQ_API_KEY" -H 'content-type: application/json' -d '{"input":"hello"}'`.
//! For TLS see `Server::serve_tls`; to put the API inside your own axum application use `Server::router`.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};

use ruxiq::prelude::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use serde_json::{Value, json};

/// A key from the environment; a throwaway random one for the self-test.
fn api_key() -> String {
    std::env::var("RUXIQ_API_KEY")
        .ok()
        .filter(|k| !k.trim().is_empty())
        .unwrap_or_else(|| {
            let mut h = RandomState::new().build_hasher();
            h.write_u64(std::process::id().into());
            format!("dev-{:016x}", h.finish())
        })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let listen = std::env::args().skip_while(|a| a != "--listen").nth(1);

    let agent = Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(vec![
            Reply::text(
                "Hello from Ruxiq!"
            );
            100
        ])))
        .name("assistant")
        .build()?,
    );
    let key = api_key();
    let keys = ApiKeys::new().key(
        key.clone(),
        Principal::anonymous()
            .subject("alice")
            .tenant("acme")
            .grant("agents:assistant:run"),
    );
    let server = Server::new(Arc::new(keys))
        .agent("assistant", agent)
        .require_permission("agents:{agent}:run"); // `{agent}` becomes the agent's name

    let addr = listen.as_deref().unwrap_or("127.0.0.1:0").parse()?;
    let listener = Server::bind(addr).await?;
    let addr = listener.local_addr()?;
    println!("serving on http://{addr}");

    if listen.is_some() {
        let ctrl_c = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        server.serve_with_shutdown(listener, ctrl_c).await?; // lets in-flight requests finish
        return Ok(());
    }

    tokio::spawn(server.serve(listener));
    let client = reqwest::Client::new();
    let url = format!("http://{addr}/v1/agents/assistant/run");
    let reply: Value = client
        .post(&url)
        .bearer_auth(&key)
        .json(&json!({"input": "hello"}))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    println!("POST /v1/agents/assistant/run -> {}", reply["output"]);

    let denied = client
        .post(&url)
        .bearer_auth("wrong-key")
        .json(&json!({"input": "hi"}))
        .send()
        .await?;
    println!("with a wrong key -> {}", denied.status());
    Ok(())
}
