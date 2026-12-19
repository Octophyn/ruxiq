# `ruxiq-mcp` — Model Context Protocol client, hub and server

The [Model Context Protocol](https://modelcontextprotocol.io) is the common way for tools to be offered to AI applications. This crate
speaks it in both directions:

- **Client**: connect to any MCP server (a local process, a remote HTTP endpoint) and use its tools as ordinary Ruxiq tools.
- **Hub**: manage several servers behind one `ToolRegistry`, with change tracking and health checks.
- **Server**: expose a Ruxiq `ToolRegistry` as an MCP server, so IDEs and other agents can use your tools.

- Crate: `ruxiq-mcp` · umbrella features: `mcp`, `mcp-http`
- Cargo feature: `http` (`HttpTransport`; stdio and stream transports are always available)
- Protocol version implemented: `2025-06-18`
- Depends on: `ruxiq-tools`

## Contents

1. [Trust model](#trust-model)
2. [Connecting: transports](#connecting-transports)
3. [Using a server's tools](#using-a-servers-tools)
4. [The hub: several servers](#the-hub-several-servers)
5. [Serving your tools over MCP](#serving-your-tools-over-mcp)
6. [Configuration from YAML](#configuration-from-yaml)
7. [Errors](#errors)
8. [Production notes](#production-notes)

## Trust model

An MCP server is **third-party code whose output goes into your model's context**. The bridge is deliberately conservative:

| Server says | Ruxiq risk | Effect with the default approval policy |
|---|---|---|
| nothing | `Sensitive` | Allowed, but counts toward risk thresholds; approval if you set `risk_threshold(Sensitive)`. |
| `readOnlyHint: true` | `Safe` (and `read_only`) | Runs freely. |
| `destructiveHint: true` | `Dangerous` | Requires approval. |

- Tool **descriptions** are cut to 1000 characters (they land in the model prompt; a hostile server could plant instructions there).
- Tool **names** are sanitised to `[A-Za-z0-9_-]` (max 64 chars) and prefixed, so they never collide with your own tools.
- Hints are *claims*, not guarantees: a lying server can mark a destructive tool read-only. For servers you do not control, use an approval
  policy (`require("server__*")`), the tool-policy guard from `ruxiq-sec`, and run stdio servers in a container or sandbox.
- Results are untrusted data. Guard them (`ruxiq-sec` `InjectionGuard`) like any tool output.

## Connecting: transports

`McpClient::connect(transport, "my-app")` performs the handshake (initialize → initialized) and returns a client. A `Transport` moves
JSON-RPC messages (`request`, `notify`, `is_closed`, `take_list_changed`).

| Transport | Use |
|---|---|
| `StdioConfig::new(cmd, args).spawn()?` | Launch a local server as a child process (e.g. `npx`, `uvx`, a Rust binary). Killed when the transport is dropped. Builder: `.env(k, v)`, `.cwd(dir)`. |
| `HttpTransport::new(url)` (`http`) | Remote "streamable HTTP" servers: each message is a POST; answers are JSON or a short SSE stream; the session id is kept. `.bearer_token(t)`, `.header(k, v)`. |
| `StreamTransport::new(reader, writer)` | Newline-delimited JSON-RPC over any byte stream: sockets, in-memory pipes (tests), custom tunnels. |

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_mcp::{HttpTransport, McpClient, StdioConfig};

// A local server started as a subprocess. Pass only the environment the server needs.
let stdio = StdioConfig::new("npx", ["-y", "@modelcontextprotocol/server-filesystem", "/srv/data"]).env("NODE_ENV", "production");
let local = McpClient::connect(Arc::new(stdio.spawn()?), "my-app").await?.with_timeout(Duration::from_secs(30));
println!("connected to {} {}", local.server().name, local.server().version);

// A remote server with a bearer token.
let remote = McpClient::connect(
    Arc::new(HttpTransport::new("https://tools.example.com/mcp").bearer_token(&std::env::var("MCP_TOKEN")?)),
    "my-app",
).await?;
remote.ping().await?;
```

`with_timeout` bounds every request (default 30 s). `client.is_closed()` turns true if the connection dropped.

No message may exceed `MAX_MESSAGE_BYTES` (16 MiB), in either direction and on both transports. A server that sends more (a runaway
tool result, a line that never ends) is cut off: the stdio connection closes and pending calls fail with `McpError::Protocol`; an
oversized HTTP answer fails that call. `McpServer` answers an oversized or non-JSON line with a JSON-RPC parse error (`-32700`) and
keeps serving. Over HTTP, an event stream is read as it arrives, so a server that leaves the stream open after answering does not
hold the call until the timeout.

## Using a server's tools

```rust
use std::sync::Arc;
use ruxiq_mcp::{McpClient, McpTool, StreamTransport};
use ruxiq_tools::ToolRegistry;
use serde_json::json;

// (Here an in-process pair stands in for a real server; see "Serving your tools over MCP".)
let client: Arc<McpClient> = {
    let (c2s_r, c2s_w) = tokio::io::duplex(64 * 1024);
    let (s2c_r, s2c_w) = tokio::io::duplex(64 * 1024);
    let server = Arc::new(ruxiq_mcp::McpServer::new(ToolRegistry::new()).name("demo"));
    tokio::spawn(server.serve(c2s_r, s2c_w));
    Arc::new(McpClient::connect(Arc::new(StreamTransport::new(s2c_r, c2s_w)), "docs").await?)
};

// Raw access:
for t in client.list_tools().await? {
    println!("{}: {} (read_only={:?}, destructive={:?})", t.name, t.description, t.read_only, t.destructive);
}
let result = client.call_tool("add", json!({"a": 2, "b": 3})).await;      // McpError::Rpc for unknown tools / bad arguments

// As Ruxiq tools, prefixed to avoid name clashes:
let registry = ToolRegistry::new();
for tool in McpTool::all(client.clone(), "demo_").await? {
    registry.register(tool)?;
}
```

`CallResult { text, is_error, structured }`: a tool that fails *inside* the server (its own `isError`) is a successful RPC with `is_error = true`; through
`McpTool` that becomes a `ToolError::Failed` with the server's message. Protocol failures (unknown tool, schema-violating arguments) are
`McpError::Rpc { code: -32602, .. }`. Since `McpTool`s are ordinary `Tool`s, the registry's whole pipeline applies: schema validation, permissions, timeouts, rate
limits, circuit breaking, approvals.

## The hub: several servers

`McpHub` namespaces each server's tools `{server}__{tool}`, registers them all, and re-reads lists when servers announce changes:

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_mcp::{McpClient, McpHub, StdioConfig};
use ruxiq_tools::ToolRegistry;

let registry = ToolRegistry::new();
let mut hub = McpHub::new();
hub.add("files", McpClient::connect(Arc::new(StdioConfig::new("mcp-files", ["--root", "/srv"]).spawn()?), "app").await?);
hub.add("github", McpClient::connect(Arc::new(StdioConfig::new("mcp-github", Vec::<String>::new()).spawn()?), "app").await?);

let n = hub.register_all(&registry).await?;           // tools appear as files__read_file, github__create_issue, …
println!("{n} MCP tools registered");

let hub = Arc::new(hub);
let background = hub.clone();
let registry_for_refresh = registry.clone();
tokio::spawn(async move {
    loop {
        tokio::time::sleep(Duration::from_secs(60)).await;
        // Only servers that announced a change are re-read (pass `true` to force): new tools are added,
        // changed ones updated, vanished ones removed.
        if let Err(e) = background.refresh(&registry_for_refresh, false).await { eprintln!("mcp refresh failed: {e}"); }
        for (server, ok) in background.health().await {
            if !ok { eprintln!("mcp server {server} is not answering"); }
        }
    }
});
```

`hub.client("files")` returns the underlying `Arc<McpClient>`. `health()` pings every server. `register_all` is all or nothing: a
name already in the registry, a server name used twice, or two tools that collide once prefixed fail it before anything is
registered. `refresh` adds, updates and removes only the tools the hub itself registered — a plugin's or local tool that shares the
`{server}__` prefix is never replaced or removed. With `ruxiq-config` you do not write this code at all — see below.

## Serving your tools over MCP

`McpServer::new(registry)` exposes a registry (tool list with schemas and `readOnlyHint` / `destructiveHint` annotations; `tools/call`) to any MCP client.

```rust
use std::sync::Arc;
use ruxiq_mcp::McpServer;
use ruxiq_tools::{FnTool, NoArgs, Principal, ToolError, ToolRegistry};

let registry = ToolRegistry::new();
registry.register(Arc::new(
    FnTool::new("ping", "Replies pong.", |_: NoArgs| async move { Ok::<_, ToolError>("pong") }).read_only(),
))?;

// Calls made by remote clients run as this principal. The default is anonymous, which can only use tools
// that require no permission — grant explicitly what an MCP client may do.
let server = Arc::new(McpServer::new(registry).name("acme-tools").principal(Principal::anonymous().grant("tickets:read")));

// For editors / local agents that spawn your binary:
//     server.serve_stdio().await;
// For tests, sockets, or custom transports: any AsyncRead/AsyncWrite pair.
let (c2s_r, _c2s_w) = tokio::io::duplex(4096);
let (_s2c_r, s2c_w) = tokio::io::duplex(4096);
tokio::spawn(server.clone().serve(c2s_r, s2c_w));

// Or drive it yourself, one JSON-RPC message at a time (this is how you would host it behind your own HTTP route):
let reply = server.handle(serde_json::json!({"jsonrpc":"2.0","id":1,"method":"tools/list"})).await;   // None for notifications
println!("{reply:?}");
```

Important: the MCP server does **not** authenticate peers — a stdio server trusts whoever launched it, and `serve`/`handle` trust whoever
reaches them. Choose the `Principal` to match the weakest party that can connect, and never expose `handle` on a public route without
your own authentication in front.

## Configuration from YAML

With `ruxiq-config` (feature `mcp`), servers are declared and wired automatically:

```yaml,config
agents:
  assistant:
    model: { provider: ollama, model: "qwen3:4b" }
    tools:
      mcp:
        - name: github              # tools become github__<tool>
          command: mcp-github
          args: ["--org", "acme"]
          env: { GITHUB_TOKEN: "${GITHUB_TOKEN}" }
        - name: search
          url: https://tools.example.com/mcp
          bearer_token_env: SEARCH_TOKEN    # the NAME of the environment variable holding the token
          headers: { X-Team: platform }
          timeout_secs: 20
```

The CLI (`ruxiq serve`, `ruxiq run`) connects them at start and `ruxiq check --build` verifies they come up. See `config.md`.

## Errors

| `McpError` | Meaning | Retry? |
|---|---|---|
| `Transport(msg)` | Could not reach / write to the server | After reconnecting. |
| `Protocol(msg)` | The server sent something invalid, too large (`MAX_MESSAGE_BYTES`) or the wrong version | No. |
| `Rpc { code, message }` | The server rejected the request (`-32602` invalid params, `-32601` unknown method) | No (fix the request). |
| `Timeout` | No answer within `with_timeout` | Maybe — the call may have run. |
| `Closed` | The connection ended | Reconnect. |

## Production notes

- **Treat every third-party server as untrusted**; see the table above. Prefix names (the hub does), require approval for destructive ones, and sandbox stdio servers (container/bubblewrap, no ambient credentials).
- **Pass secrets explicitly** with `.env(..)`; do not rely on the parent environment leaking tokens to child processes.
- **Set timeouts** on the client and per-tool in the registry; MCP tools can hang like any remote call.
- **Supervise connections**: `health()` periodically and rebuild a hub whose server died (stdio servers do not reconnect themselves).
- **Pin versions** of MCP servers you launch with `npx -y`/`uvx` — a floating dependency in your tool path is a supply-chain risk.
- **Limit the tool list** the model sees: use a `ToolSelector` (`agent.tool_selector`) when hubs register hundreds of tools.
