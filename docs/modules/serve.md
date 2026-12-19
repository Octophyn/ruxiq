# `ruxiq-serve` — HTTP / SSE / WebSocket API for agents

Turns agents into a network service: run to completion, stream events live (SSE, NDJSON or WebSocket), answer approvals, cancel, inspect saved runs, and expose
Prometheus metrics. Every request is authenticated, and the authenticated `Principal` is the identity the agent's tools act as.

- Crate: `ruxiq-serve` · umbrella feature: `serve`
- Depends on: `ruxiq-agent`, `ruxiq-obs`, `ruxiq-tools`; built on `axum` 0.8
- Authentication implementations beyond API keys: `ruxiq-auth` (JWT/OIDC/introspection) — see `auth.md`
- Cargo features: `tls` (default), `graph` (threads of `ruxiq-graph` graphs)
- Same capabilities over gRPC: `grpc.md`; agent-to-agent protocol: `a2a.md`

## Contents

1. [Quick start](#quick-start)
2. [Endpoints](#endpoints)
3. [Request and response shapes](#request-and-response-shapes)
4. [Streaming: SSE, NDJSON, WebSocket](#streaming-sse-ndjson-websocket)
5. [Approvals and run inspection](#approvals-and-run-inspection)
6. [Graphs and threads](#graphs-and-threads)
7. [Authentication and authorization](#authentication-and-authorization)
8. [Server options](#server-options)
9. [TLS and mutual TLS](#tls-and-mutual-tls)
10. [Embedding in your own axum app](#embedding-in-your-own-axum-app)
11. [Errors](#errors)
12. [Production notes](#production-notes)

## Quick start

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_obs::Metrics;
use ruxiq_serve::{ApiKeys, Server};
use ruxiq_tools::Principal;

let metrics = Arc::new(Metrics::new());
let agent = Arc::new(
    Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Hello!")])))
        .name("assistant")
        .observer(metrics.clone())            // the same Metrics goes to the server for /metrics
        .build()?,
);

let keys = ApiKeys::new()
    .key("sk-alice-123", Principal::anonymous().subject("alice").tenant("acme").grant("agents:assistant:run"))
    .key("sk-ops-456", Principal::anonymous().subject("ops").tenant("acme").grant("agents:assistant:run").grant("agents:admin_tools:run"));

let server = Server::new(Arc::new(keys))
    .agent("assistant", agent)
    .metrics(metrics)
    .require_permission("agents:{agent}:run");          // per-agent permission, `{agent}` is replaced by the agent's name

let listener = Server::bind("127.0.0.1:8080".parse()?).await?;
let shutdown = async { let _ = tokio::signal::ctrl_c().await; };
// serve until Ctrl-C, letting in-flight requests finish:
tokio::spawn(server.serve_with_shutdown(listener, shutdown));
```

```sh
curl -s localhost:8080/v1/agents/assistant/run \
  -H 'Authorization: Bearer sk-alice-123' -H 'content-type: application/json' \
  -d '{"input": "Say hello"}'
# {"run_id":"run_…","status":{"status":"completed"},"output":"Hello!","pending_approvals":[],"usage":{…},"steps":1}
```

## Endpoints

| Method & path | Purpose |
|---|---|
| `GET /healthz` | Liveness, no authentication. |
| `GET /metrics` | Prometheus text (authenticated; 404 if no `Metrics` was given). |
| `GET /v1/agents` | `{"agents": ["assistant", …]}` |
| `POST /v1/agents/{name}/run` | Run to completion; returns the report. |
| `POST /v1/agents/{name}/stream` | Stream events as **SSE** (default) or **NDJSON** (`Accept: application/x-ndjson`). The last frame is the report. |
| `GET /v1/agents/{name}/ws` | WebSocket conversation. |
| `GET /v1/agents/{name}/runs/{id}` | A saved run's status, timeline and pending approvals (agent needs a `run_store`; otherwise 501). |
| `POST /v1/agents/{name}/runs/{id}/approvals` | Answer approval requests of a waiting run. |
| `POST /v1/agents/{name}/runs/{id}/cancel` | Cancel a run in progress — here, or on another instance sharing the agent's run store (`{"cancelled": true, "requested": true}`). |

## Request and response shapes

**Run / stream request**

```json,valid
{ "input": "Summarise today's tickets", "metadata": { "request_id": "req-9", "locale": "nb-NO" } }
```

`metadata` (an object) reaches every tool in `ToolContext::metadata`. A `traceparent` header joins the run to the caller's distributed trace.

**Report** (the `run` response; the final `report` frame of a stream)

```json,valid
{
  "run_id": "run_1a2b_3",
  "status": { "status": "completed" },
  "output": "…",
  "pending_approvals": [ { "call_id": "call_1", "tool": "refund", "arguments": {"order": 7}, "reason": "…", "risk": "dangerous" } ],
  "usage": { "prompt_tokens": 812, "completion_tokens": 96, "total_tokens": 908 },
  "steps": 2
}
```

`status` is the serialised `RunStatus`: an object tagged `status` — `{"status":"completed"}`, `{"status":"waiting_approval"}`, `{"status":"paused"}`, `{"status":"cancelled"}`, `{"status":"failed","reason":"…"}`, `{"status":"limit_reached","limit":"steps|tool_calls|tokens|cost"}` (gRPC flattens it to a string plus `detail`). A run that ends `failed` or `limit_reached` is still HTTP 200 —
the *call* worked; inspect `status`. HTTP errors are for bad requests, authentication, authorization and server faults.

**Error body**: `{"error": "message"}`.

## Streaming: SSE, NDJSON, WebSocket

**SSE** (`POST …/stream`): each agent event is an SSE frame whose `event:` is the event name (`run_started`, `step_started`, `text_delta`, `model_replied`, `tool_call_started`, `tool_call_finished`,
`approval_required`, `approval_decided`, `recovery`, `run_finished`) and `data:` is the event JSON; the last frame is `event: report` (or `event: error`). Keep-alive comments are sent every 15 s.

```sh
curl -N localhost:8080/v1/agents/assistant/stream -H 'Authorization: Bearer sk-alice-123' \
  -H 'content-type: application/json' -d '{"input":"tell me a story"}'
# event: run_started
# data: {"event":"run_started","run_id":"run_…","traceparent":null}
# event: text_delta
# data: {"event":"text_delta","step":0,"delta":"Once"}
# …
# event: report
# data: {"run_id":"…","status":{"status":"completed"},…}
```

**NDJSON**: send `Accept: application/x-ndjson`; one JSON object per line, the report and any error tagged with `"event":"report"` / `"event":"error"`. Easier than SSE for non-browser clients.

**Disconnects**: by default a client that goes away **cancels its run** (nobody is listening). Turn off with `.cancel_on_disconnect(false)` for fire-and-forget semantics (then use the run store to fetch results).

**WebSocket** (`GET …/ws`): a conversation over one socket. Client messages (JSON text frames):

| Message | Effect |
|---|---|
| `{"input": "hello"}` | Starts a run; after a *completed* run it continues the same conversation (`reply`). |
| `{"decisions": [{"call_id": "call_1", "decision": "approve"}]}` | Answers the pending approvals of the run that is waiting. Also `{"call_id":…, "decision":"deny","reason":"…"}` and `{"decision":"approve_with","arguments":{…}}`. |
| `{"cancel": true}` | Stops the run in progress. |

The server sends each event as a JSON frame (`{"event": "text_delta", …}`) and a `report` frame when the run stops; errors are `{"event":"error","error":"…"}`. Closing the socket cancels the run in progress.

Browser example:

```js
const ws = new WebSocket("wss://agents.example.com/v1/agents/assistant/ws");   // authenticate with the mechanism your Authenticator expects (see below)
ws.onmessage = (m) => { const e = JSON.parse(m.data); if (e.event === "text_delta") out.textContent += e.delta; };
ws.onopen = () => ws.send(JSON.stringify({ input: "Hello" }));
```

Browsers cannot set an `Authorization` header on WebSocket handshakes. Authenticate with a cookie your `Authenticator` understands, a same-site session, or terminate auth at a gateway that injects the header.

## Approvals and run inspection

When a run ends `waiting_approval`, the report lists `pending_approvals`. Answer over HTTP (the agent needs a `run_store`, because a stateless server must reload the run):

```sh
curl -s localhost:8080/v1/agents/assistant/runs/run_1a2b_3/approvals -H 'Authorization: Bearer sk-ops-456' \
  -H 'content-type: application/json' \
  -d '{"decisions":[{"call_id":"call_1","decision":"approve"}]}'
```

`decision` is `approve`, `deny` (with `reason`) or `approve_with` (with `arguments`) — the serialised form of `ruxiq_agent::Decision`. The response is the report of the resumed run. A run that is not waiting, or a `call_id` that was not asked, is **409**.

`GET …/runs/{id}` returns `{run_id, status, output, usage, timeline, pending_approvals}` for monitoring dashboards and approval UIs.

> **Run ownership.** A run belongs to the principal that started it (tenant + subject, recorded in `RunState::owner`). Reading it (`GET …/runs/{id}`), answering its approvals and cancelling it
> are allowed only to that same principal, or to an **operator** holding the `runs:manage` permission *in the same tenant* (the `*` superuser may manage any tenant's runs). For everyone else the run
> looks exactly like one that does not exist (**404**), so run ids reveal nothing. Callers whose credentials carry neither a tenant nor a subject are refused (403) unless you call `allow_anonymous(true)`; runs started that way have no owner and are open to every caller of the agent. Give operator tooling a
> principal with `runs:manage`; give approval UIs for end users the same identity that started the run.

## Graphs and threads

With the feature `graph`, `Server::graph(graph)` serves a compiled graph that has a checkpoint store (see `graph.md`). Each caller sees only their own threads.

| Method & path | Purpose |
|---|---|
| `GET /v1/graphs`, `GET /v1/graphs/{graph}` | Names; one graph's nodes and Mermaid diagram. |
| `GET /v1/graphs/{graph}/threads?after=&limit=` | The caller's thread ids, sorted, at most 100. |
| `POST /v1/graphs/{graph}/threads` | `201 {"thread_id": …}`. `{"fork": id, "checkpoint_id": …}` copies a thread. Any id of your own works without this call. |
| `DELETE …/threads/{thread}` | Remove it. |
| `POST …/threads/{thread}/runs` | Run until the graph ends or stops for an answer. |
| `POST …/threads/{thread}/stream` | The same as SSE or NDJSON; the last frame is `report` (or `error`). |
| `GET …/threads/{thread}/state?checkpoint_id=` | State, next nodes, open interrupts. |
| `GET …/threads/{thread}/history?before=&limit=` | Earlier checkpoints, newest first. |
| `POST …/threads/{thread}/state` | `{"update": …, "as_node": …, "checkpoint_id": …}`. Refused (403) unless `graph_state_edits(true)`. |
| `POST …/threads/{thread}/cancel` | Stop the run in progress in this process. |

```json,valid
{
  "input": { "messages": [ { "role": "user", "content": "hello" } ] },
  "double_text": "enqueue",
  "modes": ["updates", "messages"]
}
```

A run body has one of `input` (an update to the state), `resume` (the answer to the open interrupt) or `answers` (by interrupt id); with none of them the thread continues where it stopped. Optional: `checkpoint_id`, `double_text`
(`reject` | `enqueue` | `interrupt` | `rollback`), `modes`, `metadata`, `recursion_limit` (can only lower the graph's), `interrupt_before`, `interrupt_after`. The result is
`{"status": "completed" | "interrupted" | "cancelled", "state": …, "interrupts": [{"id", "node", "payload"}], "next": […], "steps", "thread_id", "checkpoint_id"}`.

```rust
use std::sync::Arc;
use ruxiq_graph::{InMemoryCheckpoints, NodeCtx, START, StateGraph, prebuilt::ChatState};
use ruxiq_serve::{ApiKeys, Server};
use ruxiq_tools::Principal;

let graph = StateGraph::<ChatState>::new("echo")
    .node("echo", |_: ChatState, _: NodeCtx| async { Ok(ChatState::say("hello")) })
    .edge(START, "echo")
    .client_fields(["messages"])
    .checkpoints(Arc::new(InMemoryCheckpoints::new()))
    .compile()?;
let keys = ApiKeys::new().key("k", Principal::anonymous().subject("alice").grant("graphs:echo"));
let _router = Server::new(Arc::new(keys)).graph(graph).require_graph_permission("graphs:{graph}").router();
```

## Authentication and authorization

Authentication is the `Authenticator` trait: `async fn authenticate(&self, headers: &HeaderMap) -> Result<Principal, AuthError>`. `AuthError::unauthorized(msg)` → 401, `AuthError::forbidden(msg)` → 403.

| Authenticator | Use |
|---|---|
| `ApiKeys::new().key(key, principal)` | Service-to-service and simple deployments. `Authorization: Bearer <key>` or `X-API-Key`. Comparisons are constant-time across all keys. |
| `NoAuth(principal)` | Local development and trusted networks **only**. |
| `JwtAuthenticator`, `IntrospectionAuthenticator`, `AnyOf` (from `ruxiq-auth`) | OIDC/OAuth2 tokens, opaque tokens, or several mechanisms. See `auth.md`. |
| your own | Mutual TLS identity, session cookie, gateway-injected header. |

**Authorization** is layered: `require_permission("agents:{agent}:run")` makes the server return **403** unless the principal holds that permission (checked on every agent route), and then everything inside the run is governed by the principal's permissions
against each tool's required permissions (`ToolSpec::permissions`).

## Server options

| Method | Meaning |
|---|---|
| `Server::new(auth)` | Required authenticator. |
| `.agent(name, Arc<Agent>)` | Serve an agent under `/v1/agents/{name}`. |
| `.metrics(Arc<Metrics>)` | Enable `GET /metrics`. Register the same `Metrics` as an observer on the agents. |
| `.require_permission(template)` | Per-agent permission, `{agent}` substituted. |
| `.graph(graph)`, `.require_graph_permission(template)`, `.graph_state_edits(bool)` | Serve a graph (feature `graph`). Without a graph permission the agents' template applies, with the graph's name for `{agent}`. |
| `.cancel_on_disconnect(bool)` | Default `true`. |
| `.allow_anonymous(bool)` | Default `false`: credentials that carry neither a subject nor a tenant are refused with **403**, because their runs would have no owner. Enable only for local development or equally trusted callers. |
| `.body_limit(bytes)` | Request body cap (default 1 MiB). |
| `.mount(path, Router)` | Serve another router (e.g. an A2A server) under `path`. It does its own authentication. |
| `.router()` | The `axum::Router`, to compose yourself. |
| `.serve(listener)` / `.serve_with_shutdown(listener, future)` / `Server::bind(addr)` | Run it. |

## TLS and mutual TLS

The `tls` feature (on by default) serves HTTPS directly; no proxy is needed. It offers TLS 1.2 and 1.3 only, and HTTP/2 and HTTP/1.1 through ALPN.

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_serve::{ApiKeys, Server, TlsConfig};

let tls = TlsConfig::from_pem_files("/etc/ruxiq/tls/tls.crt", "/etc/ruxiq/tls/tls.key")
    .client_ca("/etc/ruxiq/tls/clients-ca.pem")      // optional: mutual TLS, clients must present a certificate
    .reload_interval(Some(Duration::from_secs(60)))  // the default: picks up rotated files (cert-manager, Vault…)
    .handshake_timeout(Duration::from_secs(10));     // the default
tls.validate()?;                                     // fail fast at startup on a missing or mismatched file

let server = Server::new(Arc::new(ApiKeys::new()));
let listener = Server::bind("0.0.0.0:8443".parse()?).await?;
tokio::spawn(async move { server.serve_tls(listener, &tls).await });
```

- **Keys:** read from files only. Mount them from a secret store (a Kubernetes secret, Vault agent or CSI driver) readable only by the server's user; never put PEM in configuration.
- **Rotation:** files are checked every `reload_interval`. A changed set is loaded and used for new connections. A reload that fails (for example a half-written rotation) keeps serving the previous certificate and logs an error.
- **Handshakes:** these run off the accept path, bounded by `handshake_timeout` and `max_handshakes` (default 1024), so slow or idle clients cannot stall others.
- **Mutual TLS:** `client_ca(..)` requires a client certificate; `client_ca_with(.., ClientAuth::Optional)` accepts clients without one. Certificates prove possession of a key; still map callers to a `Principal` with an `Authenticator`.
- **Other listeners:** `TlsListener` implements `axum::serve::Listener`, so it serves any axum router, and `Server::serve_on(listener, shutdown)` takes any listener (a Unix socket, a different TLS stack).

## Embedding in your own axum app

```rust
use std::sync::Arc;
use axum::{Router, routing::get};
use ruxiq_serve::{NoAuth, Server};
use ruxiq_tools::Principal;

let agents = Server::new(Arc::new(NoAuth(Principal::anonymous()))).router();
let app: Router = Router::new()
    .route("/", get(|| async { "my product" }))
    .nest("/ai", agents)                       // your middleware (CORS, request ids, rate limits) can wrap it
    ;
let _ = app;
```

Because the server is just a `Router`, put your own layers around it: CORS, compression, request IDs, tracing, or wrap your whole app in a `TlsListener` (`axum::serve(TlsListener::new(tcp, &tls)?, app)`).

## Errors

| HTTP | When |
|---|---|
| 400 | Malformed JSON body. |
| 401 | Not authenticated (`AuthError::unauthorized`). |
| 403 | Authenticated but not allowed (`require_permission`, `AuthError::forbidden`), or the credentials carry no identity (no subject and no tenant). |
| 404 | Unknown agent; unknown saved run; run not in progress (cancel); metrics not enabled. |
| 409 | Approval conflicts: run not waiting, unknown `call_id`. A graph's thread is busy, or another process advanced it. |
| 413 | Body over `body_limit`. |
| 500 | Agent call invalid (`AgentError`) or store failure. |
| 501 | Run lookup on an agent with no `run_store`; a graph with no checkpoint store. |

## Production notes

- **Always encrypt in transit.** Use `serve_tls` (see [TLS](#tls-and-mutual-tls)), or terminate TLS at a load balancer or sidecar that reaches the server over a private network. Never expose `NoAuth` beyond localhost.
- **Always set `require_permission`** when more than one agent or more than one class of caller exists; authentication alone says who they are, not what they may run.
- **Give agents a `run_store`** if you use approvals, run lookup or cross-instance cancel: `FileRunStore` on one host, `PostgresStore` (`ruxiq-store-postgres`) across hosts, or your own `RunStore`. In-memory stores only work within one process. Agents built from configuration/CLI have **no** run store (see `config.md`), so approvals over HTTP and `GET …/runs/{id}` need an application that builds its agents in Rust.
- **Cancel across instances needs a shared run store.** A cancel for a run executing in the receiving process is immediate. For a run executing elsewhere the server writes a cancel request into the agent's `RunStore` (`request_cancel`), and the executing instance sees it within about half a second (response: `{"cancelled": true, "requested": true}`). The in-memory and file stores carry the flag within one machine; `PostgresStore` carries it between hosts. With a store that cannot carry it (the default for custom stores) or no store, a cancel for a run on another instance answers 404.
- **Limits and timeouts**: set `body_limit`, agent `max_steps`/`max_total_tokens`/`max_cost`, and put request timeouts and rate limits at the proxy. SSE connections are long-lived; size connection limits accordingly.
- **Graceful shutdown**: use `serve_with_shutdown` and give in-flight runs time to finish; streaming runs of departing clients are cancelled.
- **Observe**: `/metrics` for Prometheus, `traceparent` for traces, and an access log at the proxy including the `run_id` you return.
- **Browsers**: add CORS at your layer and restrict origins; do not put API keys in front-end code — use short-lived tokens (`auth.md`).
