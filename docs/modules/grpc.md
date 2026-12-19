# `ruxiq-grpc` — agents over gRPC

The same capabilities as the HTTP API (run, stream, conversation, approvals, cancel) as a typed, streaming, language-neutral gRPC service. Choose gRPC for
service-to-service traffic, polyglot clients (generate stubs from the `.proto`), and bidirectional chat; choose HTTP/SSE for browsers and curl.

- Crate: `ruxiq-grpc` · umbrella feature: `grpc` (implies `serve`)
- Built on `tonic` 0.14 / `prost`; authentication reuses `ruxiq_serve::Authenticator` (API keys, JWT/OIDC from `ruxiq-auth`)
- Protocol definition: `crates/ruxiq-grpc/proto/ruxiq.proto` (package `ruxiq.v1`, services `AgentService` and, with the Cargo feature `graph`, `GraphService`)

## Contents

1. [Service definition](#service-definition)
2. [Serving](#serving)
3. [Calling from Rust](#calling-from-rust)
4. [Calling from other languages](#calling-from-other-languages)
5. [Chat: bidirectional conversations](#chat-bidirectional-conversations)
6. [Approvals and cancel](#approvals-and-cancel)
7. [Status codes](#status-codes)
8. [Production notes](#production-notes)

## Service definition

| RPC | Shape | Purpose |
|---|---|---|
| `ListAgents(ListAgentsRequest) → ListAgentsResponse` | unary | Names of the agents on this server. |
| `Run(RunRequest) → RunResponse` | unary | Run to completion. |
| `Stream(RunRequest) → stream Event` | server-streaming | Events as they happen; the last has `kind = "report"`. |
| `Chat(stream ChatMessage) → stream Event` | bidirectional | A conversation: `input` continues it, `decisions` answer approvals, `cancel` stops the run. Closing the stream ends it. |
| `Approve(ApproveRequest) → RunResponse` | unary | Answer approvals of a stopped run (the agent needs a `run_store`). |
| `Cancel(CancelRequest) → CancelResponse` | unary | Stop a streaming run in progress on this server. |

Key messages: `RunRequest{agent, input, metadata: map<string,string>}`; `RunResponse{run_id, status, detail, output?, pending_approvals[], total_tokens, steps}` with `status` in
`completed|failed|waiting_approval|cancelled|limit_reached|paused`; `ApprovalRequest{call_id, tool, arguments_json, reason, risk}`; `Event{kind, run_id, text, json, report?}` where `kind` is one of
`run_started, step_started, text_delta, model_replied, tool_call_started, tool_call_finished, approval_required, approval_decided, recovery, run_finished, report, error` and `json` carries the same event JSON as the HTTP API;
`Decision{call_id, decision: "approve"|"deny", reason}`.

Credentials: `authorization: Bearer <token>` metadata on every call; optional `traceparent` metadata continues a distributed trace.

### Graphs

With the feature `graph`, `GrpcServer::graph(graph)` adds `GraphService`: the threads API of `serve.md` with `ListGraphs`, `ListThreads`, `CreateThread`, `RunThread`, `StreamThread`, `GetState`, `GetHistory`, `UpdateState`, `CancelThread` and `DeleteThread`.
States, inputs and answers travel as JSON text in string fields. `require_graph_permission` and `graph_state_edits` work as on the HTTP server.

## Serving

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_grpc::GrpcServer;
use ruxiq_serve::ApiKeys;
use ruxiq_tools::Principal;

let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("hi")]))).build()?);
let auth = Arc::new(ApiKeys::new().key("k-alice", Principal::anonymous().subject("alice").tenant("acme").grant("agents:bot:run")));

let server = GrpcServer::new(auth)
    .agent("bot", agent)
    .require_permission("agents:{agent}:run");          // PERMISSION_DENIED without it

let listener = tokio::net::TcpListener::bind("127.0.0.1:50051").await?;
tokio::spawn(server.serve_with_shutdown(listener, async { let _ = tokio::signal::ctrl_c().await; }));
```

Over TLS, using the same `TlsConfig` as the HTTP server (certificate reloading, optional mutual TLS, HTTP/2 through ALPN):

```rust,ignore
let tls = ruxiq_serve::TlsConfig::from_pem_files("tls.crt", "tls.key").client_ca("clients-ca.pem");
server.serve_tls_with_shutdown(listener, &tls, shutdown).await?;
// in a handler or interceptor: request.extensions().get::<ruxiq_grpc::TlsConnectInfo>() has the client's certificates
```

To combine with other tonic services or interceptors, take the service: `server.into_service()` returns the `AgentServiceServer` to add to your own `tonic::transport::Server`.
The CLI serves gRPC next to HTTP with `ruxiq serve --grpc-addr 0.0.0.0:50051`, using the same authenticator and permission template.

## Calling from Rust

The generated client lives in `ruxiq_grpc::pb`.

```rust
use ruxiq_grpc::pb::agent_service_client::AgentServiceClient;
use ruxiq_grpc::pb::{ListAgentsRequest, RunRequest};
use tonic::Request;

let mut client = AgentServiceClient::connect("http://127.0.0.1:50051").await?;

let mut req = Request::new(RunRequest { agent: "bot".into(), input: "hello".into(), metadata: Default::default() });
req.metadata_mut().insert("authorization", "Bearer k-alice".parse()?);
let reply = client.run(req).await?.into_inner();
println!("{} → {:?}", reply.status, reply.output);

let mut list = Request::new(ListAgentsRequest {});
list.metadata_mut().insert("authorization", "Bearer k-alice".parse()?);
println!("{:?}", client.list_agents(list).await?.into_inner().agents);
```

Streaming:

```rust
use ruxiq_grpc::pb::agent_service_client::AgentServiceClient;
use ruxiq_grpc::pb::RunRequest;
use tonic::Request;

let mut client = AgentServiceClient::connect("http://127.0.0.1:50051").await?;
let mut req = Request::new(RunRequest { agent: "bot".into(), input: "tell me a story".into(), metadata: Default::default() });
req.metadata_mut().insert("authorization", "Bearer k-alice".parse()?);

let mut events = client.stream(req).await?.into_inner();
while let Some(event) = events.message().await? {
    match event.kind.as_str() {
        "text_delta" => print!("{}", event.text),
        "report" => { let r = event.report.expect("report frames carry the outcome"); println!("\n[{} in {} steps]", r.status, r.steps); }
        "error" => eprintln!("error: {}", event.report.map(|r| r.detail).unwrap_or_default()),
        _ => {}
    }
}
```

Dropping the response stream cancels the run (the client is gone).

## Calling from other languages

Generate stubs from `ruxiq.proto` with your language's protoc plugin, e.g. Python:

```sh
python -m grpc_tools.protoc -I proto --python_out=. --grpc_python_out=. proto/ruxiq.proto
```

```python
import grpc, ruxiq_pb2, ruxiq_pb2_grpc

channel = grpc.secure_channel("agents.example.com:443", grpc.ssl_channel_credentials())
stub = ruxiq_pb2_grpc.AgentServiceStub(channel)
meta = (("authorization", "Bearer " + token),)
for ev in stub.Stream(ruxiq_pb2.RunRequest(agent="bot", input="hello"), metadata=meta):
    if ev.kind == "text_delta":
        print(ev.text, end="")
```

Keep the `.proto` in your repo (or a shared schema repository) and treat it like any API contract: additive changes only.

## Chat: bidirectional conversations

`Chat` keeps a conversation on one stream. The first `ChatMessage` names the agent; each later `input` continues the same conversation; `decisions` answer a run that stopped for approval; `cancel = true` stops the run in progress.

```rust
use ruxiq_grpc::pb::agent_service_client::AgentServiceClient;
use ruxiq_grpc::pb::{ChatMessage, Decision};
use tonic::Request;

let mut client = AgentServiceClient::connect("http://127.0.0.1:50051").await?;
let (tx, rx) = tokio::sync::mpsc::channel(8);
let mut req = Request::new(tokio_stream::wrappers::ReceiverStream::new(rx));
req.metadata_mut().insert("authorization", "Bearer k-alice".parse()?);
let mut events = client.chat(req).await?.into_inner();

tx.send(ChatMessage { agent: "bot".into(), input: "Delete the cache".into(), decisions: vec![], cancel: false }).await?;
while let Some(ev) = events.message().await? {
    if ev.kind == "approval_required" {
        // show ev.json to a person, then:
        let call_id = "call_1".to_string();          // taken from the approval request in ev.json
        tx.send(ChatMessage { decisions: vec![Decision { call_id, decision: "approve".into(), reason: String::new() }], ..Default::default() }).await?;
    }
    if ev.kind == "report" { break; }
}
```

## Approvals and cancel

`Approve{agent, run_id, decisions[]}` is the stateless route (like HTTP `…/approvals`): the server loads the saved run (so the agent needs a `run_store`), applies the decisions with the caller's principal, and returns the resumed run's `RunResponse`.
`Cancel{agent, run_id}` stops a run in progress: immediately when it runs in this process, otherwise by asking through the agent's shared `RunStore` (the instance executing it stops within ~0.5 s); `CancelResponse.cancelled` says whether the run was found.

> As with the HTTP API, a run belongs to the principal that started it: `Approve` and `Cancel` from anyone else (other than a same-tenant operator holding `runs:manage`) answer `NOT_FOUND`; see `serve.md` → *Run ownership*.

## Status codes

| gRPC code | Meaning |
|---|---|
| `UNAUTHENTICATED` | Missing, invalid or expired credentials. |
| `PERMISSION_DENIED` | Authenticated but lacks the `require_permission` permission, or the credentials carry no identity (no subject and no tenant; allow with `GrpcServer::allow_anonymous(true)`). |
| `NOT_FOUND` | Unknown agent, or run not found. |
| `FAILED_PRECONDITION` | Approval conflicts (run not waiting, unknown `call_id`), or no run store. |
| `INVALID_ARGUMENT` | Bad request (empty agent, unknown decision string). |
| `INTERNAL` | Agent call failed (`AgentError`). |

A run that ends `failed` or `limit_reached` is an **OK** response with that `status` and a `detail`; gRPC errors are for the call itself.

## Production notes

- **TLS**: use `serve_tls_with_shutdown`, or terminate at a proxy that supports HTTP/2 (Envoy, nginx with `grpc_pass`, cloud load balancers) over a private network. Plain `http://` is for local development.
- **Deadlines**: set client deadlines; streaming runs are bounded by the agent's limits, not by the transport.
- **Load balancing**: gRPC multiplexes calls over long-lived HTTP/2 connections — use a balancer that balances per call (or client-side balancing), not per connection, or one instance gets everything. `Cancel` must reach the instance running the run.
- **Message size**: tool outputs are in events as JSON; large payloads may need `max_decoding_message_size` on the client.
- **Auth**: reuse `ruxiq-auth` for OIDC; send tokens in `authorization` metadata, never in the `metadata` field of `RunRequest` (that goes to tools).
