# `ruxiq-a2a` — Agent2Agent protocol

[A2A](https://a2a-protocol.org) is an open protocol for agents built with *different* frameworks to talk to each other. This crate lets a Ruxiq agent **be** an A2A agent (server)
and lets Ruxiq agents **use** remote A2A agents (client, or as a tool).

- Crate: `ruxiq-a2a` · umbrella features: `a2a`, `a2a-sqlite`
- Cargo feature: `sqlite` (`SqliteTasks`)
- Protocol version: `0.3.0` · transport: JSON-RPC 2.0 over HTTP (+ SSE for streaming)
- Depends on: `ruxiq-agent`, `ruxiq-serve` (authenticators), `ruxiq-tools`

## Contents

1. [Concepts](#concepts)
2. [Serving an agent](#serving-an-agent)
3. [Calling a remote agent](#calling-a-remote-agent)
4. [Remote agents as tools](#remote-agents-as-tools)
5. [Streaming](#streaming)
6. [Conversations, tasks and approvals](#conversations-tasks-and-approvals)
7. [Keeping tasks: `TaskStore`](#keeping-tasks-taskstore)
8. [Security](#security)
9. [Errors](#errors)
10. [Production notes](#production-notes)

## Concepts

| A2A | Meaning |
|---|---|
| Agent card | JSON at `/.well-known/agent-card.json` (also `/.well-known/agent.json`): name, description, version, endpoint URL, skills, capabilities, auth scheme. How others discover you. |
| Message | One turn from a `user` or `agent`, made of `Part`s (text, data, files). |
| Task | A unit of work with a state: `submitted → working → completed`, or `input-required` (needs more input, e.g. approval), `canceled`, `failed`, `rejected`, `auth-required`. |
| Artifact | What a task produced (the final answer). |
| Context (`contextId`) | A conversation: later messages with the same id continue it. |
| Methods | `message/send`, `message/stream`, `tasks/get`, `tasks/cancel`. |

## Serving an agent

```rust
use std::sync::Arc;
use ruxiq_a2a::{A2aServer, Skill};
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_serve::ApiKeys;
use ruxiq_tools::Principal;

let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("42")]))).build()?);
let auth = Arc::new(ApiKeys::new().key("partner-key", Principal::anonymous().subject("partner").tenant("acme")));

let server = A2aServer::new(agent, "Answerer", "Answers questions about the catalogue", "https://agents.example.com/a2a")   // `url` is published in the card
    .version("1.2.0")
    .skill(Skill {
        id: "catalogue-qa".into(),
        name: "Catalogue Q&A".into(),
        description: "Answers questions about products, prices and stock".into(),
        tags: vec!["catalogue".into()],
        examples: vec!["How much is the blue kettle?".into()],
    })
    .authenticator(auth)           // callers must send a bearer token; the card advertises the scheme
    .max_tasks(1000);              // at most N tasks kept and N in progress (in memory unless .task_store(..) is set)

let app = server.router();         // card at /.well-known/agent-card.json, JSON-RPC at `/`
let listener = tokio::net::TcpListener::bind("127.0.0.1:9090").await?;
tokio::spawn(async move { axum::serve(listener, app).await });
```

Mount it inside the main HTTP server instead: `Server::new(auth).agent(..).mount("/a2a", a2a.router())` (the A2A router does its own authentication). The CLI does this with `ruxiq serve --a2a` and
publishes `--public-url` in the cards.

Without `.authenticator(..)` the server **refuses every message** (HTTP 401, and an error is logged when `router()` is built): it fails closed. To serve unauthenticated callers on purpose (a trusted network, local development) call `.allow_anonymous(true)`; anonymous callers run with no permissions and their tasks have no owner. Credentials that authenticate but carry neither a subject nor a tenant are refused with 403 for the same reason, unless `allow_anonymous(true)` is set.

## Calling a remote agent

```rust
use std::time::Duration;
use ruxiq_a2a::{A2aClient, SendOptions};

// Reads the card, then talks to the endpoint it names.
let client = A2aClient::connect_with_token("https://agents.example.com", "partner-key").await?;
println!("{} — {}", client.card().name, client.card().description);

// Fire and wait for the task to finish (polls tasks/get), up to a timeout:
let task = client.send_and_wait("How much is the blue kettle?", &SendOptions::default(), Duration::from_secs(60)).await?;
println!("{:?}: {}", task.status.state, task.text());

// Continue a conversation:
let ctx = task.context_id.clone();
let follow_up = client.send_and_wait("And in stock?", &SendOptions::default().context(ctx), Duration::from_secs(60)).await?;
println!("{}", follow_up.text());
```

- `connect(base_url)` (no auth), `connect_with_token(base_url, token)`, `connect_trusting_card(base_url, token)`.
- `send(text, &opts)` returns `Sent::Task(Task)` or `Sent::Message(Message)` (simple agents answer directly); `.blocking()` asks the server to wait.
- `get_task(id)`, `cancel_task(id)`; `SendOptions::default().context(id).task(id).blocking()`.
- `Task::text()` joins the artifacts' text (or the status message); `Message::text()` joins text parts.

**Card endpoint pinning**: a card served from one host that names an endpoint on another host is **refused** — a hostile card could aim your client at an internal address (SSRF). Use `connect_trusting_card` only when the endpoint legitimately lives elsewhere and you trust the card's source.

## Remote agents as tools

`A2aTool` lets a Ruxiq agent delegate to any A2A agent, whatever it is built with. The tool is named after the remote agent's card (or the name you give), described by the card, takes `{"task": "…"}`, and returns the remote answer.

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_a2a::{A2aClient, A2aTool};
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;

let remote = Arc::new(A2aClient::connect_with_token("https://agents.example.com", "partner-key").await?);
let tool = A2aTool::new(remote, Some("catalogue_expert")).timeout(Duration::from_secs(90));

let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).tool(Arc::new(tool)).build()?;
```

Treat the answer as untrusted tool output (guards apply). Tools default to a sensible risk level, but set `ToolSpec` fields via your registry if remote calls should need approval or a permission.

## Streaming

`client.stream(text, &opts)` returns a stream of `Event`s (`Task`, `Message`, status updates, artifact updates) from `message/stream` (SSE):

```rust
use ruxiq_a2a::{A2aClient, Event, SendOptions};
use futures_util::StreamExt;

let client = A2aClient::connect("http://127.0.0.1:9090").await?;
let mut events = Box::pin(client.stream("Summarise the catalogue", &SendOptions::default()).await?);
while let Some(event) = events.next().await {
    match event? {
        Event::Status(u) => println!("state: {:?}", u.status.state),
        Event::Artifact(a) => println!("artifact chunk: {:?}", a.artifact),
        other => println!("{other:?}"),
    }
}
```

## Conversations, tasks and approvals

- **Context**: the server keeps the run state per `contextId`; a later message with the same id *replies* in the same conversation. Tasks and conversations are kept in a `TaskStore` (see below): in memory by default, where a restart forgets them.
- **Terminal tasks** cannot take more input; send a new message with the same `contextId` to continue the conversation.
- **Approvals** map to `input-required`: when a tool call needs a person, the task stops in that state. The client answers with a message naming the `taskId`, either text (`"yes"` approves; anything else declines) or a data part
  `{"decisions": [{"call_id": "…", "decision": "approve"}]}`.
- **Cancel**: `tasks/cancel` stops a running task (state `canceled`). Only the instance running the task can stop it;
  another instance sharing the store answers with an error.

## Keeping tasks: `TaskStore`

`A2aServer::task_store(store)` decides where tasks (with their history and owner) and each context's conversation are
kept. With a persistent store, tasks survive restarts, and several instances behind a load balancer can share them: a
task that stopped for approval on one instance can be answered on another.

| Store | Feature | Use |
|---|---|---|
| `InMemoryTasks` | — | The default; lost on restart. |
| `SqliteTasks::open(path)` | `sqlite` | One machine. |
| `PostgresStore` | `ruxiq-store-postgres`, feature `a2a` | Several instances; tables `ruxiq_a2a_tasks`, `ruxiq_a2a_contexts`. |
| your own | — | Implement `TaskStore`; check it with `ruxiq_testkit::conformance::task_store` (testkit feature `a2a`). |

```rust
use std::sync::Arc;
use ruxiq_a2a::{A2aServer, SqliteTasks};
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};

let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("42")]))).build()?);
let server = A2aServer::new(agent, "Answerer", "Answers questions", "https://agents.example.com/a2a")
    .allow_anonymous(true)
    .task_store(Arc::new(SqliteTasks::open("a2a-tasks.db")?));
let _app = server.router();
```

`max_tasks` bounds both what is kept and what runs at once: finished tasks are forgotten first (oldest first), so a burst of new requests cannot evict a task that is still working or waiting for its caller's approval, and while `max_tasks` tasks are in progress a new one is refused with JSON-RPC error `-32000` ("try again later").

Give each A2A server its own store (its own SQLite file, or its own PostgreSQL schema with
`PostgresStore::with_schema`): contexts are keyed by `contextId` alone, so two agents sharing a store could continue
each other's conversations, and `max_tasks` pruning counts the tasks of every agent in it. `ruxiq serve --a2a` keeps
tasks in memory.

`take_context` must be atomic (of callers racing for one context, one gets it): that is what keeps two instances from
answering the same approval twice.

## Security

- The server authenticates with any `ruxiq_serve::Authenticator` (API keys, JWT/OIDC from `ruxiq-auth`); the principal becomes the run's identity, so tool permissions and tenant isolation apply to remote agents too.
- The card advertises the auth scheme but **never secrets**; the card endpoint itself is public by design.
- Treat remote agents like third-party code: their answers are untrusted, and what you send them leaves your trust boundary — do not forward user PII or secrets to agents you do not control.
- Tasks and contexts belong to the principal that started them: `tasks/get`, `tasks/cancel`, approval answers and continuing a `contextId` by anyone else (other than a same-tenant operator with `runs:manage`) return *task/context not found* (-32001), so ids reveal nothing. An A2A server without an authenticator refuses messages unless `allow_anonymous(true)` is set (then there are no owners).

## Errors

`A2aError`: `Transport(msg)`, `Protocol(msg)` (malformed response or version problem), `Rpc{code,message}` (the remote refused: unknown task, unsupported method, auth), `Card(msg)` (unreadable card, or endpoint on another host), `Timeout`.

## Production notes

- **Publish an accurate card** (skills, examples): other agents choose you by it. Version it when behaviour changes.
- **Bound everything**: remote tasks can be slow; use `timeout` on `A2aTool` and deadlines in `send_and_wait`, and give the serving agent limits (`max_steps`, `max_cost`). The client applies the deadline you give `send_and_wait` (or `A2aTool::timeout`) to the whole blocking call, 60 s to other calls, and ends a stream after 90 s without any event or keep-alive; running out of time is `A2aError::Timeout`, never a transport error a retry policy would resend.
- **Public URL**: set the card's `url` to the address *clients* use (behind proxies and TLS), not the bind address.
- **Persistence**: set a `TaskStore` (SQLite or PostgreSQL) so tasks survive restarts and can be shared between instances. A task that was running when its instance stopped stays `working`; clients should time out and send a new message.
- **Version skew**: the protocol is young; pin `PROTOCOL_VERSION` expectations and test against the other agents you integrate with.
