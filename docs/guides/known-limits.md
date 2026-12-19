# Known limits and how to design around them

What was once a limitation and is now fixed (with how the fix behaves), followed by the limits that remain. These are deliberate, current behaviours — not bugs — that matter when you put Ruxiq into production.

## Fixed: runs without an identity, and open A2A servers

Both used to be limits and now fail closed:

- **Identity.** Every run records its owner (tenant + subject). The HTTP, gRPC and A2A servers now **refuse callers whose credentials carry neither a subject nor a tenant** (403 / `PERMISSION_DENIED`), because such a run would have no owner and anyone
  could read, approve or cancel it. A key registered as `Principal::anonymous()` is refused; `Principal::anonymous().subject("billing")` works. For local development or equally trusted callers opt in with `Server::allow_anonymous(true)`,
  `GrpcServer::allow_anonymous(true)` or `A2aServer::allow_anonymous(true)`; runs started that way have no owner. (The CLI's `--no-auth` gives callers the subject `anonymous`, so they share one identity — laptops only.)
- **A2A without an authenticator.** `A2aServer` with no `.authenticator(..)` now refuses every message (401) and logs an error when `router()` is built, instead of serving anyone. Serving unauthenticated callers is an explicit `allow_anonymous(true)`.
  The agent card is public either way.

## Fixed: cancel across instances, and multi-node state

- **Cancel across instances.** A cancel for a run executing in the receiving process is immediate. Otherwise the server writes a cancel request into the agent's shared `RunStore` and the instance executing the run stops it within about half a second (`RunStore::request_cancel` / `take_cancel_request`, polled by the running agent).
  This works between processes that share a run store — the file store on one host, `PostgresStore` across hosts. A custom `RunStore` that does not implement the two methods cannot carry the request: a cancel that lands on another instance still answers *not found*, so implement them (see `agent.md`).
- **Multi-node stores.** `ruxiq-store-postgres` implements `RunStore`, `MemoryStore`, `JobStore`, `StateStore`, `CheckpointStore`, `Cache`, the session stores, `RateLimitBackend` and (feature `rag`) pgvector, full-text and entity-graph stores over PostgreSQL and passes the same behaviour suites as the in-memory/SQLite/file stores (`ruxiq_testkit::conformance`). See `modules/store-postgres.md`.

## Fixed: TLS on the listeners

The HTTP (including SSE, WebSocket and A2A) and gRPC servers serve TLS 1.2/1.3 themselves, with optional mutual TLS and certificate reloading (`TlsConfig`, `--tls-cert`). `ruxiq serve` refuses plaintext on non-loopback addresses unless told TLS is terminated in front (`--insecure-plaintext`).

## What still needs a single process or your own backend

- The SQLite/file stores remain single-host by design; use them for development and single-node deployments.
- **Vectors**: `SqliteVectorStore` is brute force (~100k chunks); use `PgVectorStore`, `QdrantVectorStore` or your own `VectorStore` at scale.
- **Worker pool limits** (`rate_limit`, per-tenant concurrency) are per pool process. Tool limits and breakers, `RequestLimiter` and model-call limits can be shared through a `RateLimitBackend` (`PostgresStore`); without one they are per process.
- **A2A tasks** survive restarts and are shared between instances with a `TaskStore` (SQLite or PostgreSQL), but a running task can be cancelled only by the instance running it, and a task whose instance stopped mid-run stays `working`. Give each A2A server its own store; `ruxiq serve --a2a` keeps tasks in memory.
- **Graphs**: cancelling a run, the double-text policy and queued messages are per process (queued messages are lost when it stops). Two processes cannot both advance a thread: the second run fails with a conflict. Send a thread's requests to one instance if clients write quickly.
- **Configuration and pgvector**: knowledge bases in configuration use one collection per name with no tenant, and the `simple` text-search language; for per-tenant collections or stemming, build the stores in code and pass them to the `Catalog`.
- **Releases**: APIs are at 0.1. Until 1.0 a minor release (`0.2.0`) may break them and a patch release will not; `CHANGELOG.md` records every change.

## Others worth knowing

- `Bm25Index` and `InMemoryGraph` are in memory; for persistence use `SqliteKeywordIndex` / `PgKeywordIndex` and `PersistentGraph` over a `GraphStore`.
- **pgvector**: filtered searches return the full `top_k` only with pgvector 0.8 or newer (iterative index scans); embeddings over 4,000 dimensions are searched without an index. Creating the `vector` extension needs the right to, on first use.
- **Limits fail open**: when a shared `RateLimitBackend` cannot be reached, calls proceed (with a warning) instead of failing.
- Heuristic guards (injection, PII) reduce risk; they are not a sandbox (see `modules/sec.md`).
- Delivery is at-least-once everywhere state is durable: tools must tolerate being called twice.

## Graphs

- **Callers of a served graph see its whole state.** There is no per-field hiding: keep secrets out of the state. What they may *set* is limited with `client_fields`.
- A node that stopped for an answer starts again from the top when it arrives; `NodeCtx::once` protects work that must not be repeated.
- Checkpoints store the whole state at every step and are kept until the thread is deleted; there is no automatic expiry.
- Function nodes get a copy of the state, not a reference (implement `Node` to get an `Arc` without copying).

## Sessions and artifacts

- **Concurrent turns in one session from two processes**: the second commit is retried on top of the first, so events and state changes of both are kept, but the stored conversation is the last writer's. Within a process turns of one session run one at a time. Send one session's requests to one instance if users can send messages quickly.
- **Session state is not secret**: it is put into instructions and event logs. Keep credentials in a `CredentialProvider`.
- **Object-store artifacts** need conditional puts (S3, GCS, Azure and local disk have them; some S3-compatible servers do not). With `S3Artifacts`, credentials come from the environment, web identity, ECS task roles or instance metadata; `~/.aws` profiles are not read.
- **Artifacts in PostgreSQL** are stored as rows: fine for documents, not for large media (use object storage).
- Sessions and their events are kept until deleted; there is no automatic expiry.

## Tools

- **Egress-guarded HTTP clients ignore proxy settings** (`HttpGetTool`, OpenAPI tools, `from_url`): the address check happens when connecting, which a proxy would bypass. `allow_private_addresses()` turns the check off, and with it proxies work again.
- **OpenAPI**: only local `$ref`s are followed; request bodies are JSON only (no form or multipart uploads); OAuth2 flows are not run, so the `CredentialProvider` must hand over a valid access token.

## Models

- **OpenAI** is reached through Chat Completions; the Responses API is not used, so OpenAI's own reasoning summaries and encrypted reasoning are not returned (reasoning effort and reasoning-token counts work). OpenAI-compatible servers that return `reasoning_content` do get their reasoning surfaced.
- **Anthropic**: current models reject `Thinking::Off` and fixed budgets: leave thinking unset or use `Low`. Earlier thinking is accepted only while the conversation before it is unchanged; agents keep it unchanged, but if your code trims or rewrites history, set `AnthropicConfig::drop_stale_thinking(true)`. Structured output drops numeric and length constraints the API does not accept: validate them yourself.
- **Gemini on Vertex AI** authenticates with gcloud user credentials, the metadata server, or your own `gcp::TokenProvider`; service-account key files and external-account (federation) files are not read.
- **Gemini** `Thinking::Off` maps to `thinkingLevel: minimal`, which not every Gemini 3 model accepts; Gemini 2.5 needs `GeminiThinking::Budget`.
- **Ollama** takes images only (no documents or audio) and cannot fetch URLs.
- **Usage** is what the provider reports; costs are not computed by the model layer.
