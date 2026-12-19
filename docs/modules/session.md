# `ruxiq-session` — sessions, scoped state and artifacts

A session is one conversation between a user and an agent that continues across turns. It holds the
conversation, an event log, and state in four scopes; artifacts are versioned files that belong to the session
or to the user; a `Runner` ties all of it to an agent so each turn picks up where the last one stopped.

- Crate: `ruxiq-session` · umbrella features: `session`, `session-sqlite`, `session-object-store`, `session-s3`,
  `session-memory`
- Cargo features: `sqlite` (`SqliteSessions`), `object-store` (`ObjectStoreArtifacts` for S3, GCS, Azure, local
  disk), `s3` (`S3Artifacts`), `memory` (`ingest_session`)
- Depends on: `ruxiq-agent`, `ruxiq-tools`

## Contents

1. [The runner](#the-runner)
2. [State scopes](#state-scopes)
3. [State in instructions](#state-in-instructions)
4. [Tools and hooks reach the session](#tools-and-hooks-reach-the-session)
5. [Artifacts](#artifacts)
6. [Long-running tools and approvals](#long-running-tools-and-approvals)
7. [Stores](#stores)
8. [Writing your own store](#writing-your-own-store)
9. [Sessions into long-term memory](#sessions-into-long-term-memory)
10. [Security and limits](#security-and-limits)

## The runner

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, RunOptions};
use ruxiq_session::{InMemorySessions, Runner};
use ruxiq_testkit::{Reply, ScriptedLlm};

let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("Hi!"), Reply::text("We talked about refunds.")]));
let agent = Arc::new(
    Agent::builder(llm)
        .name("support")
        .system_prompt("You help {user:name?}.")
        .output_key("last_answer")       // the answer is also saved in session state under this key
        .build()?,
);
let runner = Runner::new("support-app", agent, Arc::new(InMemorySessions::new()));

let t1 = runner.run("ada", "chat-1", "Hello", RunOptions::new()).await?;
let t2 = runner.run("ada", "chat-1", "What did we talk about?", RunOptions::new()).await?;
assert_eq!(t2.text(), Some("We talked about refunds."));
assert_eq!(t2.session.state["last_answer"], "We talked about refunds.");
assert!(t2.session.version > t1.session.version);
```

For every turn the runner:

1. loads the session, creating it unless `auto_create(false)` is set;
2. fills the instruction placeholders from the session's state and artifacts;
3. hands tools and hooks a `SessionHandle` through the run's extensions;
4. continues the stored conversation with the new input;
5. writes the answer to the agent's `output_key`, if it has one;
6. commits the events, the state changes and the new conversation in one atomic step.

`Turn` holds the agent's `RunReport` (`turn.report`) and the session as saved afterwards (`turn.session`, without its
events; read them with `runner.sessions().get(&key, None)`).

| Method | Use |
|---|---|
| `run(user, session_id, input, opts)` | One turn. |
| `resume(user, session_id, decisions, opts)` | Answer the approval requests the last turn stopped on. |
| `complete_tool(user, session_id, call_id, result, opts)` | Deliver the result of a long-running tool call. |
| `key(user, session_id, &opts)` | The `SessionKey` a turn with `opts` uses (the tenant is the principal's). |
| `artifacts(store)`, `auto_create(bool)` | Configure the runner. |

Turns of one session run one at a time within a process. If another process commits to the same session during a
turn, the store refuses the commit with `SessionError::Conflict`; the runner reloads, applies the turn's events and
state changes on top, and retries (up to four times). The conversation itself is replaced, so the last writer's
conversation wins (see [known limits](../guides/known-limits.md)).

## State scopes

State is a JSON map. The key's prefix decides who shares it and whether it is saved:

| Prefix | Shared by | Saved |
|---|---|---|
| none | this session | yes |
| `user:` | every session of the user in the app | yes |
| `app:` | every session of every user in the app | yes |
| `temp:` | this turn | no |

Writing `null` removes a key. Shared keys are merged key by key, so two sessions writing different `user:` keys never
overwrite each other. `temp:` keys are visible to the tools and hooks of the turn that set them and are removed from
both the saved state and the event log.

Sessions can be driven without a runner, for example from an admin tool:

```rust
use ruxiq_session::{Commit, InMemorySessions, SessionEvent, SessionKey, SessionStore};
use serde_json::Map;

let store = InMemorySessions::new();
let key = SessionKey::new("support-app", "ada", "chat-1").tenant("acme");
let session = store.create(&key, Map::new()).await?;
let version = store
    .commit(&key, Commit::new(session.version).event(SessionEvent::message("user", "hi")).set("user:plan", "pro"))
    .await?;
assert_eq!(version, 2);
let s = store.get(&key, Some(10)).await?.expect("exists");    // the 10 most recent events
assert_eq!(s.state["user:plan"], "pro");
```

## State in instructions

Placeholders in the agent's system prompt are filled in for every turn:

| Placeholder | Becomes |
|---|---|
| `{key}` or `{state.key}` | the state value (`{user:name}`, `{app:policy}` …) |
| `{artifact.name}` | the text of an artifact (`{artifact.user:profile.md}`) |
| `{key?}`, `{artifact.name?}` | the same, or nothing when it is missing |
| `{{` … `}}`, braces around anything else | left as written, so JSON and code in prompts are safe |

A placeholder without `?` whose value is missing stops the turn before the model is called. Values are inserted once
and never read again, so text that users wrote into state cannot add placeholders. Only artifacts the prompt actually
names are loaded, and only textual ones (`text/*`, JSON, XML, YAML).

The same placeholders work without sessions: pass `RunOptions::vars(InstructionVars)` to any agent run (see
[agent](agent.md#hooks)).

## Tools and hooks reach the session

```rust
use ruxiq_session::SessionHandle;
use ruxiq_tools::{FnTool, NoArgs, ToolContext, ToolError};

let remember = FnTool::with_context("remember_plan", "Remembers the user's plan", |ctx: ToolContext, _: NoArgs| async move {
    let session = ctx.extension::<SessionHandle>().ok_or_else(|| ToolError::failed("no session"))?;
    session.set("user:plan", "pro");                 // saved with the turn, shared by the user's sessions
    session.set("temp:checked", true);               // this turn only
    let visits = session.get("visits").and_then(|v| v.as_u64()).unwrap_or(0);
    session.set("visits", visits + 1);
    Ok::<_, ToolError>(format!("noted in session {}", session.key().id))
});
```

Hooks get the same handle from `ctx.extensions.get::<SessionHandle>()`. Changes are applied to the handle at once, so
later tools of the same turn see them, and saved when the turn commits. A turn that fails still saves its events and
state changes.

## Artifacts

An artifact is a named, versioned blob with a MIME type: an uploaded file, a generated report, an image. Every save
creates a new version; old versions stay until the name is deleted. Names starting with `user:` belong to the user
(every session of the user sees them); other names belong to the session.

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, RunOptions};
use ruxiq_session::{artifact_tools, Artifact, ArtifactStore, FsArtifacts, InMemorySessions, LimitedArtifacts, Runner, SessionKey};
use ruxiq_testkit::{Reply, ScriptedLlm};

let dir = std::env::temp_dir().join("ruxiq-artifacts");
let artifacts: Arc<dyn ArtifactStore> = Arc::new(
    LimitedArtifacts::new(Arc::new(FsArtifacts::new(&dir)))
        .max_bytes(2 << 20)                                   // 2 MiB per version (default 8 MiB)
        .allow(["text/*", "application/json", "image/png"]),  // anything else is refused
);

let mut builder = Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("ok")])))
    .system_prompt("The user's notes: {artifact.user:notes.md?}");
for tool in artifact_tools() {                                // save_artifact, load_artifact, list_artifacts
    builder = builder.tool(tool);
}
let runner = Runner::new("app", Arc::new(builder.build()?), Arc::new(InMemorySessions::new()))
    .artifacts(artifacts.clone());

// your own code can save artifacts too, for example a file the user uploaded
let scope = SessionKey::new("app", "ada", "chat-1");
artifacts.save(&scope, "user:notes.md", &Artifact::text("Prefers email.")).await?;
runner.run("ada", "chat-1", "hello", RunOptions::new()).await?;
```

| Tool | Risk | Does |
|---|---|---|
| `save_artifact` | sensitive | Saves text, or base64 data with `"encoding": "base64"`. |
| `load_artifact` | read-only | Returns a version's text (binary artifacts are described, not returned). |
| `list_artifacts` | read-only | Names the session can see. |

Saves are recorded as `Artifact` events in the session with their version. From your own tools use
`SessionHandle::save_artifact` / `load_artifact` / `list_artifacts`.

| Store | Feature | Notes |
|---|---|---|
| `InMemoryArtifacts` | — | Tests and single-process tools. |
| `FsArtifacts::new(dir)` | — | One file per version; names and ids are escaped, so they cannot leave the directory. |
| `ObjectStoreArtifacts::new(store, prefix)` | `object-store` | Any `object_store` backend that supports conditional puts (S3, GCS, Azure, local). |
| `ObjectStoreArtifacts::s3(bucket)…build()` | `s3` | S3 with region, endpoint, prefix and optional SSE-KMS key; SSE-S3 otherwise. |
| `PostgresStore` | `ruxiq-store-postgres` | Artifacts in the `ruxiq_artifacts` table. |

```rust,ignore
let artifacts = ObjectStoreArtifacts::s3("my-bucket")
    .region("eu-west-1")
    .prefix("artifacts")
    .kms_key("alias/ruxiq")          // optional; SSE-S3 is used otherwise
    .build()?;
```

S3 credentials come from the environment, web identity (EKS), ECS task roles or instance metadata. An endpoint must use
`https`, except for a loopback address (for MinIO or LocalStack in tests).

## Long-running tools and approvals

A tool marked `long_running()` returns an interim result at once (for example "ticket 42 opened"); the agent answers
with that and the call stays pending in the session. When the work finishes, deliver the result:

```rust,ignore
let turn = runner.run("ada", "chat-1", "refund my order", opts.clone()).await?;
for pending in turn.report.pending_tools() {
    queue.track(&pending.call_id, &pending.tool);    // your job system
}
// later, from a webhook or worker:
let turn = runner.complete_tool("ada", "chat-1", &call_id, "refunded 30 EUR", opts).await?;
```

Approvals work the same way: a turn that stops on `WaitingApproval` is saved, and `runner.resume(...)` answers it,
from any process.

## Stores

| Store | Feature | Use |
|---|---|---|
| `InMemorySessions` | — | Tests, single-process prototypes. |
| `SqliteSessions::open(path)` | `sqlite` | One machine. |
| `PostgresStore` | `ruxiq-store-postgres` | Several processes or pods; tables `ruxiq_sessions`, `ruxiq_session_events`, `ruxiq_session_scopes`. |

`get(key, recent_events)` returns the session with its most recent events (`None` for all), `list(owner)` the owner's
sessions newest first, `delete(key)` removes a session and its events but not the user's or app's shared state.

## Writing your own store

Implement `SessionStore` or `ArtifactStore` and run the conformance suites from `ruxiq-testkit` (feature `sessions`):

```rust,ignore
#[tokio::test]
async fn my_store_behaves() {
    ruxiq_testkit::conformance::session_store(|| async { MySessions::connect(&test_url()).await.unwrap() }).await;
    ruxiq_testkit::conformance::artifact_store(|| async { MyArtifacts::new(&test_bucket()) }).await;
}
```

The suites check versioning and conflicts, scope sharing, `temp:` handling, deletion, tenant isolation, artifact
versions, `user:` artifacts and name validation.

## Sessions into long-term memory

With the feature `memory`, `ingest_session(&memory_manager, &session, summarizer)` stores a session as a memory of its
user: a summary when you pass a `Summarizer`, otherwise the last 8,000 characters of the transcript. Read the session
with all its events first (`store.get(&key, None)`). Recall it in later sessions with `MemoryContext` (see
[memory](memory.md)).

## Security and limits

- **Who may use a session.** The tenant comes from the run's principal. When the principal names a subject, it must
  be the user whose session is used; otherwise the turn fails with `SessionError::Denied`. Authenticate callers with
  [auth](auth.md) and pass the principal in `RunOptions`.
- **Names.** Users, apps, session ids and artifact names are validated (letters, digits, `.`, `_`, `-`, spaces; at most
  200 characters for artifact names). File and object paths escape every part.
- **Artifact size and type.** Wrap any store in `LimitedArtifacts` to cap size and restrict MIME types; the artifact
  tools are rated `Sensitive` so registry policies and approvals apply to saves.
- **State is not secret.** Session state goes into instructions and event logs; keep credentials in a
  `CredentialProvider` (see [tools](tools.md#credentials)), not in state.
