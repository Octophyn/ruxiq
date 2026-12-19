# `ruxiq-testkit` — testing agents and stores

Test support for applications built on Ruxiq. Add it under `[dev-dependencies]` **only**: nothing in it belongs in a production binary, and no production crate depends on it.

```toml,cargo
[dev-dependencies]
ruxiq-testkit = { version = "0.1", features = ["runs", "jobs"] }
```

| Item | What it is for |
|---|---|
| `ScriptedLlm`, `Reply` | A model that plays back canned replies and records every prompt. Tests agent behaviour without a provider. It fails when the script runs out, so a loop that runs too long fails loudly. |
| `HashEmbedder` | A deterministic bag-of-words embedder with call counters, for retrieval and memory tests. It has no semantic understanding. |
| `ModelServer` | A small OpenAI-compatible server on the loopback interface, for testing a whole program (the `ruxiq` binary, your service) over HTTP. |
| `conformance::*` | Behaviour suites a custom store must pass (features below). |
| `pki::TestPki` (feature `pki`) | A throwaway certificate authority that writes server and client certificates (`server(name, hosts)`, `client(name)`) into a directory, for TLS and mutual-TLS tests. **DEVELOPMENT ONLY - NOT SECURE FOR PRODUCTION.** |

## A scripted model

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};

let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("Paris.")]));
let agent = Agent::builder(llm.clone()).system_prompt("Answer briefly.").build()?;
let report = agent.run("Capital of France?").await?;
assert_eq!(report.text(), Some("Paris."));
assert_eq!(llm.calls(), 1);
```

`Reply::call(name, arguments)` asks for a tool call, `Reply::calls(..)` for several, and `ScriptedLlm::then_fail("message")` scripts a provider failure. `Reply::with_reasoning(text)` adds signed reasoning (streamed as reasoning deltas first), to test that it reaches the next turn.

## A whole program against a stand-in model

`ModelServer` answers `POST /v1/chat/completions`, streaming or not, by fixed rules: a message gets `reply: <message>`; `/call <tool> <json>` asks for that tool (if offered) and the result comes back as `the tool returned: <result>`.

```rust
use ruxiq_testkit::ModelServer;

let server = ModelServer::start()?;
let config = format!(
    "[agents.t.model]\nprovider = \"openai\"\nmodel = \"any\"\napi_key = \"test\"\nbase_url = \"{}\"\n",
    server.base_url()
);
// write `config` to a file and run `ruxiq -c <file> run t "hello"`: it prints `reply: hello`
```

## Conformance suites

Every extension trait has a behaviour suite. Run it against your own implementation: if it passes, the implementation behaves like the built-in ones and fits everywhere they do (agents, the knowledge base, `ruxiq-config`'s `Catalog`, the servers). Failures panic and name the scenario, for example `[stream] deltas add up to the final text`. The built-ins run the same suites in this repository's tests.

| Feature | Function | For |
|---|---|---|
| `runs` | `conformance::run_store(fresh)` | `ruxiq_agent::RunStore` |
| `memory` | `conformance::memory_store(fresh)` | `ruxiq_memory::MemoryStore` |
| `jobs` | `conformance::job_store(fresh)` | `ruxiq_worker::JobStore` |
| `workflow` | `conformance::state_store(fresh)` | `ruxiq_workflow::StateStore` |
| `graph` | `conformance::checkpoint_store(fresh)` | `ruxiq_graph::CheckpointStore` |
| `sessions` | `conformance::session_store(fresh)` | `ruxiq_session::SessionStore` |
| `sessions` | `conformance::artifact_store(fresh)` | `ruxiq_session::ArtifactStore` |
| `a2a` | `conformance::task_store(fresh)` | `ruxiq_a2a::TaskStore` |
| `cache` | `conformance::cache(fresh)` | `ruxiq_cache::Cache` |
| `models` | `conformance::llm(&model, LlmCapabilities)` | `ruxiq_models::llm::LLM` |
| `models` | `conformance::embedding(&model, EmbeddingOptions)` | `ruxiq_models::embedding::EmbeddingModel` |
| `rag` | `conformance::vector_store(fresh)` | `ruxiq_rag::VectorStore` |
| `rag` | `conformance::keyword_index(fresh)` | `ruxiq_rag::KeywordIndex` |
| `rag` | `conformance::chunk_store(fresh)` | `ruxiq_rag::ChunkStore` |
| `rag` | `conformance::retriever(build)` | `ruxiq_rag::Retriever` (`build` gets a fixed corpus of chunks and returns a retriever over it) |
| `rag` | `conformance::reranker(&r)` | `ruxiq_rag::Reranker` |
| `rag` | `conformance::chunker(&c, &samples)` | `ruxiq_rag::Chunker` |
| `rag` | `conformance::parser(&p, &samples)` (not async) | `ruxiq_rag::Parser` (garbage, truncated and corrupted inputs are derived from your samples) |
| `rag` | `conformance::loader(&l)` | `ruxiq_rag::Loader` (must yield at least one document) |
| `rag` | `conformance::graph_store(fresh)` | `ruxiq_rag::GraphStore` (also checks that `PersistentGraph` rebuilds the same graph) |
| `tools` | `conformance::tool(tool, ToolOptions)` | `ruxiq_tools::Tool` |
| `tools` | `conformance::rate_limit_backend(fresh)` | `ruxiq_tools::RateLimitBackend` (uses real time, about 6 s) |
| `guards` | `conformance::guard(&g, GuardSamples)` | `ruxiq_agent::Guard` |

Store suites take a factory that returns an **empty** store each time it is called:

```rust,ignore
#[tokio::test]
async fn my_store_conforms() {
    ruxiq_testkit::conformance::run_store(|| async { MyStore::connect_to_an_empty_database().await }).await;
    ruxiq_testkit::conformance::vector_store(|| async { MyVectorStore::fresh_collection().await }).await;
}
```

A model provider is checked against what it claims to support. Real models are not deterministic, so the checks are behavioural (non-empty text, deltas that add up, tool calls that name an offered tool with schema-valid arguments, JSON that fits the schema, usage reported). The suite calls the model in a fixed order (plain run, plain stream, run with tools, tool-result round trip, stream with tools, `run_json`) and its tool prompt follows `ModelServer`'s `/call` convention, so a scripted stand-in can pass it too:

```rust,ignore
use ruxiq_testkit::conformance::{embedding, llm, EmbeddingOptions, LlmCapabilities};

#[tokio::test]
#[ignore = "calls the live API"]
async fn my_provider_conforms() {
    let model = MyProvider::new(MyConfig::from_env("my-model")).unwrap();
    llm(&model, LlmCapabilities::all().json(false)).await;          // or LlmCapabilities::text_only()
    embedding(&MyEmbedder::from_env().unwrap(), EmbeddingOptions::new().expect_semantic(true)).await;
}
```

A tool is checked for a valid spec, schema enforcement before the tool runs (invalid inputs derived from its schema plus yours), your example inputs succeeding (also concurrently), optional cancellation and a prompt health check:

```rust,ignore
use ruxiq_testkit::conformance::{tool, ToolOptions};
use serde_json::json;

tool(
    Arc::new(MyTool::new()),
    ToolOptions::new()
        .example(json!({"order_id": 7}))
        .invalid(json!({"order_id": -1}))          // must fail the schema
        .cancellable(json!({"order_id": 8})),      // only if the tool honours ToolContext::cancel
)
.await;
```

A guard is fed empty, control-character, multi-byte, 64 KiB and deeply nested inputs at every hook (it must not panic and must answer within the time limit), must be deterministic unless marked `stateful()`, and must give the verdicts you expect for your samples:

```rust,ignore
use ruxiq_testkit::conformance::{guard, GuardCheck, GuardSamples};
use serde_json::json;

guard(
    &MyGuard::new(),
    GuardSamples::new()
        .blocks(GuardCheck::tool_call("shell", json!({"cmd": "rm -rf /"})))
        .rewrites(GuardCheck::output("call me on 555-0100"))
        .allows(GuardCheck::input("what is the weather?")),
)
.await;
```
