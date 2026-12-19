# Quickstart: your first agent in ten minutes

You will build an agent with a tool, make it ask for approval, give it a knowledge base, serve it over HTTP, and test it without a model. Each step compiles against the real crates.

## 0. Prerequisites

- Rust 1.90 or newer, and for real models either [Ollama](https://ollama.com) running locally (`ollama pull qwen3:4b`) or an API key (`ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY`).
- Dependencies (see `modules/ruxiq.md` for the umbrella crate alternative):

```toml,cargo
[dependencies]
ruxiq-agent  = "0.1"
ruxiq-models = "0.1"          # add features = ["anthropic"], ["openai"] or ["gemini"] for hosted models
ruxiq-tools  = "0.1"
tokio = { version = "1", features = ["full"] }
schemars = "1"
serde = { version = "1", features = ["derive"] }

[dev-dependencies]
ruxiq-testkit = "0.1"   # steps 3, 5 and 7 use its scripted model
```

## 1. An agent with a tool

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_models::llm::{LLM, Ollama, OllamaConfig};
use ruxiq_tools::{FnTool, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Deserialize, JsonSchema)]
struct Weather {
    /// City name, e.g. "Oslo".
    city: String,
}

let llm: Arc<dyn LLM> = Arc::new(Ollama::new(OllamaConfig::new("qwen3:4b"))?);

let agent = Agent::builder(llm)
    .system_prompt("You are a helpful assistant. Use tools when they help.")
    .tool(Arc::new(
        FnTool::new("weather", "Current weather for a city.", |a: Weather| async move {
            Ok::<_, ToolError>(format!("It is 7°C and cloudy in {}", a.city))
        })
        .read_only(),                      // safe: no approval needed
    ))
    .build()?;

let report = agent.run("Do I need a jacket in Oslo today?").await?;
println!("{}", report.text().unwrap_or("(no answer)"));
println!("status {:?}, {} steps, {} tokens", report.status, report.steps, report.usage.total_tokens);
```

What happened: the model asked for `weather`; Ruxiq validated the arguments against the schema generated from `Weather`, ran the tool, fed the result back, and the model answered. Limits (12 steps, tool-call caps, loop detection) applied automatically.

## 2. Stream the answer

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, AgentEvent, RunOptions};
use ruxiq_models::llm::{LLM, Ollama, OllamaConfig};
use futures_util::StreamExt;

let llm: Arc<dyn LLM> = Arc::new(Ollama::new(OllamaConfig::new("qwen3:4b"))?);
let agent = Arc::new(Agent::builder(llm).stream(true).build()?);

let mut run = agent.stream("Explain ownership in Rust in three sentences", RunOptions::new());
while let Some(event) = run.next().await {
    if let AgentEvent::TextDelta { delta, .. } = event { print!("{delta}"); }
}
let report = run.finish().await?;
println!("\n[{:?}]", report.status);
```

## 3. Make a dangerous tool ask first

```rust
use std::sync::Arc;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::{Agent, Decision, RunOptions, RunStatus};
use ruxiq_tools::{FnTool, NoArgs, Risk, ToolError};
use serde_json::json;

// ScriptedLlm plays back canned replies: no model needed. Swap in a real LLM later; nothing else changes.
let llm = Arc::new(ScriptedLlm::new(vec![Reply::call("delete_all", json!({})), Reply::text("Everything is deleted.")]));
let agent = Agent::builder(llm)
    .tool(Arc::new(FnTool::new("delete_all", "Deletes everything.", |_: NoArgs| async move { Ok::<_, ToolError>("deleted") }).risk(Risk::Dangerous)))
    .build()?;

let report = agent.run("clean up").await?;
assert_eq!(report.status, RunStatus::WaitingApproval);          // the tool has NOT run
let ask = &report.pending_approvals[0];
println!("approve `{}` with {}?", ask.tool, ask.arguments);

let done = agent.resume(report.state, vec![(ask.call_id.clone(), Decision::Approve)], RunOptions::new()).await?;
assert_eq!(done.status, RunStatus::Completed);
```

`Risk::Dangerous` tools wait for a person by default. The run state is plain data — store it, show the request in a UI, answer tomorrow.

## 4. Give it a knowledge base

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_testkit::HashEmbedder;       // use a real embedding model (e.g. OllamaEmbedding) in applications
use ruxiq_rag::{InMemoryVectorStore, KnowledgeBase};

let kb = KnowledgeBase::new(Arc::new(HashEmbedder::new(256)), Arc::new(InMemoryVectorStore::new()))?;
kb.ingest_documents(vec![Document::new(Source::new(SourceKind::Memory, "policy/refunds"), "Refunds are issued within 14 days of purchase.")]).await;
// or from disk:  kb.ingest_dir("./docs").await;

let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![])))
    .system_prompt("Answer from the knowledge base and cite sources like [1].")
    .tool(Arc::new(kb.tool("search_docs", "Search the documentation.").into_agent_tool()))
    .build()?;
```

## 5. Serve it

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_serve::{ApiKeys, Server};
use ruxiq_tools::Principal;

let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("hi!")]))).build()?);
let keys = ApiKeys::new().key("dev-key", Principal::anonymous().subject("me").tenant("dev").grant("agents:helper:run"));
let server = Server::new(Arc::new(keys)).agent("helper", agent).require_permission("agents:{agent}:run");

let listener = Server::bind("127.0.0.1:8080".parse()?).await?;
tokio::spawn(server.serve(listener));
```

```sh
curl -s localhost:8080/v1/agents/helper/run -H 'Authorization: Bearer dev-key' -H 'content-type: application/json' -d '{"input":"hello"}'
curl -N localhost:8080/v1/agents/helper/stream -H 'Authorization: Bearer dev-key' -H 'content-type: application/json' -d '{"input":"hello"}'
```

## 6. Or skip the code: configuration + CLI

```sh
ruxiq init demo && cd demo
ruxiq check && ruxiq run assistant "hello"                             # needs Ollama (or edit the model in ruxiq.toml)
RUXIQ_API_KEY=dev-key ruxiq serve                                      # HTTP API for every configured agent
```

## 7. Test it

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_eval::{Case, Evaluator};

let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Paris is the capital of France.")]))).build()?);
let report = Evaluator::new(agent)
    .evaluate(&[Case::new("capital", "Capital of France?").expect_contains("Paris").max_steps(2)])
    .await;
assert!(report.all_passed(), "{}", report.render());
```

## Where next

- Concepts by crate: [`../README.md`](../README.md).
- Everything combined for a real deployment: [`production-guide.md`](production-guide.md).
- Deeper on the agent loop, limits and approvals: [`../modules/agent.md`](../modules/agent.md); tools and security pipeline: [`../modules/tools.md`](../modules/tools.md).
