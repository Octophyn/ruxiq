# `ruxiq-models` — the model layer

Everything that talks to a language model goes through this crate. It defines one trait, [`LLM`](#calling-a-model), that
chat, streaming, tool calling and structured output all sit behind, so the rest of Ruxiq (agents, planners, judges,
summarisers) never knows or cares which provider is in use. It also provides the shared request/response types, an
embedding trait, retry/timeout handling, and a `Router` that spreads requests over several models.

- Crate: `ruxiq-models` · umbrella feature: `models`
- Providers (cargo features): `ollama` (default), `openai`, `anthropic`, `gemini`; any other by implementing `LLM`
- Depends on: nothing else in the workspace (it is the bottom of the stack)

```toml,cargo
[dependencies]
ruxiq-models = { version = "0.1", features = ["openai", "anthropic", "gemini"] }   # ollama is on by default
```

## Contents

1. [Concepts](#concepts)
2. [Messages and prompts](#messages-and-prompts)
3. [Prompt templates](#prompt-templates)
4. [Calling a model](#calling-a-model)
5. [Providers](#providers)
6. [Tool calling](#tool-calling)
7. [Structured output](#structured-output)
8. [Streaming](#streaming)
9. [Errors, retries and timeouts](#errors-retries-and-timeouts)
10. [Routing and fallback](#routing-and-fallback)
11. [Embeddings](#embeddings)
12. [Writing your own provider](#writing-your-own-provider)
13. [Production notes](#production-notes)

## Concepts

| Type | Module | What it is |
|---|---|---|
| `LLM` | `llm` | The trait every chat model implements: `run`, `stream`, `run_json`, plus `provider()` and `model()`. |
| `Prompt` | `prompt` | One request: new user text, earlier turns (`history`), available `tools`, and a `PromptConfig`. |
| `PromptConfig` | `prompt` | System prompt, temperature, max tokens, thinking, per-attempt timeout, retry count. `None` means "provider default". |
| `Message`, `Role` | `prompt` | One conversation turn: text, attachments, tool calls, reasoning. Roles: `System`, `User`, `Assistant`, `Tool`. |
| `Attachment`, `AttachmentPolicy` | `prompt` | An image, audio clip or document sent with a turn, and the limits untrusted ones are checked against. |
| `Thinking`, `Reasoning` | `prompt` | How much a model may reason, and the reasoning it returned (kept so it can be sent back). |
| `ChatResponse` | `response` | Text, tool calls, reasoning, token usage, finish reason and the model that actually answered. |
| `StreamChunk`, `ChatStream` | `response` | Incremental pieces of a streamed answer. |
| `ToolDefinition`, `ToolCall` | `tool` | What the model may call, and what it asked to call. |
| `ModelError` | `error` | One error type for every provider, with `is_retryable()` and `retry_after()`. |
| `Router` | `router` | An `LLM` that dispatches to several others (fallback, round-robin, cost-based). |
| `EmbeddingModel` | `embedding` | Text → vector. Used by RAG, memory and semantic caches. |

A design rule runs through the crate: **providers translate their native behaviour into these types**, so callers can
reason uniformly. A 429 from OpenAI, a 429 from Anthropic and a refused connection to Ollama all become a `ModelError`
with the same `is_retryable()` semantics.

## Messages and prompts

A conversation is a list of `Message`s. The system prompt is *not* a message: it lives in `PromptConfig`, because
providers place it differently (a top-level field for Anthropic, a first message for OpenAI).

```rust
use ruxiq_models::prompt::{Message, Prompt, PromptConfig};

let config = PromptConfig::builder()
    .system_prompt("You are a concise assistant.")
    .temperature(0.2)
    .max_tokens(400)
    .max_retries(2)
    .build();

// `text` is appended as the final user turn after `history`.
let prompt = Prompt::new("And what about Berlin?", config)
    .with_history(vec![
        Message::user("What is the capital of France?"),
        Message::assistant("Paris."),
    ]);

assert_eq!(prompt.messages().len(), 3);
```

`Prompt::messages()` returns the full ordered conversation (history followed by `text`, if `text` is non-empty). When you
already have the whole conversation in `history`, pass an empty `text`:

```rust
use ruxiq_models::prompt::{Message, Prompt, PromptConfig};

let prompt = Prompt::new("", PromptConfig::default())
    .with_history(vec![Message::user("Summarise this: ...")]);
assert_eq!(prompt.messages().len(), 1);
```

### `PromptConfig` defaults

| Field | Default | Meaning |
|---|---|---|
| `system_prompt` | `""` | Instructions for the whole conversation. |
| `temperature` | `None` | Provider default. Use `0.0` for deterministic-ish output (and to make response caching safe). |
| `max_tokens` | `None` | Provider default (Anthropic requires one: see `default_max_tokens` below). |
| `timeout` | `Some(60 s)` | **Per attempt**, not total. `.no_timeout()` removes it. |
| `max_retries` | `2` | Extra attempts after the first, for retryable errors only. |
| `thinking` | `None` | Reasoning effort for models that support it (see [Thinking and reasoning](#thinking-and-reasoning)). |

### Tool-related message constructors

```rust
use ruxiq_models::prompt::Message;
use ruxiq_models::tool::ToolCall;
use serde_json::json;

// The model asked for a tool...
let call = ToolCall::new("call_1", "get_weather", json!({"city": "Oslo"}));
let asked = Message::assistant_tool_calls("Let me check.", vec![call]);
// ...and this is the result you send back, tied to the call by id.
let result = Message::tool_result("call_1", "4°C, light rain");
assert_eq!(asked.tool_calls.len(), 1);
assert_eq!(result.tool_call_id.as_deref(), Some("call_1"));
```

`Message` implements `Serialize`/`Deserialize` (new fields default when absent), so conversations can be persisted. The
agent crate relies on this to save runs. `Message`, `Prompt`, `ChatResponse` and the other request/response types are
`#[non_exhaustive]`: build them with the constructors and `with_*` methods, so new fields do not break your code.

### Attachments

Images, audio and documents ride along with a turn. Anything that came from a user or a tool is untrusted: check it
against an `AttachmentPolicy` (MIME allow-list, size limits, content sniffing, URLs off unless allowed) before it
reaches a model. The agent does this for you with `AgentConfig::attachment_policy`.

```rust
use ruxiq_models::prompt::{Attachment, AttachmentPolicy, Prompt, PromptConfig};

let png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0x0D]; // bytes you received
let photo = Attachment::image(png, "image/png").named("receipt.png");
photo.check(&AttachmentPolicy::default())?;                     // 20 MiB images, 32 MiB PDFs, no URLs

// attachments on the prompt go with its final user turn
let prompt = Prompt::new("What is the total?", PromptConfig::default()).with_attachments([photo]);
assert_eq!(prompt.messages()[0].attachments.len(), 1);
```

| Provider | Images | PDFs / documents | Audio | URLs |
|---|---|---|---|---|
| OpenAI | yes | PDF (bytes) | wav, mp3 | images only |
| Anthropic | yes | PDF, plain text | no | images and documents |
| Gemini | yes | yes | yes | yes (`fileData`) |
| Ollama | yes | no | no | no |

An attachment a provider cannot take is refused with `ModelError::Unsupported` before anything is sent. Tool results can
carry attachments too (`Message::tool_result(..).with_attachment(..)`), for tools that produce charts or screenshots.

### Thinking and reasoning

`PromptConfig::thinking` sets how much a model may reason before answering: `Thinking::Off`, `Low`, `Medium`, `High`
or `Budget(tokens)`. Each provider maps it to its own setting, and models that cannot reason ignore it:

| Provider | Sent as |
|---|---|
| OpenAI | `reasoning_effort` (`low`/`medium`/`high`; `Off` sends nothing) |
| Anthropic | adaptive thinking with `output_config.effort`; `AnthropicThinking::Budget` sends `budget_tokens` for older models |
| Gemini | `thinkingLevel` (Gemini 3); `GeminiThinking::Budget` sends `thinkingBudget` (Gemini 2.5) |
| Ollama | `think: true/false`; `think_levels(true)` sends `low`/`medium`/`high` (gpt-oss) |

What the model returns as reasoning lands in `ChatResponse::reasoning` (and streams as `StreamChunk::reasoning_delta`).
Some providers require it back on the next turn: Anthropic's signed thinking blocks, and Gemini's thought signatures on
function calls (kept on `ToolCall::meta`). `ChatResponse::to_message()` keeps everything needed, including
`provider_data`, the provider's exact reply layout, which is replayed as long as the turn's text and tool calls are
unchanged. Reasoning from one provider is never sent to another.

```rust
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Message, Prompt, PromptConfig, Thinking};

async fn two_turns(llm: &dyn LLM) -> Result<(), ruxiq_models::error::ModelError> {
    let config = PromptConfig::builder().thinking(Thinking::Medium).build();
    let first = llm.run(Prompt::new("Plan a 3-day trip to Kyoto.", config.clone())).await?;
    for r in &first.reasoning {
        println!("[{} reasoned] {}", r.provider, r.text);
    }
    // keep the reply as it came, so its reasoning goes back with it
    let history = vec![Message::user("Plan a 3-day trip to Kyoto."), first.to_message()];
    llm.run(Prompt::new("Now make it cheaper.", config).with_history(history)).await?;
    Ok(())
}
```

## Prompt templates

The `template` module builds prompts from reusable templates (plain text, chat and few-shot), typed and parsed up
front.

* **`PromptTemplate`**: text with `{name}` placeholders, parsed once by `PromptTemplate::new` (an unclosed `{`, a lone
  `}` or a bad name is an error at parse time). `{{` and `}}` are literal braces. Names are
  `[A-Za-z_][A-Za-z0-9_.]*`; dots read nested JSON (`{user.name}`, `{items.0}`). `.variables()` lists the names in
  order of first appearance, `.partial(name, value)` returns a copy with one variable filled in, and `.strict()` makes
  extra variables an error (`TemplateError::Unused`) instead of being ignored. A missing variable is
  `TemplateError::Missing`.
* **`Vars`**: the values. Build with `Vars::new().set("k", v)`, `Vars::from_json(json!({...}))`, or from a
  `BTreeMap<String, String>` / `HashMap<String, String>` / iterator of pairs. Strings are inserted as they are; other
  JSON values as compact JSON.
* **`ChatTemplate`**: an ordered list of `system`, `user` and `assistant` templates plus `history("key")` slots that
  are filled at render time from `Histories`. `render` returns `Vec<Message>`; `to_prompt` returns a `Prompt` with
  every system entry in `PromptConfig::system_prompt` (joined by blank lines), the final `user` entry as `text`, and
  everything else as `history`.
* **`FewShot`**: examples rendered with a `PromptTemplate` (to one string) or a `ChatTemplate` (to messages you splice
  into a history slot). An `ExampleSelector` picks which: `FirstK` (default), `SemanticSelector` (cosine similarity
  over an `Arc<dyn EmbeddingModel>`, example embeddings computed once and cached) and `MaxChars` (a character budget
  over another selector's ranking).

Values are **inserted verbatim and never re-parsed**, so user input containing `{secret}` stays literal text; it cannot
pull in other variables.

```rust
use std::sync::Arc;
use ruxiq_models::embedding::{EmbeddingModel, OllamaEmbedding};
use ruxiq_models::llm::OllamaConfig;
use ruxiq_models::prompt::Message;
use ruxiq_models::template::{
    ChatTemplate, Example, FewShot, Histories, PromptTemplate, SemanticSelector, Vars,
};
use serde_json::json;

// A text template with a nested variable and a pre-filled one.
let greet = PromptTemplate::new("Hello {user.name}, answer in {lang}. {{braces}} stay literal.")?
    .partial("lang", "French")?;
let vars = Vars::from_json(json!({"user": {"name": "Ada"}}))?;
assert_eq!(greet.render(&vars)?, "Hello Ada, answer in French. {braces} stay literal.");

// Few-shot examples, chosen by similarity to the input.
let embedder: Arc<dyn EmbeddingModel> =
    Arc::new(OllamaEmbedding::new(OllamaConfig::new("nomic-embed-text"))?);
let shots = FewShot::new(
    vec![Example::pair("happy", "sad"), Example::pair("tall", "short"), Example::pair("hot", "cold")],
    ChatTemplate::new().user("{input}")?.assistant("{output}")?,
)
.selector(SemanticSelector::new(embedder).keys(["input"]))
.k(2);

// A chat template: system prompt, the examples, earlier turns, then the question.
let chat = ChatTemplate::new()
    .system("Give the antonym of the word.")?
    .history("examples")
    .optional_history("chat")
    .user("{word}")?;

let word = "warm";
let histories = Histories::new()
    .set("examples", shots.render(word).await?)
    .set("chat", vec![Message::user("big"), Message::assistant("small")]);
let mut prompt = chat.to_prompt(&Vars::new().set("word", word), &histories)?;
prompt.prompt_config.temperature = Some(0.0);
assert_eq!(prompt.text, "warm");
// `prompt` is ready for `llm.run(prompt)`.
```

Errors are `TemplateError` (`#[non_exhaustive]`): parse errors carry the byte position; `Missing`, `Unused`,
`MissingHistory`, `InvalidSelection` (a custom selector returned a bad index) and `Embedding` (the embedder failed).
Write your own selector by implementing the async, object-safe `ExampleSelector::select(input, examples, k)`, which
returns example indexes in display order.

## Calling a model

All calls are `async`. The trait is object safe, so you usually hold an `Arc<dyn LLM>`.

```rust
use std::sync::Arc;
use ruxiq_models::llm::{LLM, Ollama, OllamaConfig};
use ruxiq_models::prompt::{Prompt, PromptConfig};

let llm: Arc<dyn LLM> = Arc::new(Ollama::new(OllamaConfig::new("qwen3:4b"))?);

let reply = llm
    .run(Prompt::new("Say hello in French.", PromptConfig::default()))
    .await?;

println!("{} (answered by {}/{})", reply.text, llm.provider(), reply.model);
println!("{} prompt + {} completion tokens", reply.usage.prompt_tokens, reply.usage.completion_tokens);
```

`ChatResponse` fields: `text`, `tool_calls`, `reasoning`, `usage: TokenUsage`, `finish_reason` (`Stop`, `Length`,
`ToolCalls`, `ContentFilter` or `Other`), `provider_data` and `model` (the model that *actually* served the request —
meaningful when you call through a `Router`).

`TokenUsage` has `prompt_tokens` (cached input included), `completion_tokens` (reasoning included), `total_tokens`,
`reasoning_tokens` and `cached_prompt_tokens`; `TokenUsage::new(p, c)` fills the total.

## Providers

### Ollama (default feature)

Talks to Ollama's `/api/chat` and `/api/embed` directly (no client library in between).

```rust
use ruxiq_models::llm::{Ollama, OllamaConfig};

let local = Ollama::new(OllamaConfig::new("llama3.2"))?;                       // http://localhost:11434
let remote = Ollama::new(OllamaConfig::new("llama3.2").host("http://gpu-box").port(11434).keep_alive("30m"))?;
// OLLAMA_HOST and OLLAMA_API_KEY (for Ollama behind an authenticating proxy)
let from_env = Ollama::new(OllamaConfig::from_env("qwen3:4b")?)?;
```

### OpenAI and OpenAI-compatible servers (`openai` feature)

`OpenAIConfig::base_url` includes the version segment, so any server that speaks the OpenAI chat-completions protocol
(vLLM, LM Studio, Together, a corporate gateway) works.

```rust
use ruxiq_models::llm::{OpenAI, OpenAIConfig};

// Key from OPENAI_API_KEY.
let openai = OpenAI::new(OpenAIConfig::from_env("gpt-4o-mini")?)?;

// A compatible server. `legacy_max_tokens` sends `max_tokens` instead of `max_completion_tokens`.
// Reasoning such servers return (`reasoning_content`, `reasoning`) lands in `ChatResponse::reasoning`.
let vllm = OpenAI::new(
    OpenAIConfig::new("not-needed", "meta-llama/Llama-3.1-8B-Instruct")
        .base_url("http://vllm.internal:8000/v1")
        .legacy_max_tokens(true),
)?;
```

### Anthropic (`anthropic` feature)

Anthropic's API requires `max_tokens`; `default_max_tokens` (16 000) is used when the prompt does not set one.
Structured output uses the API's structured outputs (`output_config.format`), with the schema adapted to what it
accepts. For older models, `AnthropicJsonMode::ForcedTool` and `AnthropicThinking::Budget` restore the previous
behaviour.

```rust
use ruxiq_models::llm::{Anthropic, AnthropicConfig};

let claude = Anthropic::new(AnthropicConfig::from_env("claude-opus-5-5")?)?;
// thinking summaries are on by default (`thinking_display`); `drop_stale_thinking` asks the API to drop, not
// reject, earlier thinking after the conversation was edited (for example by history trimming)
let tolerant = Anthropic::new(AnthropicConfig::from_env("claude-opus-5-5")?.drop_stale_thinking(true))?;
```

### Gemini (`gemini` feature)

The Gemini API with an API key, or Vertex AI in a Google Cloud project. Vertex authenticates through a
`gcp::TokenProvider`: built in are a fixed token, the metadata server (Compute Engine, Cloud Run, GKE workload identity)
and gcloud user credentials; implement the trait to use anything else. Service-account key files are deliberately not
read.

```rust
use ruxiq_models::gcp;
use ruxiq_models::llm::{Gemini, GeminiConfig};

// GEMINI_API_KEY; or, with GOOGLE_CLOUD_PROJECT set, Vertex AI with application-default credentials
let gemini = Gemini::new(GeminiConfig::from_env("gemini-3-flash")?)?;

let vertex = Gemini::new(GeminiConfig::vertex(
    "my-project",
    "europe-west4",
    "gemini-3-pro",
    gcp::default_credentials()?,
))?;
```

Never put API keys in source or config files: use `from_env`, or load the key from your secret store and pass it to
`new`. The `ruxiq-config` crate supports `api_key_env` for exactly this.

## Tool calling

Describe a function with a `ToolDefinition` — a name, a description the model reads, and a JSON Schema for the
arguments. Attach definitions to the prompt; if the model wants to call one, `ChatResponse::tool_calls` is non-empty.

```rust
use ruxiq_models::llm::{LLM, Ollama, OllamaConfig};
use ruxiq_models::prompt::{Message, Prompt, PromptConfig};
use ruxiq_models::tool::ToolDefinition;
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Deserialize, JsonSchema)]
struct WeatherArgs {
    /// City name, e.g. "Oslo".
    city: String,
}

let llm = Ollama::new(OllamaConfig::new("qwen3:4b"))?;
// The schema is derived from the type; doc comments become field descriptions.
let weather = ToolDefinition::from_type::<WeatherArgs>("get_weather", "Current weather for a city");

let first = llm
    .run(Prompt::new("Is it raining in Oslo?", PromptConfig::default()).with_tools(vec![weather.clone()]))
    .await?;

if let Some(call) = first.tool_calls.first() {
    let args: WeatherArgs = serde_json::from_value(call.arguments.clone())?;
    let observation = format!("It is 4°C and raining in {}.", args.city);

    // Send the call and its result back so the model can answer.
    let history = vec![
        Message::user("Is it raining in Oslo?"),
        Message::assistant_tool_calls(first.text.clone(), first.tool_calls.clone()),
        Message::tool_result(call.id.clone(), observation),
    ];
    let answer = llm
        .run(Prompt::new("", PromptConfig::default()).with_history(history).with_tools(vec![weather]))
        .await?;
    println!("{}", answer.text);
}
```

Notes:

- `ToolCall::id` is whatever the provider supplied, or a synthesised id for providers that give none. Always echo it back
  in `Message::tool_result`.
- You rarely write this loop yourself: the `ruxiq-agent` crate runs it with validation, timeouts, approvals and limits.
  Use raw tool calling only when building something custom.
- `ToolDefinition::new(name, description, schema)` takes an explicit `serde_json::Value` schema when you do not have a
  Rust type.

## Structured output

`structured_run::<T>` asks the provider to constrain its answer to the JSON Schema of `T` and deserialises it.

```rust
use ruxiq_models::llm::{LLM, Ollama, OllamaConfig};
use ruxiq_models::prompt::{Prompt, PromptConfig};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Debug, Deserialize, JsonSchema)]
struct Ticket {
    category: String,
    urgent: bool,
    summary: String,
}

let llm = Ollama::new(OllamaConfig::new("qwen3:4b"))?;
let out = llm
    .structured_run::<Ticket>(Prompt::new("Customer: my invoice is wrong and I need it today!", PromptConfig::default()))
    .await?;

println!("{:?} (raw: {}, {} tokens)", out.data, out.raw, out.usage.total_tokens);
```

`structured_run` is only available on concrete types (it is generic, so it needs `Self: Sized`). On an `Arc<dyn LLM>` use
`run_json(prompt, schema)`, which returns the JSON document as `ChatResponse::text`:

```rust
use std::sync::Arc;
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Prompt, PromptConfig};
use serde_json::json;

async fn classify(llm: Arc<dyn LLM>, text: &str) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let schema = json!({
        "type": "object",
        "properties": { "label": { "type": "string", "enum": ["bug", "feature", "question"] } },
        "required": ["label"]
    });
    let r = llm.run_json(Prompt::new(text, PromptConfig::default()), schema).await?;
    Ok(serde_json::from_str(&r.text)?)
}
```

Providers constrain output their own way: OpenAI `response_format`, Anthropic structured outputs, Gemini
`responseJsonSchema`, Ollama `format`. They differ in which schema keywords they enforce (Anthropic drops numeric and
length limits, for example), so always validate the result and handle `ModelError::Serialization`.
The agent crate's `run_typed` adds a repair loop on top.

## Streaming

`stream` returns a `ChatStream` of `StreamChunk`s. Text arrives in `delta` and reasoning in `reasoning_delta`; tool calls
arrive complete (not as fragments) in `tool_calls` of the chunk in which they finish; the last chunk has `done: true`
and usually `usage`, `finish_reason`, the completed `reasoning` and any `provider_data`.

```rust
use ruxiq_models::llm::{LLM, Ollama, OllamaConfig};
use ruxiq_models::prompt::{Prompt, PromptConfig};
use futures_util::StreamExt;

let llm = Ollama::new(OllamaConfig::new("qwen3:4b"))?;
let mut stream = llm.stream(Prompt::new("Write a haiku about Rust.", PromptConfig::default())).await?;

let mut text = String::new();
while let Some(chunk) = stream.next().await {
    let chunk = chunk?;          // mid-stream errors arrive here as ModelError::Stream / Network
    print!("{}", chunk.delta);
    text.push_str(&chunk.delta);
    if chunk.done {
        if let Some(u) = chunk.usage {
            eprintln!("\n[{} tokens]", u.total_tokens);
        }
    }
}
```

Retries apply to *opening* the stream. Once bytes are flowing, an error is surfaced as-is — retrying would replay text the
caller has already seen.

## Errors, retries and timeouts

`ModelError` variants:

| Variant | Retryable | Typical cause |
|---|---|---|
| `Config(String)` | no | Missing key, bad URL. |
| `Network(String)` | yes | Connection refused/reset, DNS. |
| `Timeout(Duration)` | yes | A single attempt exceeded `PromptConfig::timeout`. |
| `Auth(String)` | no | HTTP 401/403. |
| `RateLimited { message, retry_after }` | yes | HTTP 429; `retry_after` carries the server's hint. |
| `Provider { status, message }` | only if `status >= 500` | Any other HTTP status from the provider (`ModelError::from_status`: 401/403 → `Auth`, 429 → `RateLimited`, everything else → `Provider { status: Some(n) }`, so a 400/404 is a non-retryable `Provider`). |
| `InvalidRequest(String)` | no | The request could not be built or was refused before/at the provider in a provider-specific way (e.g. Ollama rejecting a tool call or an invalid JSON schema). |
| `Serialization(String)` | no | The reply could not be parsed. |
| `Stream(String)` | no | A streamed reply broke off. |
| `Unsupported(String)` | no | The provider cannot do this (e.g. tools on a model without tool support). |
| `Routing(String)` | no | Every route failed (aggregate message). |

Retry behaviour (`reliability` module): exponential backoff starting at 200 ms, capped at 5 s, plus up to 50 ms of jitter;
if the server sent `Retry-After`, the delay is at least that (capped at 30 s). You can reuse it for your own calls:

```rust
use std::time::Duration;
use ruxiq_models::error::ModelError;
use ruxiq_models::reliability::with_retry;

let value = with_retry(Some(Duration::from_secs(5)), 3, || async {
    // any fallible operation that returns ModelError
    Ok::<_, ModelError>(42)
})
.await?;
assert_eq!(value, 42);
```

## Routing and fallback

`Router` is itself an `LLM`, so it drops in anywhere a model is expected.

| Strategy | Behaviour |
|---|---|
| `Fallback` (default) | Always start with the first registered route; move to the next on failure. |
| `RoundRobin` | Rotate the starting route per request (spreads load; still falls back). |
| `CostBased` | Start with the cheapest route by `cost_per_1k_tokens`. |

`RoutingPolicy { fallback_on_error, max_attempts }` controls what happens on failure: with `fallback_on_error: false` the
first error is returned as-is; `max_attempts` caps how many routes are tried.

```rust
use ruxiq_models::llm::{LLM, Ollama, OllamaConfig, OpenAI, OpenAIConfig};
use ruxiq_models::router::{Router, RoutingPolicy, RoutingStrategy};
use ruxiq_models::prompt::{Prompt, PromptConfig};

// Prefer the cheap local model; fall back to a hosted one if it is down.
let router = Router::new(RoutingStrategy::CostBased)
    .policy(RoutingPolicy { fallback_on_error: true, max_attempts: Some(2) })
    .priced_route(Ollama::new(OllamaConfig::new("qwen3:4b"))?, 0.0)
    .priced_route(OpenAI::new(OpenAIConfig::from_env("gpt-4o-mini")?)?, 0.6);

let r = router.run(Prompt::new("ping", PromptConfig::default())).await?;
println!("answered by {}", r.model);   // the route that actually served it
```

When every route fails you get `ModelError::Routing`, whose message lists each route's error (`provider/model: error; …`).
For streams, fallback happens only while *opening* the stream.

The router has no health memory: each request starts from the strategy's first choice. For circuit-breaking and
backoff across requests, wrap the router in the worker pool's breaker or the agent's `model_retries`.

## Embeddings

```rust
use ruxiq_models::embedding::{EmbeddingModel, OllamaEmbedding};
use ruxiq_models::llm::OllamaConfig;

let embedder = OllamaEmbedding::new(OllamaConfig::new("nomic-embed-text"))?
    .max_retries(3);

let one: Vec<f32> = embedder.embed("hello").await?;
let many: Vec<Vec<f32>> = embedder.batch_embed(&["a".to_string(), "b".to_string()]).await?;
assert_eq!(many.len(), 2);
println!("{} dimensions", one.len());
```

`batch_embed` preserves order. Also built in: `OpenAiEmbedding` (`openai` feature, any OpenAI-compatible `/embeddings`)
and `GeminiEmbedding` (`gemini` feature). All take `.dimensions(n)` for shorter vectors where the model supports it.

`embed_query` embeds a search query; it defaults to `embed`. Models trained to embed queries and documents differently
override it (`GeminiEmbedding` uses the `RETRIEVAL_QUERY` and `RETRIEVAL_DOCUMENT` task types), and RAG retrievers and
memory recall call it for queries.

Implement `EmbeddingModel` for any other service (hosted API, ONNX model) — RAG, memory and the semantic cache all take
`Arc<dyn EmbeddingModel>`.

## Writing your own provider

Implement `LLM` (three required methods plus two names). This is also how you build test doubles: the `ruxiq-testkit` crate
ships a `ScriptedLlm` built the same way.

```rust,items
use async_trait::async_trait;
use ruxiq_models::error::ModelError;
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::Prompt;
use ruxiq_models::response::{ChatResponse, ChatStream, StreamChunk, TokenUsage};
use futures_util::stream;
use serde_json::Value;

/// Replies with the user's last message in capitals.
pub struct Shouter;

#[async_trait]
impl LLM for Shouter {
    fn provider(&self) -> &str {
        "shouter"
    }
    fn model(&self) -> &str {
        "shouter-1"
    }

    async fn run(&self, prompt: Prompt) -> Result<ChatResponse, ModelError> {
        let last = prompt.messages().last().map(|m| m.content.to_uppercase()).unwrap_or_default();
        Ok(ChatResponse::new(last, "shouter-1").with_usage(TokenUsage::new(1, 1)))
    }

    async fn stream(&self, prompt: Prompt) -> Result<ChatStream, ModelError> {
        let r = self.run(prompt).await?;
        Ok(Box::pin(stream::iter(vec![Ok(StreamChunk::done(Some(r.usage)).with_text(r.text))])))
    }

    async fn run_json(&self, prompt: Prompt, _schema: Value) -> Result<ChatResponse, ModelError> {
        self.run(prompt).await
    }
}
```

Guidelines for a real provider: map HTTP statuses with `ModelError::from_status(status, body, retry_after)`; honour
`prompt.prompt_config.timeout` and `max_retries` by wrapping the network call in `reliability::with_retry` (agents send a single-attempt prompt and apply their own `model_timeout` and `model_retries`, so inside an agent every provider gets them); always set
`ChatResponse::model` to the model that answered; return `ModelError::Unsupported` rather than silently dropping tools; report failures
that happen before any output from `stream()` itself (not as the first stream item), so routing and fallback can react.

Build replies with `ChatResponse::new(text, model)` and `with_usage`, `with_tool_calls`, `with_reasoning`,
`with_finish_reason`; stream with `StreamChunk::text`, `reasoning_text`, `tool_calls` and `done`. If your API needs
something back on the next turn (a signature, an exact block layout), put it in `ToolCall::with_meta` or
`with_provider_data` as `{"provider": "<your provider()>", ..}` and read it back with `meta_for` and
`Message::provider_data_for`: agents and caches keep it with the conversation. Map `PromptConfig::thinking` and
`Message::attachments` if your model supports them, and refuse attachments it cannot take with
`ModelError::Unsupported`. The `ruxiq_models::gcp::TokenProvider` trait is available for Google Cloud-hosted models.

For an HTTP API, reuse what the built-in providers use (feature `http`): `ruxiq_models::http::{build_client,
check_status, sse_events, ndjson_values}` plus `reliability::with_retry`. `crates/ruxiq-models/examples/custom_provider.rs`
is a complete provider built that way, and a test runs it through the conformance suite.

**Check it** with `ruxiq_testkit::conformance::llm(&provider, LlmCapabilities::all())` (and `conformance::embedding` for an
`EmbeddingModel`), feature `models` — the built-in providers run the same suite (see `testkit.md`). **Use it from configuration**
by registering a factory: `Catalog::new().llm_provider("my-provider", |spec| …)` makes `provider = "my-provider"` work in
`ruxiq.yaml`, with provider-specific settings under `options` (see `config.md`).

## Production notes

- **One `Arc<dyn LLM>` per process per model**, shared across agents: providers pool connections internally.
- **Set timeouts deliberately.** The 60 s default is per attempt; with 2 retries a bad call can take three minutes before
  failing. Agents add their own `model_timeout`; use the lower of the two.
- **Temperature 0 + response cache** (`ruxiq-cache::CachedLlm`) gives you cheap, repeatable answers for lookups and
  classification.
- **Do not log prompts at info level.** They contain user data; the observability crate logs sizes and token counts
  instead.
- **Keys** come from the environment or a secret manager, never from files committed to source control.
- **Reasoning is bound to the conversation.** Anthropic's current models accept earlier thinking only while everything
  before it is unchanged, and Gemini needs thought signatures back with function calls. Keep replies with
  `to_message()`, keep provider tool-call ids (the agent does), and prefer appending to editing history; set
  `drop_stale_thinking` on Anthropic when your code trims or rewrites history.
- **Token accounting**: `TokenUsage` is whatever the provider reports. Providers that omit usage (some local servers)
  yield zeros, which makes token budgets ineffective — prefer iteration limits there.
