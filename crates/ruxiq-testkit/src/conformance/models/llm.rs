//! The chat model suite: `conformance::llm(&my_model, LlmCapabilities::all()).await`.

use std::future::Future;
use std::time::Duration;

use futures_util::StreamExt;
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Message, Prompt, PromptConfig};
use ruxiq_models::response::{ChatResponse, ChatStream, TokenUsage};
use ruxiq_models::tool::{ToolCall, ToolDefinition};
use serde_json::{Value, json};

use super::conforms;

/// What a chat model claims to support. The [`llm`] suite checks exactly the claimed features, so a provider without
/// tool calling (say) still passes by saying so.
///
/// ```ignore
/// let caps = LlmCapabilities::all().json(false);          // tools, streaming and usage, but no JSON mode
/// let caps = LlmCapabilities::text_only().streaming(true); // plain text and streaming only
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct LlmCapabilities {
    /// `stream` yields the answer incrementally and ends with one `done` chunk.
    pub streaming: bool,
    /// The model calls offered tools and accepts tool results.
    pub tools: bool,
    /// `run_json` returns a JSON document that matches the schema.
    pub json: bool,
    /// Responses report token usage (non-zero counts).
    pub usage: bool,
    /// The same prompt always gets the same answer (test doubles, rule-based servers). Enables the check that a
    /// streamed answer equals the non-streamed one.
    pub deterministic: bool,
    /// Upper bound for each call, including draining a stream.
    pub time_limit: Duration,
}

impl LlmCapabilities {
    /// Everything except `deterministic`, with a 120 s limit per call.
    pub fn all() -> Self {
        Self {
            streaming: true,
            tools: true,
            json: true,
            usage: true,
            deterministic: false,
            time_limit: Duration::from_secs(120),
        }
    }

    /// Plain text answers only: no streaming, tools, JSON mode or usage claimed.
    pub fn text_only() -> Self {
        Self {
            streaming: false,
            tools: false,
            json: false,
            usage: false,
            ..Self::all()
        }
    }

    /// Whether `stream` yields the answer incrementally.
    pub fn streaming(mut self, yes: bool) -> Self {
        self.streaming = yes;
        self
    }

    /// Whether the model calls offered tools and accepts tool results.
    pub fn tools(mut self, yes: bool) -> Self {
        self.tools = yes;
        self
    }

    /// Whether `run_json` returns schema-valid JSON.
    pub fn json(mut self, yes: bool) -> Self {
        self.json = yes;
        self
    }

    /// Whether responses report token usage.
    pub fn usage(mut self, yes: bool) -> Self {
        self.usage = yes;
        self
    }

    /// Whether the same prompt always gets the same answer.
    pub fn deterministic(mut self, yes: bool) -> Self {
        self.deterministic = yes;
        self
    }

    /// Upper bound for each call, including draining a stream.
    pub fn time_limit(mut self, limit: Duration) -> Self {
        self.time_limit = limit;
        self
    }
}

impl Default for LlmCapabilities {
    fn default() -> Self {
        Self::all()
    }
}

/// The system prompt sent with every scenario; it tells a real model how to read the tool prompt.
const SYSTEM: &str = "You are being run through an automated conformance test. When the user writes `/call <tool> \
<json>`, call that tool exactly once with exactly those JSON arguments instead of answering in text. When a tool \
result arrives, answer in one short sentence that uses it.";
const PLAIN: &str = "Say hello in one short sentence.";
/// The `/call` convention is understood by [`ModelServer`](crate::ModelServer) and, given [`SYSTEM`], by real models.
const TOOL: &str = r#"/call get_weather {"city": "Paris"}"#;
const TOOL_RESULT: &str = r#"{"city": "Paris", "temperature_c": 21, "sky": "sunny"}"#;
const JSON: &str =
    "Name the capital of France and its country, as JSON with the fields `city` and `country`.";

fn config() -> PromptConfig {
    PromptConfig::builder().system_prompt(SYSTEM).build()
}

fn tools() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition::new(
            "get_weather",
            "Current weather for a city.",
            json!({
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name, e.g. Paris."}},
                "required": ["city"],
                "additionalProperties": false
            }),
        ),
        ToolDefinition::new(
            "get_time",
            "Current local time in a time zone.",
            json!({
                "type": "object",
                "properties": {"timezone": {"type": "string", "description": "IANA zone, e.g. Europe/Paris."}},
                "required": ["timezone"],
                "additionalProperties": false
            }),
        ),
    ]
}

fn json_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
        "required": ["city", "country"],
        "additionalProperties": false
    })
}

/// Checks a chat model against the [`LLM`] contract, limited to the claimed `caps`.
///
/// ```ignore
/// #[tokio::test]
/// async fn my_provider_is_an_llm() {
///     let model = MyProvider::new(MyConfig::from_env()).unwrap();
///     ruxiq_testkit::conformance::llm(&model, LlmCapabilities::all()).await;
/// }
/// ```
///
/// Scenarios: `provider()`/`model()` are non-empty; a plain prompt gets non-empty text, names the answering model and
/// calls no tool (none was offered); with `streaming`, the stream ends cleanly (no error item, nothing after a chunk
/// marked `done`), its deltas form the answer and tool calls arrive complete; with `tools`, a prompt that demands a tool gets a call to an offered tool whose
/// arguments match its schema (also when streamed), and a tool result in the history gets a text answer; with `json`,
/// `run_json` returns a document valid for the schema; with `usage`, every answer reports token counts.
///
/// The tool prompt follows [`ModelServer`](crate::ModelServer)'s `/call <tool> <json>` convention, explained to real
/// models in the system prompt. Calls are made in this fixed order, so a [`ScriptedLlm`](crate::ScriptedLlm) can be
/// scripted for it (skipped steps make no call):
///
/// 1. `run` — plain prompt (expects text);
/// 2. `stream` — plain prompt (if `streaming`; expects text);
/// 3. `run` — tool prompt (if `tools`; expects a call to `get_weather` with `{"city": "Paris"}`-shaped arguments);
/// 4. `run` — the call and its result in the history (if `tools`; expects text);
/// 5. `stream` — tool prompt (if `tools` and `streaming`; expects the same kind of call);
/// 6. `run_json` — asks for `{"city": .., "country": ..}` (if `json`; expects that JSON as text).
pub async fn llm<L: LLM + ?Sized>(model: &L, caps: LlmCapabilities) {
    assert!(
        !model.provider().trim().is_empty(),
        "[names] provider() is not empty"
    );
    assert!(
        !model.model().trim().is_empty(),
        "[names] model() is not empty"
    );
    let limit = caps.time_limit;

    // 1. plain text
    let plain = within(
        limit,
        "[run] plain prompt",
        model.run(Prompt::new(PLAIN, config())),
    )
    .await
    .unwrap_or_else(|e| panic!("[run] a plain prompt succeeds: {e}"));
    assert!(
        !plain.text.trim().is_empty(),
        "[run] a plain prompt gets non-empty text"
    );
    assert!(
        plain.tool_calls.is_empty(),
        "[run] no tool is called when none was offered, got {:?}",
        plain.tool_calls
    );
    answered_by(&plain, "[run]");
    if caps.usage {
        check_usage(&plain.usage, "[run]");
    }

    // 2. streamed plain text
    if caps.streaming {
        let (text, calls, usage) = drain(
            limit,
            "[stream] plain prompt",
            model.stream(Prompt::new(PLAIN, config())),
        )
        .await;
        assert!(
            !text.trim().is_empty(),
            "[stream] deltas add up to a non-empty answer"
        );
        assert!(
            calls.is_empty(),
            "[stream] no tool is called when none was offered, got {calls:?}"
        );
        if caps.deterministic {
            assert_eq!(
                text, plain.text,
                "[stream] deltas add up to the same text `run` returned"
            );
        }
        if caps.usage {
            check_usage(
                &usage.expect("[stream] usage is reported on a chunk when `usage` is claimed"),
                "[stream]",
            );
        }
    }

    if caps.tools {
        // 3. a prompt that demands a tool
        let offered = tools();
        let asked = within(
            limit,
            "[tools] tool prompt",
            model.run(Prompt::new(TOOL, config()).with_tools(offered.clone())),
        )
        .await
        .unwrap_or_else(|e| panic!("[tools] a prompt with tools succeeds: {e}"));
        check_calls(&asked.tool_calls, &offered, "[tools]");
        if caps.usage {
            check_usage(&asked.usage, "[tools]");
        }

        // 4. the result goes back; the model answers in text
        let mut calls = asked.tool_calls.clone();
        for (i, c) in calls.iter_mut().enumerate() {
            // providers that give no id leave it to the caller, as agents do
            if c.id.is_empty() {
                c.id = format!("call_{i}");
            }
        }
        let mut history = vec![
            Message::user(TOOL),
            Message::assistant_tool_calls(asked.text.clone(), calls.clone()),
        ];
        history.extend(
            calls
                .iter()
                .map(|c| Message::tool_result(&c.id, TOOL_RESULT)),
        );
        let answer = within(
            limit,
            "[tool result] round trip",
            model.run(
                Prompt::new("", config())
                    .with_history(history)
                    .with_tools(offered.clone()),
            ),
        )
        .await
        .unwrap_or_else(|e| {
            panic!("[tool result] a history ending in a tool result is accepted: {e}")
        });
        assert!(
            !answer.text.trim().is_empty(),
            "[tool result] the model answers in text once it has the result"
        );

        // 5. the same, streamed
        if caps.streaming {
            let (_, streamed, _) = drain(
                limit,
                "[stream tools] tool prompt",
                model.stream(Prompt::new(TOOL, config()).with_tools(offered.clone())),
            )
            .await;
            check_calls(&streamed, &offered, "[stream tools]");
        }
    }

    // 6. JSON mode
    if caps.json {
        let schema = json_schema();
        let r = within(
            limit,
            "[json] run_json",
            model.run_json(Prompt::new(JSON, config()), schema.clone()),
        )
        .await
        .unwrap_or_else(|e| panic!("[json] run_json succeeds: {e}"));
        let doc: Value = serde_json::from_str(r.text.trim())
            .unwrap_or_else(|e| panic!("[json] the text is one JSON document ({e}): {:?}", r.text));
        if let Err(problem) = conforms(&doc, &schema, "") {
            panic!("[json] the document matches the schema: {problem} in {doc}");
        }
        answered_by(&r, "[json]");
        if caps.usage {
            check_usage(&r.usage, "[json]");
        }
    }
}

async fn within<T>(limit: Duration, scenario: &str, fut: impl Future<Output = T>) -> T {
    tokio::time::timeout(limit, fut)
        .await
        .unwrap_or_else(|_| panic!("{scenario} answered within {limit:?}"))
}

fn answered_by(r: &ChatResponse, scenario: &str) {
    assert!(
        !r.model.trim().is_empty(),
        "{scenario} ChatResponse::model names the model that answered"
    );
}

fn check_usage(u: &TokenUsage, scenario: &str) {
    assert!(
        u.prompt_tokens > 0 && u.completion_tokens > 0 && u.total_tokens > 0,
        "{scenario} token usage is reported (`usage` is claimed): {u:?}"
    );
    assert!(
        u.total_tokens >= u.prompt_tokens.max(u.completion_tokens),
        "{scenario} total tokens cover prompt and completion: {u:?}"
    );
}

fn check_calls(calls: &[ToolCall], offered: &[ToolDefinition], scenario: &str) {
    assert!(
        !calls.is_empty(),
        "{scenario} a prompt that demands a tool gets a tool call"
    );
    for c in calls {
        let Some(def) = offered.iter().find(|d| d.name == c.name) else {
            panic!("{scenario} only offered tools are called, got `{}`", c.name);
        };
        if let Err(problem) = conforms(&c.arguments, &def.parameters, "") {
            panic!(
                "{scenario} arguments match the tool's schema: {problem} in {}",
                c.arguments
            );
        }
    }
    let weather = calls
        .iter()
        .find(|c| c.name == "get_weather")
        .unwrap_or_else(|| panic!("{scenario} the demanded tool `get_weather` is called"));
    assert!(
        weather.arguments["city"]
            .as_str()
            .is_some_and(|c| !c.trim().is_empty()),
        "{scenario} the arguments carry the requested city: {}",
        weather.arguments
    );
}

/// Reads a stream to its end: the text, the tool calls and the reported usage.
async fn drain(
    limit: Duration,
    scenario: &str,
    open: impl Future<Output = Result<ChatStream, ruxiq_models::error::ModelError>>,
) -> (String, Vec<ToolCall>, Option<TokenUsage>) {
    within(limit, scenario, async {
        let mut stream = open
            .await
            .unwrap_or_else(|e| panic!("{scenario} the stream opens: {e}"));
        let (mut text, mut calls, mut usage, mut done) = (String::new(), vec![], None, 0);
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.unwrap_or_else(|e| panic!("{scenario} no chunk is an error: {e}"));
            assert_eq!(
                done, 0,
                "{scenario} nothing follows the chunk marked done"
            );
            text.push_str(&chunk.delta);
            for c in &chunk.tool_calls {
                assert!(
                    !c.name.is_empty() && c.arguments.is_object(),
                    "{scenario} tool calls arrive complete (a name and an arguments object), got {c:?}"
                );
            }
            calls.extend(chunk.tool_calls);
            if chunk.usage.is_some() {
                usage = chunk.usage;
            }
            if chunk.done {
                done += 1;
            }
        }
        (text, calls, usage)
    })
    .await
}
