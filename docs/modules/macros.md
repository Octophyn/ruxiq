# `ruxiq-macros`: `#[tool]`, `#[derive(ToolArgs)]`, `#[derive(GraphState)]`

Procedural macros that remove boilerplate from tools and graph states. **Don't depend on `ruxiq-macros` directly.** Use the crates that re-export it:

| Macro | Import from | Also in |
|---|---|---|
| `#[tool]` | `ruxiq_tools::tool` | `ruxiq::prelude` (features `tools` / `agent`) |
| `#[derive(ToolArgs)]` | `ruxiq_tools::ToolArgs` | `ruxiq::prelude` |
| `#[derive(GraphState)]` | `ruxiq_graph::GraphState` | `ruxiq::prelude` (feature `graph`) |

The generated code refers to `ruxiq_tools` / `ruxiq_graph` (or `ruxiq::tools` / `ruxiq::graph` when you only depend on the umbrella crate), so you don't need `serde` or `schemars` in your own `Cargo.toml` for the tool macros.

## Contents

1. [`#[tool]`: a tool from a function](#tool-a-tool-from-a-function)
2. [`#[derive(ToolArgs)]`: typed arguments for `FnTool`](#derivetoolargs-typed-arguments-for-fntool)
3. [`#[derive(GraphState)]`: graph state with reducers](#derivegraphstate-graph-state-with-reducers)
4. [Which one to use](#which-one-to-use)
5. [Errors the macros report](#errors-the-macros-report)

## `#[tool]`: a tool from a function

`#[tool]` keeps your function as it is and adds a second function, `<name>_tool()`, which returns a ready `FnTool`. That `FnTool` is still a builder, so you can chain more policies before registering it.

```rust,items
use ruxiq_tools::{tool, ToolContext, ToolError};

/// Current weather for a city.
///
/// Reads a public weather service.
///
/// # Arguments
/// * `city` - City name, e.g. "Oslo".
/// * `unit` - "c" or "f".
///   Celsius unless the user asks otherwise.
/// * `days` - Days ahead, 0 for today.
#[tool(read_only, idempotent, tag = "weather", timeout_ms = 2500)]
async fn weather(
    city: String,
    #[arg(default = "c")] unit: String,
    #[arg(default)] days: u32,
) -> Result<String, ToolError> {
    if city.trim().is_empty() {
        return Err(ToolError::InvalidInput("city must not be empty".into()));
    }
    Ok(format!("{city}: 7°{unit} in {days} days"))
}

/// Adds two numbers. Cannot fail, so it returns a plain value.
#[tool(name = "plus", risk = Sensitive, permission = "math")]
fn add(a: f64, b: Option<f64>) -> f64 {
    a + b.unwrap_or(0.0)
}

/// Who is calling. A `ToolContext` parameter receives the call's context and is not an argument.
#[tool]
async fn whoami(ctx: &ToolContext) -> Option<String> {
    ctx.principal.subject.clone()
}

async fn register_them() -> Result<(), Box<dyn std::error::Error>> {
    use std::sync::Arc;
    use std::time::Duration;
    use ruxiq_tools::{Tool, ToolRegistry};

    let registry = ToolRegistry::new();
    registry.register(Arc::new(weather_tool().timeout(Duration::from_secs(5))))?; // still a builder
    registry.register(Arc::new(add_tool()))?;
    registry.register(Arc::new(whoami_tool()))?;

    let spec = weather_tool().spec().clone();
    assert_eq!(spec.name, "weather");
    assert_eq!(spec.input_schema["required"], serde_json::json!(["city"]));
    assert_eq!(add(1.0, None), 1.0); // the original function is unchanged
    Ok(())
}
```

What the macro takes from your code:

| From | Becomes |
|---|---|
| function name | tool name (override with `name = "..."`) |
| doc comment, minus `# Arguments` | tool description, which is **required** (or give `description = "..."`) |
| `` * `param` - text `` lines under `# Arguments` | each parameter's description; indented lines that follow are joined onto it |
| parameters | a generated arguments struct, `<Name>ToolArgs`, with a JSON schema |
| `Option<T>` parameter | optional argument |
| `#[arg(default)]` / `#[arg(default = expr)]` | optional argument with a default (`expr` is also shown to the model as the schema `default`) |
| `ToolContext` or `&ToolContext` parameter | the call's context (principal, cancel token, metadata, `call_id`); not part of the schema |
| return `Result<T, E>` with `E: Into<ToolError>` | errors are mapped through `Into<ToolError>` |
| return plain `T` | a tool that cannot fail |

`T` must implement `Serialize`. Non-`async` functions work too.

**Options** on `#[tool(...)]`:

| Option | Same as the `FnTool` method |
|---|---|
| `name = "..."`, `description = "..."` | the constructor arguments |
| `read_only`, `idempotent`, `long_running` | `.read_only()`, `.idempotent()`, `.long_running()` |
| `risk = Safe \| Sensitive \| Dangerous` | `.risk(Risk::…)` |
| `permission = "..."` (repeatable) | `.permission(..)` |
| `tag = "..."` (repeatable) | `.tag(..)` |
| `timeout_ms = 5000` | `.timeout(Duration::from_millis(5000))` |
| `crate = "path"` | where `ruxiq-tools` is, if it was renamed in `Cargo.toml` |

**Parameter attributes:**

| Attribute | Effect |
|---|---|
| `#[arg(default)]` | optional; uses `Default::default()` |
| `#[arg(default = expr)]` | optional; uses `expr`, which must be `Serialize` |
| `#[arg(rename = "name")]` | the argument name the model uses |
| `#[arg(description = "...")]` | replaces the doc-comment description |

**Validation is strict.** Arguments are checked before your function runs:

- a missing required argument gives `ToolError::InvalidInput("… city …")`;
- a wrong type gives `InvalidInput("… argument `days` …")`;
- an unknown argument (a model typo) gives `InvalidInput("unknown argument `cty` … expected one of `city`, …")`.

The agent sends these errors back to the model, so it can correct itself.

## `#[derive(ToolArgs)]`: typed arguments for `FnTool`

Use it when you build the `FnTool` yourself, for example to capture state in the closure, and want typed arguments without depending on `serde` and `schemars`.

```rust,items
use std::sync::Arc;
use ruxiq_tools::{FnTool, Tool, ToolArgs, ToolError};

/// Search the catalogue.
#[derive(ToolArgs, Debug)]
struct Search {
    /// Words to look for.
    query: String,
    /// Most results to return.
    #[arg(default = 5)]
    limit: u32,
    /// Only this category.
    category: Option<String>,
    /// Sort order.
    #[arg(rename = "order", description = "\"asc\" or \"desc\".")]
    sort: Option<String>,
    /// A price range.
    filter: Option<PriceRange>,
}

/// A price range. Nested `ToolArgs` structs work.
#[derive(ToolArgs, Debug)]
struct PriceRange {
    /// Lowest price.
    min: f64,
}

fn search_tool(catalogue: Arc<Vec<String>>) -> Arc<dyn Tool> {
    Arc::new(
        FnTool::new("search", "Searches the catalogue.", move |args: Search| {
            let catalogue = catalogue.clone();
            async move {
                let hits: Vec<String> = catalogue
                    .iter()
                    .filter(|item| item.contains(&args.query))
                    .take(args.limit as usize)
                    .cloned()
                    .collect();
                let _ = (&args.category, &args.sort, &args.filter);
                Ok::<_, ToolError>(hits)
            }
        })
        .read_only(),
    )
}
```

Rules:

- Doc comments become schema descriptions. Give every field one, because the model reads them.
- A field is required unless it is `Option<T>` or has `#[arg(default)]` / `#[arg(default = expr)]`.
- Unknown arguments are refused.
- Field types need `Deserialize` and `JsonSchema`; nested `ToolArgs` structs have both.
- Only structs with named fields and no generic parameters. `#[tool_args(crate = "path")]` sets where `ruxiq-tools` is.

## `#[derive(GraphState)]`: graph state with reducers

Implements `ruxiq_graph::GraphState` for a struct and generates an update type, `<Name>Update`, where every field is optional and has a setter. A node returns an update, and each field's **reducer** decides how the update combines with the current value.

```rust,items
use std::collections::BTreeMap;
use ruxiq_graph::GraphState;
use ruxiq_models::prompt::Message;
use serde::{Deserialize, Serialize};

fn keep_max(current: &mut u32, update: u32) {
    *current = (*current).max(update);
}

#[derive(Clone, Default, Serialize, Deserialize, GraphState)]
struct Research {
    /// No attribute: replaced. Two nodes writing it in one step is a `GraphError::Conflict`.
    topic: String,
    /// The conversation the built-in agent, model and tool nodes use.
    #[graph(messages)]
    #[reducer(append)]
    messages: Vec<Message>,
    #[reducer(append)]
    notes: Vec<String>,
    #[reducer(merge)]
    sources: BTreeMap<String, String>,
    #[reducer(add)]
    steps: u32,
    #[reducer(with = keep_max)]
    best_score: u32,
}

fn an_update() -> ResearchUpdate {
    Research::update()
        .notes(vec!["found the RFC".into()])
        .steps(1u32)
        .best_score(7u32)
}
```

| Attribute | Effect |
|---|---|
| none, `#[reducer(replace)]` | the update replaces the value; two writers in one step is an error |
| `#[reducer(append)]` | appends (`Vec`, `VecDeque`, `String`, or your type implementing `Append`) |
| `#[reducer(merge)]` | adds or replaces entries (maps, sets, JSON objects, `Option`, or your type implementing `Merge`) |
| `#[reducer(add)]` | `+=` |
| `#[reducer(with = path)]` | calls `fn(&mut T, T)` |
| `#[reducer(with = path, update = U)]` | calls `fn(&mut T, U)`; the update field has type `U` |
| `#[graph(messages)]` on one `Vec<Message>` field (with `append`) | also implements `HasMessages`, so `AgentNode::chat`, `ModelNode` and `ToolsNode` work on this state |
| `#[graph(crate = "path")]` on the struct | where `ruxiq-graph` is, if renamed |

`overwrite_<field>(value)` on the update replaces a value whatever its reducer. `#[serde(rename)]` and `#[serde(rename_all)]` apply to the update type too, so checkpoints and HTTP payloads use the same names. See [graph.md](graph.md) for building and running graphs.

## Which one to use

| Situation | Use |
|---|---|
| A stateless tool, written as a function | `#[tool]` |
| A tool that captures state (a client, a pool, config) | `FnTool::new` + `#[derive(ToolArgs)]`, or `FnTool::with_context` |
| A tool with a custom health probe or a dynamic spec | implement `Tool` yourself ([tools.md](tools.md#by-implementing-tool)) |
| A graph whose fields you know at compile time | `#[derive(GraphState)]` |
| A graph defined in a config file, or with fields chosen at run time | `JsonState` ([graph.md](graph.md)) |

## Errors the macros report

They're compile errors pointing at your code. The repository pins them with `trybuild` (`crates/ruxiq-tools/tests/ui`, `crates/ruxiq-graph/tests/ui`):

| You wrote | The macro says |
|---|---|
| `#[tool]` with no doc comment | a tool needs a description for the model: add a doc comment or `#[tool(description = "...")]` |
| `#[tool]` on a method | #[tool] works on free functions; for a method, implement `Tool` or wrap it in `FnTool` |
| `#[tool]` on a generic function | #[tool] functions cannot be generic: the arguments schema needs concrete types |
| a `&str` or `&[T]` parameter | tool arguments are deserialised from JSON, so they must be owned: use `String` instead of `&str`, … |
| a pattern parameter such as `(a, b): (i32, i32)` | #[tool] parameters must be plain names, e.g. `city: String` |
| `# Arguments` naming a parameter that doesn't exist | the doc comment describes `y`, which is not a parameter |
| an unknown option such as `#[tool(readonly)]` | expected `name`, `description`, `read_only`, … or `crate` |
| `risk = High` | expected `Safe`, `Sensitive` or `Dangerous` |
| `#[derive(ToolArgs)]` on a tuple struct, enum or generic struct | ToolArgs needs a struct with named fields / does not support generic parameters |
| an unknown reducer | expected `replace`, `append`, `merge`, `add` or `with = function` |
| two reducers on one field | a field has one reducer |
| `update = Type` without `with = …` | `update = Type` goes with `with = function` |
| `#[graph(messages)]` without `#[reducer(append)]` | the `messages` field needs #[reducer(append)] |
| two `#[graph(messages)]` fields | only one field can be the `messages` field |
| `#[derive(GraphState)]` on an enum, tuple struct or generic struct | GraphState can only be derived for structs / needs named fields / cannot be derived for generic structs |
