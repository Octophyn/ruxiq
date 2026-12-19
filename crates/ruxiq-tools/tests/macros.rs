//! `#[tool]` and `#[derive(ToolArgs)]`: what they generate, and (with trybuild) what they refuse.

use std::time::Duration;

use ruxiq_tools::{Risk, Tool, ToolArgs, ToolContext, ToolError, tool};
use serde_json::json;

/// Current weather for a city.
///
/// Reads a weather service.
///
/// # Arguments
/// * `city` - City name, e.g. "Oslo".
/// * `unit` - "c" or "f".
///   Celsius unless asked.
/// * `days` - Days ahead, 0 for today.
#[tool(read_only, idempotent, tag = "weather", timeout_ms = 2500)]
async fn weather(
    city: String,
    #[arg(default = "c")] unit: String,
    #[arg(default)] days: u32,
) -> Result<String, ToolError> {
    if city.is_empty() {
        return Err(ToolError::InvalidInput("empty city".into()));
    }
    Ok(format!("{city}: 7°{unit} in {days} days"))
}

/// Adds two numbers.
#[tool(name = "plus", risk = Sensitive, permission = "math")]
fn add(a: f64, b: Option<f64>) -> f64 {
    a + b.unwrap_or(0.0)
}

/// Who is calling.
#[tool]
async fn whoami(ctx: &ToolContext) -> Option<String> {
    ctx.principal.subject.clone()
}

#[derive(Debug)]
struct Boom;

impl From<Boom> for ToolError {
    fn from(_: Boom) -> Self {
        ToolError::failed("boom")
    }
}

/// Always fails with a custom error.
#[tool]
async fn explode(_ctx: ToolContext, _reason: String) -> Result<(), Boom> {
    Err(Boom)
}

/// Search the catalogue.
#[derive(ToolArgs, Debug, PartialEq)]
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
    filter: Option<Filter>,
}

/// A price range.
#[derive(ToolArgs, Debug, PartialEq)]
struct Filter {
    /// Lowest price.
    min: f64,
}

#[test]
fn the_tool_spec_comes_from_the_signature_and_the_doc_comment() {
    let t = weather_tool();
    let s = t.spec();
    assert_eq!(s.name, "weather");
    assert_eq!(
        s.description,
        "Current weather for a city.\n\nReads a weather service."
    );
    assert!(s.read_only && s.idempotent);
    assert_eq!(s.tags, vec!["weather".to_owned()]);
    assert_eq!(s.timeout_ms, Some(2500));
    let schema = &s.input_schema;
    assert_eq!(schema["type"], "object");
    assert_eq!(schema["required"], json!(["city"]));
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(
        schema["properties"]["city"]["description"],
        "City name, e.g. \"Oslo\"."
    );
    assert_eq!(
        schema["properties"]["unit"]["description"], "\"c\" or \"f\". Celsius unless asked.",
        "continuation lines join the entry"
    );
    assert_eq!(schema["properties"]["unit"]["default"], "c");
    assert_eq!(schema["properties"]["days"]["type"], "integer");
    assert!(schema["properties"]["days"].get("default").is_none());

    let add = add_tool();
    let s = add.spec();
    assert_eq!((s.name.as_str(), s.risk), ("plus", Risk::Sensitive));
    assert_eq!(s.permissions, vec!["math".to_owned()]);
    assert_eq!(s.input_schema["required"], json!(["a"]));
}

#[tokio::test]
async fn calls_deserialise_fill_defaults_and_map_errors() {
    let ctx = ToolContext::default();
    let out = weather_tool()
        .call(&ctx, json!({"city": "Oslo"}))
        .await
        .unwrap();
    assert_eq!(out.value, "Oslo: 7°c in 0 days");
    let out = weather_tool()
        .call(&ctx, json!({"city": "Bergen", "unit": "f", "days": 2}))
        .await
        .unwrap();
    assert_eq!(out.value, "Bergen: 7°f in 2 days");

    let err = weather_tool().call(&ctx, json!({})).await.unwrap_err();
    assert!(
        matches!(&err, ToolError::InvalidInput(m) if m.contains("city")),
        "{err}"
    );
    let err = weather_tool()
        .call(&ctx, json!({"city": "Oslo", "cty": 1}))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, ToolError::InvalidInput(m) if m.contains("unknown argument `cty`") && m.contains("`city`")),
        "{err}"
    );
    let err = weather_tool()
        .call(&ctx, json!({"city": "Oslo", "days": "two"}))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, ToolError::InvalidInput(m) if m.contains("argument `days`")),
        "{err}"
    );
    assert!(matches!(
        weather_tool().call(&ctx, json!({"city": ""})).await,
        Err(ToolError::InvalidInput(_))
    ));

    assert_eq!(
        add_tool()
            .call(&ctx, json!({"a": 1.5, "b": 2}))
            .await
            .unwrap()
            .value,
        3.5
    );
    assert_eq!(
        add_tool().call(&ctx, json!({"a": 1})).await.unwrap().value,
        1.0
    );
    assert_eq!(
        explode_tool()
            .call(&ctx, json!({"reason": "x"}))
            .await
            .unwrap_err(),
        ToolError::failed("boom")
    );
    // the function itself is still there
    assert_eq!(add(1.0, None), 1.0);
}

#[tokio::test]
async fn a_context_parameter_receives_the_call_context() {
    let t = whoami_tool();
    assert_eq!(t.spec().input_schema["properties"], json!({}));
    let ctx =
        ToolContext::new("c1").with_principal(ruxiq_tools::Principal::anonymous().subject("ann"));
    assert_eq!(t.call(&ctx, json!({})).await.unwrap().value, "ann");
}

#[tokio::test]
async fn generated_tools_are_builders_and_register_like_any_tool() {
    let registry = ruxiq_tools::ToolRegistry::new();
    registry
        .register(std::sync::Arc::new(
            weather_tool()
                .timeout(Duration::from_secs(1))
                .version("2.0.0"),
        ))
        .unwrap();
    assert_eq!(registry.spec("weather").unwrap().version, "2.0.0");
}

#[test]
fn derived_args_deserialise_and_describe_themselves() {
    let schema = ruxiq_tools::schema_of::<Search>();
    assert_eq!(schema["description"], "Search the catalogue.");
    assert_eq!(schema["required"], json!(["query"]));
    assert_eq!(schema["properties"]["limit"]["default"], 5);
    assert_eq!(
        schema["properties"]["order"]["description"],
        "\"asc\" or \"desc\"."
    );
    assert!(schema["properties"].get("sort").is_none());
    assert!(
        schema["properties"]["filter"].is_object(),
        "nested argument types are described too"
    );

    let parsed: Search =
        serde_json::from_value(json!({"query": "tea", "order": "asc", "filter": {"min": 2}}))
            .unwrap();
    assert_eq!(
        parsed,
        Search {
            query: "tea".into(),
            limit: 5,
            category: None,
            sort: Some("asc".into()),
            filter: Some(Filter { min: 2.0 }),
        }
    );
    let err =
        serde_json::from_value::<Search>(json!({"query": "tea", "filter": {"min": 1, "max": 1}}))
            .unwrap_err()
            .to_string();
    assert!(
        err.contains("argument `filter`") && err.contains("unknown argument `max`"),
        "{err}"
    );
    assert!(serde_json::from_value::<Search>(json!("tea")).is_err());
}

#[tokio::test]
async fn derived_args_work_with_fn_tool() {
    let t = ruxiq_tools::FnTool::new("search", "Search.", |a: Search| async move {
        Ok::<_, ToolError>(format!("{} x{}", a.query, a.limit))
    });
    assert_eq!(
        t.call(&ToolContext::default(), json!({"query": "tea", "limit": 2}))
            .await
            .unwrap()
            .value,
        "tea x2"
    );
}

#[test]
fn misuse_is_a_compile_error_with_a_clear_message() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass_*.rs");
    t.compile_fail("tests/ui/fail_*.rs");
}
