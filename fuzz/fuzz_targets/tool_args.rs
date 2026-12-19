#![no_main]

use std::sync::{Arc, OnceLock};

use libfuzzer_sys::fuzz_target;
use ruxiq_tools::{FnTool, ToolContext, ToolError, ToolRegistry};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Deserialize, JsonSchema)]
#[allow(dead_code)]
struct Args {
    name: String,
    count: u32,
    tags: Vec<String>,
    nested: Option<Nested>,
}

#[derive(Deserialize, JsonSchema)]
#[allow(dead_code)]
struct Nested {
    flag: bool,
    ratio: f64,
}

fn setup() -> &'static (tokio::runtime::Runtime, ToolRegistry) {
    static S: OnceLock<(tokio::runtime::Runtime, ToolRegistry)> = OnceLock::new();
    S.get_or_init(|| {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let registry = ToolRegistry::new();
        registry
            .register(Arc::new(FnTool::new(
                "t",
                "fuzz target",
                |_a: Args| async move { Ok::<_, ToolError>(serde_json::json!("ok")) },
            )))
            .unwrap();
        (rt, registry)
    })
}

// Tool arguments are written by a model and may be adversarial: validation must reject, never panic.
fuzz_target!(|data: &[u8]| {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(data) else {
        return;
    };
    let (rt, registry) = setup();
    let _ = rt.block_on(registry.execute("t", value, &ToolContext::new("fuzz")));
});
