//! The model suites run against testkit's own doubles, and catch broken implementations.
#![cfg(feature = "models")]

use async_trait::async_trait;
use ruxiq_models::embedding::EmbeddingModel;
use ruxiq_models::error::ModelError;
use ruxiq_testkit::conformance::{EmbeddingOptions, LlmCapabilities, embedding, llm};
use ruxiq_testkit::{HashEmbedder, Reply, ScriptedLlm};
use serde_json::json;

/// The replies the suite's fixed call order needs (see `conformance::llm`).
fn full_script() -> ScriptedLlm {
    ScriptedLlm::new(vec![
        Reply::text("Hello there, nice to meet you."),
        Reply::text("Hello there, nice to meet you."),
        Reply::call("get_weather", json!({"city": "Paris"})),
        Reply::text("It is sunny and 21°C in Paris."),
        Reply::call("get_weather", json!({"city": "Paris"})),
        Reply::text(r#"{"city": "Paris", "country": "France"}"#),
    ])
}

#[tokio::test]
async fn scripted_llm_conforms_with_every_capability() {
    let model = full_script();
    llm(&model, LlmCapabilities::all().deterministic(true)).await;
    assert_eq!(model.remaining(), 0, "the suite made every documented call");
}

#[tokio::test]
async fn text_only_claims_make_a_single_call() {
    let model = ScriptedLlm::new(vec![Reply::text("hi")]);
    llm(&model, LlmCapabilities::text_only()).await;
    assert_eq!(model.calls(), 1);
}

#[tokio::test]
#[should_panic(expected = "[tools] only offered tools are called")]
async fn calling_a_tool_that_was_not_offered_fails() {
    let model = ScriptedLlm::new(vec![
        Reply::text("hi"),
        Reply::call("delete_everything", json!({})),
    ]);
    llm(&model, LlmCapabilities::text_only().tools(true)).await;
}

#[tokio::test]
#[should_panic(expected = "[tools] arguments match the tool's schema")]
async fn tool_arguments_off_schema_fail() {
    let model = ScriptedLlm::new(vec![
        Reply::text("hi"),
        Reply::call("get_weather", json!({"town": "Paris"})),
    ]);
    llm(&model, LlmCapabilities::text_only().tools(true)).await;
}

#[tokio::test]
#[should_panic(expected = "[json] the document matches the schema")]
async fn json_off_schema_fails() {
    let model = ScriptedLlm::new(vec![Reply::text("hi"), Reply::text(r#"{"city": "Paris"}"#)]);
    llm(&model, LlmCapabilities::text_only().json(true)).await;
}

#[tokio::test]
#[should_panic(expected = "[run] token usage is reported")]
async fn claimed_usage_must_be_reported() {
    let model = ScriptedLlm::new(vec![Reply::text("hi").with_usage(0, 0)]);
    llm(&model, LlmCapabilities::text_only().usage(true)).await;
}

#[tokio::test]
async fn hash_embedder_conforms() {
    embedding(
        &HashEmbedder::default(),
        EmbeddingOptions::new().expect_semantic(true),
    )
    .await;
    embedding(&HashEmbedder::new(3), EmbeddingOptions::new()).await;
}

/// Returns a batch in reverse order.
struct Reversed(HashEmbedder);

#[async_trait]
impl EmbeddingModel for Reversed {
    fn model(&self) -> &str {
        "reversed"
    }

    async fn batch_embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, ModelError> {
        let mut v = self.0.batch_embed(texts).await?;
        if v.len() > 1 {
            v.reverse();
        }
        Ok(v)
    }
}

#[tokio::test]
#[should_panic(expected = "(in input order)")]
async fn batch_order_is_checked() {
    embedding(&Reversed(HashEmbedder::default()), EmbeddingOptions::new()).await;
}
