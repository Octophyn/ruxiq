//! Suites for custom model providers (feature `models`):
//!
//! * [`llm`] checks a chat model ([`LLM`](ruxiq_models::llm::LLM)) against the contract agents rely on, driven by
//!   the [`LlmCapabilities`] you claim for it;
//! * [`embedding`] checks an [`EmbeddingModel`](ruxiq_models::embedding::EmbeddingModel), with [`EmbeddingOptions`].
//!
//! Real models are not deterministic, so the checks are behavioural (shape, ordering, completeness), never exact
//! text. Failures panic with the scenario named in brackets, e.g. `[stream] exactly one chunk is marked done`.

mod embedding;
mod llm;

pub use embedding::{EmbeddingOptions, embedding};
pub use llm::{LlmCapabilities, llm};

use serde_json::Value;

/// A structural JSON Schema check, enough for the small schemas the suites themselves send: `type`, `properties`,
/// `required`, `additionalProperties: false`, `enum` and `items`. Returns the first problem found.
fn conforms(value: &Value, schema: &Value, at: &str) -> Result<(), String> {
    if let Some(ty) = schema.get("type") {
        let types: Vec<&str> = match ty {
            Value::String(s) => vec![s.as_str()],
            Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
            _ => vec![],
        };
        if !types.is_empty() && !types.iter().any(|t| has_type(value, t)) {
            return Err(format!(
                "{at}: expected {}, got {value}",
                types.join(" or ")
            ));
        }
    }
    if let Some(allowed) = schema.get("enum").and_then(Value::as_array)
        && !allowed.contains(value)
    {
        return Err(format!("{at}: {value} is not one of {allowed:?}"));
    }
    if let Value::Object(obj) = value {
        let props = schema.get("properties").and_then(Value::as_object);
        for key in schema
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            if !obj.contains_key(key) {
                return Err(format!("{at}: missing required field `{key}`"));
            }
        }
        for (key, v) in obj {
            match props.and_then(|p| p.get(key)) {
                Some(sub) => conforms(v, sub, &format!("{at}/{key}"))?,
                None if schema.get("additionalProperties") == Some(&Value::Bool(false)) => {
                    return Err(format!("{at}: unexpected field `{key}`"));
                }
                None => {}
            }
        }
    }
    if let (Value::Array(items), Some(sub)) = (value, schema.get("items")) {
        for (i, v) in items.iter().enumerate() {
            conforms(v, sub, &format!("{at}/{i}"))?;
        }
    }
    Ok(())
}

fn has_type(value: &Value, ty: &str) -> bool {
    match ty {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "number" => value.is_number(),
        "integer" => value.is_i64() || value.is_u64(),
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::conforms;
    use serde_json::json;

    #[test]
    fn the_structural_schema_check() {
        let s = json!({"type": "object", "properties": {"city": {"type": "string"}, "n": {"type": "integer"}},
                       "required": ["city"], "additionalProperties": false});
        assert!(conforms(&json!({"city": "Paris", "n": 2}), &s, "").is_ok());
        assert!(conforms(&json!({"n": 2}), &s, "").is_err());
        assert!(conforms(&json!({"city": 1}), &s, "").is_err());
        assert!(conforms(&json!({"city": "x", "n": 1.5}), &s, "").is_err());
        assert!(conforms(&json!({"city": "x", "other": 1}), &s, "").is_err());
        assert!(conforms(&json!("x"), &s, "").is_err());
    }
}
