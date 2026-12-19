use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Provider-agnostic description of a function the model may call.
///
/// Each provider serializes this into its native format (Ollama / OpenAI
/// function schema, Anthropic `input_schema`, ...).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// The name the model calls it by.
    pub name: String,
    /// What it does.
    pub description: String,
    /// JSON Schema describing the arguments object.
    pub parameters: Value,
}

impl ToolDefinition {
    /// A definition with this argument schema.
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }

    /// Builds a definition whose parameter schema is derived from `P`.
    pub fn from_type<P: JsonSchema>(
        name: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        let schema = serde_json::to_value(schemars::schema_for!(P))
            .unwrap_or_else(|_| serde_json::json!({ "type": "object" }));
        Self::new(name, description, schema)
    }
}

/// A request from the model to invoke a tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolCall {
    /// Provider assigned id; synthesized for providers that do not supply one.
    pub id: String,
    /// The tool's name.
    pub name: String,
    /// The arguments.
    pub arguments: Value,
    /// Opaque data the provider needs back with this call in later requests (for example Gemini's thought
    /// signature), as `{"provider": "<name>", ...}`. Keep it with the call; other providers ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<Value>,
}

impl ToolCall {
    /// A call without provider data.
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: Value) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
            meta: None,
        }
    }

    /// Sets the provider data.
    pub fn with_meta(mut self, meta: Value) -> Self {
        self.meta = Some(meta);
        self
    }

    /// `meta` when it was written by `provider`.
    pub fn meta_for(&self, provider: &str) -> Option<&Value> {
        self.meta
            .as_ref()
            .filter(|m| m.get("provider").and_then(Value::as_str) == Some(provider))
    }
}
