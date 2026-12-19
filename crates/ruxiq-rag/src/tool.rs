use std::sync::Arc;

use ruxiq_models::tool::ToolDefinition;
use serde_json::{Value, json};

use crate::context::{Context, ContextBuilder};
use crate::error::{RagError, Result};
use crate::filter::Filter;
use crate::retrieve::{Query, Retriever};

/// Exposes a [`Retriever`] to a model as a callable tool.
///
/// Hand [`definition`](Self::definition) to the model through `Prompt::with_tools`
/// and route the model's `ToolCall::arguments` to [`call`](Self::call). The
/// returned text carries `[n]` citation markers the model can reference.
pub struct RetrieverTool {
    retriever: Arc<dyn Retriever>,
    context: ContextBuilder,
    name: String,
    description: String,
    default_top_k: usize,
    max_top_k: usize,
    base_filter: Option<Filter>,
}

impl RetrieverTool {
    /// A tool called `name` that searches `retriever` and builds its answer with `context`; 5 hits by default, at most 20.
    pub fn new(
        retriever: Arc<dyn Retriever>,
        context: ContextBuilder,
        name: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        Self {
            retriever,
            context,
            name: name.into(),
            description: description.into(),
            default_top_k: 5,
            max_top_k: 20,
            base_filter: None,
        }
    }

    /// Hits when the model asks for no number.
    pub fn default_top_k(mut self, k: usize) -> Self {
        self.default_top_k = k.max(1);
        self
    }

    /// Upper bound on `top_k` the model may request.
    pub fn max_top_k(mut self, k: usize) -> Self {
        self.max_top_k = k.max(1);
        self
    }

    /// Filter always applied to searches, e.g. to scope the tool to one tenant.
    /// The model cannot override or remove it.
    pub fn scoped_to(mut self, filter: Filter) -> Self {
        self.base_filter = Some(filter);
        self
    }

    /// Wraps this retriever as a [`ruxiq_tools::Tool`] an agent can call.
    #[cfg(feature = "agent-tool")]
    pub fn into_agent_tool(self) -> crate::AgentRetrieverTool {
        crate::AgentRetrieverTool::new(self)
    }

    /// The tool's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The definition to give the model.
    pub fn definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            self.name.clone(),
            self.description.clone(),
            json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to look for, phrased as a search query."
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": self.max_top_k,
                        "description": "Number of passages to return."
                    }
                },
                "required": ["query"]
            }),
        )
    }

    /// Runs a search from model supplied arguments and returns structured context.
    pub async fn search(&self, arguments: &Value) -> Result<Context> {
        let text = arguments
            .get("query")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|q| !q.is_empty())
            .ok_or_else(|| RagError::InvalidInput("`query` must be a non-empty string".into()))?;
        let top_k = arguments
            .get("top_k")
            .and_then(Value::as_u64)
            .map(|k| (k as usize).clamp(1, self.max_top_k))
            .unwrap_or(self.default_top_k);

        let mut query = Query::new(text).top_k(top_k);
        if let Some(filter) = &self.base_filter {
            query = query.filter(filter.clone());
        }
        let hits = self.retriever.retrieve(&query).await?;
        Ok(self.context.build(hits))
    }

    /// Like [`search`](Self::search) but returns the text to feed back to the model.
    pub async fn call(&self, arguments: &Value) -> Result<String> {
        let context = self.search(arguments).await?;
        Ok(if context.is_empty() {
            "No relevant passages found.".to_owned()
        } else {
            context.text
        })
    }
}
