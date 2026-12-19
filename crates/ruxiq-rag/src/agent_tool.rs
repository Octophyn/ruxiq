use async_trait::async_trait;
use ruxiq_tools::{Tool, ToolContext, ToolError, ToolOutput, ToolSpec};
use serde_json::Value;

use crate::error::RagError;
use crate::tool::RetrieverTool;

/// A [`RetrieverTool`] usable by a `ruxiq-agent` agent.
///
/// Read-only, idempotent and safe, so it needs no approval and is retried on
/// transient failures. Bad arguments are reported to the model as invalid input.
pub struct AgentRetrieverTool {
    inner: RetrieverTool,
    spec: ToolSpec,
}

impl AgentRetrieverTool {
    /// Wraps `inner` as an agent tool.
    pub fn new(inner: RetrieverTool) -> Self {
        let def = inner.definition();
        let mut spec = ToolSpec::new(def.name, def.description, def.parameters);
        spec.tags = vec!["retrieval".into(), "knowledge".into()];
        spec.read_only = true;
        spec.idempotent = true;
        Self { inner, spec }
    }

    /// Adjust the spec, e.g. to require a permission or set a timeout.
    pub fn with_spec(mut self, f: impl FnOnce(&mut ToolSpec)) -> Self {
        f(&mut self.spec);
        self
    }
}

#[async_trait]
impl Tool for AgentRetrieverTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    async fn call(&self, _ctx: &ToolContext, input: Value) -> Result<ToolOutput, ToolError> {
        match self.inner.call(&input).await {
            Ok(text) => Ok(ToolOutput::text(text)),
            Err(RagError::InvalidInput(m)) => Err(ToolError::InvalidInput(m)),
            Err(e) => Err(ToolError::transient(e.to_string())),
        }
    }
}
