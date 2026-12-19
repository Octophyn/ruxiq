//! Extra context fetched at the start of each user turn, such as recalled memories.

use async_trait::async_trait;
use ruxiq_tools::Principal;

/// Supplies text to add to the system prompt for a turn, based on what the user said.
/// Returning `Ok(None)` adds nothing. Errors are logged and the turn goes ahead without it.
#[async_trait]
pub trait ContextProvider: Send + Sync {
    /// Context for `input`, or `None`.
    async fn provide(
        &self,
        input: &str,
        principal: &Principal,
        run_id: &str,
    ) -> std::result::Result<Option<String>, String>;
}

#[cfg(feature = "memory")]
pub use memory::MemoryContext;

#[cfg(feature = "memory")]
mod memory {
    use std::sync::Arc;

    use async_trait::async_trait;
    use ruxiq_memory::{Caller, MemoryManager, RecallQuery};
    use ruxiq_tools::Principal;

    use super::ContextProvider;

    /// Recalls memories relevant to each user message and offers them to the model.
    /// Acts for the run's principal (subject = user, tenant), so access control applies.
    pub struct MemoryContext {
        manager: Arc<MemoryManager>,
        agent: String,
        limit: usize,
    }

    impl MemoryContext {
        /// Recalls up to 5 memories for `agent` from `manager`.
        pub fn new(manager: Arc<MemoryManager>, agent: impl Into<String>) -> Self {
            Self {
                manager,
                agent: agent.into(),
                limit: 5,
            }
        }

        /// Recalls up to `n` memories.
        pub fn limit(mut self, n: usize) -> Self {
            self.limit = n.max(1);
            self
        }
    }

    #[async_trait]
    impl ContextProvider for MemoryContext {
        async fn provide(
            &self,
            input: &str,
            principal: &Principal,
            run_id: &str,
        ) -> Result<Option<String>, String> {
            let mut caller =
                Caller::new(principal.tenant.clone().unwrap_or_else(|| "default".into()))
                    .agent(self.agent.clone())
                    .session(run_id);
            if let Some(u) = &principal.subject {
                caller = caller.user(u.clone());
            }
            let hits = self
                .manager
                .recall(&caller, RecallQuery::new(input).limit(self.limit))
                .await
                .map_err(|e| e.to_string())?;
            if hits.is_empty() {
                return Ok(None);
            }
            let lines: Vec<String> = hits
                .iter()
                .map(|h| format!("- {}", h.memory.text))
                .collect();
            Ok(Some(format!(
                "Things you remember that may be relevant:\n{}",
                lines.join("\n")
            )))
        }
    }
}
