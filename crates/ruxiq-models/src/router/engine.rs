use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use serde_json::Value;

use super::{RoutingPolicy, RoutingStrategy};
use crate::error::ModelError;
use crate::llm::LLM;
use crate::prompt::Prompt;
use crate::response::{ChatResponse, ChatStream};

/// A registered provider plus the price used by [`RoutingStrategy::CostBased`].
pub struct Route {
    /// The model.
    pub llm: Arc<dyn LLM>,
    /// Price per 1000 tokens.
    pub cost_per_1k_tokens: f64,
}

/// An [`LLM`] that dispatches to several underlying models.
pub struct Router {
    routes: Vec<Route>,
    strategy: RoutingStrategy,
    policy: RoutingPolicy,
    cursor: AtomicUsize,
}

impl Router {
    /// A router with no routes yet.
    pub fn new(strategy: RoutingStrategy) -> Self {
        Self {
            routes: vec![],
            strategy,
            policy: RoutingPolicy::default(),
            cursor: AtomicUsize::new(0),
        }
    }

    /// Sets the fallback and health policy.
    pub fn policy(mut self, policy: RoutingPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Adds a route with no cost information (cost 0).
    pub fn route(self, llm: impl LLM + 'static) -> Self {
        self.priced_route(llm, 0.0)
    }

    /// Adds a route with its price per 1000 tokens.
    pub fn priced_route(mut self, llm: impl LLM + 'static, cost_per_1k_tokens: f64) -> Self {
        self.routes.push(Route {
            llm: Arc::new(llm),
            cost_per_1k_tokens,
        });
        self
    }

    /// Indices of the routes to try, in order, for the next request.
    fn order(&self) -> Vec<usize> {
        let n = self.routes.len();
        let mut order: Vec<usize> = match self.strategy {
            RoutingStrategy::RoundRobin => {
                let start = self.cursor.fetch_add(1, Ordering::Relaxed) % n.max(1);
                (0..n).map(|i| (start + i) % n).collect()
            }
            RoutingStrategy::Fallback => (0..n).collect(),
            RoutingStrategy::CostBased => {
                let mut idx: Vec<usize> = (0..n).collect();
                idx.sort_by(|&a, &b| {
                    self.routes[a]
                        .cost_per_1k_tokens
                        .total_cmp(&self.routes[b].cost_per_1k_tokens)
                });
                idx
            }
        };
        if let Some(max) = self.policy.max_attempts {
            order.truncate(max.max(1));
        }
        order
    }

    /// Tries routes in order, returning the first success or an aggregate error.
    async fn dispatch<T, F>(&self, mut call: F) -> Result<T, ModelError>
    where
        F: for<'a> FnMut(
            &'a Arc<dyn LLM>,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<T, ModelError>> + Send + 'a>,
        >,
    {
        if self.routes.is_empty() {
            return Err(ModelError::Config("router has no routes".into()));
        }
        let mut failures = Vec::new();
        for idx in self.order() {
            let llm = &self.routes[idx].llm;
            match call(llm).await {
                Ok(v) => return Ok(v),
                Err(e) if !self.policy.fallback_on_error => return Err(e),
                Err(e) => failures.push(format!("{}/{}: {e}", llm.provider(), llm.model())),
            }
        }
        Err(ModelError::Routing(failures.join("; ")))
    }
}

#[async_trait]
impl LLM for Router {
    fn provider(&self) -> &str {
        "router"
    }

    fn model(&self) -> &str {
        "router"
    }

    async fn run(&self, prompt: Prompt) -> Result<ChatResponse, ModelError> {
        self.dispatch(|llm| {
            let prompt = prompt.clone();
            Box::pin(async move { llm.run(prompt).await })
        })
        .await
    }

    /// Falls back only while opening the stream; errors mid-stream are surfaced as-is.
    async fn stream(&self, prompt: Prompt) -> Result<ChatStream, ModelError> {
        self.dispatch(|llm| {
            let prompt = prompt.clone();
            Box::pin(async move { llm.stream(prompt).await })
        })
        .await
    }

    async fn run_json(&self, prompt: Prompt, schema: Value) -> Result<ChatResponse, ModelError> {
        self.dispatch(|llm| {
            let (prompt, schema) = (prompt.clone(), schema.clone());
            Box::pin(async move { llm.run_json(prompt, schema).await })
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt::PromptConfig;
    use std::sync::atomic::AtomicUsize;

    struct Mock {
        name: &'static str,
        fail: bool,
        calls: Arc<AtomicUsize>,
    }

    impl Mock {
        fn new(name: &'static str, fail: bool) -> (Self, Arc<AtomicUsize>) {
            let calls = Arc::new(AtomicUsize::new(0));
            (
                Self {
                    name,
                    fail,
                    calls: calls.clone(),
                },
                calls,
            )
        }
    }

    #[async_trait]
    impl LLM for Mock {
        fn provider(&self) -> &str {
            "mock"
        }
        fn model(&self) -> &str {
            self.name
        }
        async fn run(&self, _: Prompt) -> Result<ChatResponse, ModelError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                Err(ModelError::Network(format!("{} down", self.name)))
            } else {
                Ok(ChatResponse {
                    text: self.name.into(),
                    model: self.name.into(),
                    ..Default::default()
                })
            }
        }
        async fn stream(&self, _: Prompt) -> Result<ChatStream, ModelError> {
            Err(ModelError::Unsupported("mock".into()))
        }
        async fn run_json(&self, p: Prompt, _: Value) -> Result<ChatResponse, ModelError> {
            self.run(p).await
        }
    }

    fn prompt() -> Prompt {
        Prompt::new("hi", PromptConfig::default())
    }

    #[tokio::test]
    async fn fallback_skips_failing_route() {
        let (a, a_calls) = Mock::new("a", true);
        let (b, _) = Mock::new("b", false);
        let router = Router::new(RoutingStrategy::Fallback).route(a).route(b);
        let out = router.run(prompt()).await.unwrap();
        assert_eq!(out.model, "b");
        assert_eq!(a_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn round_robin_rotates_start() {
        let (a, a_calls) = Mock::new("a", false);
        let (b, b_calls) = Mock::new("b", false);
        let router = Router::new(RoutingStrategy::RoundRobin).route(a).route(b);
        for _ in 0..4 {
            router.run(prompt()).await.unwrap();
        }
        assert_eq!(a_calls.load(Ordering::SeqCst), 2);
        assert_eq!(b_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn cost_based_prefers_cheapest() {
        let (pricey, _) = Mock::new("pricey", false);
        let (cheap, _) = Mock::new("cheap", false);
        let router = Router::new(RoutingStrategy::CostBased)
            .priced_route(pricey, 10.0)
            .priced_route(cheap, 0.1);
        assert_eq!(router.run(prompt()).await.unwrap().model, "cheap");
    }

    #[tokio::test]
    async fn no_fallback_returns_first_error() {
        let (a, _) = Mock::new("a", true);
        let (b, b_calls) = Mock::new("b", false);
        let router = Router::new(RoutingStrategy::Fallback)
            .policy(RoutingPolicy {
                fallback_on_error: false,
                max_attempts: None,
            })
            .route(a)
            .route(b);
        assert!(matches!(
            router.run(prompt()).await,
            Err(ModelError::Network(_))
        ));
        assert_eq!(b_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn max_attempts_limits_routes_and_reports_all_failures() {
        let (a, _) = Mock::new("a", true);
        let (b, _) = Mock::new("b", true);
        let (c, c_calls) = Mock::new("c", false);
        let router = Router::new(RoutingStrategy::Fallback)
            .policy(RoutingPolicy {
                fallback_on_error: true,
                max_attempts: Some(2),
            })
            .route(a)
            .route(b)
            .route(c);
        let err = router.run(prompt()).await.unwrap_err();
        assert!(
            matches!(&err, ModelError::Routing(m) if m.contains("a down") && m.contains("b down"))
        );
        assert_eq!(c_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn empty_router_is_a_config_error() {
        let router = Router::new(RoutingStrategy::Fallback);
        assert!(matches!(
            router.run(prompt()).await,
            Err(ModelError::Config(_))
        ));
    }
}
