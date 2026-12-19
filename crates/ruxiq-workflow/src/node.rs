use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use ruxiq_agent::{Agent, RunOptions, RunStatus};
use ruxiq_tools::{RetryPolicy, ToolContext, ToolRegistry};
use serde_json::{Value, json};

use crate::state::Ctx;

pub(crate) type StepFn =
    Arc<dyn Fn(Ctx) -> BoxFuture<'static, Result<Value, String>> + Send + Sync>;
pub(crate) type ItemFn =
    Arc<dyn Fn(Ctx, Value) -> BoxFuture<'static, Result<Value, String>> + Send + Sync>;
pub(crate) type ItemsFn = Arc<dyn Fn(&Ctx) -> Result<Vec<Value>, String> + Send + Sync>;
pub(crate) type LoopFn = Arc<
    dyn Fn(Ctx, usize, Option<Value>) -> BoxFuture<'static, Result<LoopStep, String>> + Send + Sync,
>;
pub(crate) type CondFn = Arc<dyn Fn(&Ctx) -> bool + Send + Sync>;
pub(crate) type CompensateFn =
    Arc<dyn Fn(Ctx, Value) -> BoxFuture<'static, Result<(), String>> + Send + Sync>;

/// One round of a loop.
pub enum LoopStep {
    /// Go round again, carrying this value.
    Continue(Value),
    /// Stop, with this as the node's output.
    Done(Value),
}

/// When a node runs, given how its dependencies ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TriggerRule {
    /// Every dependency succeeded; if any was skipped or failed, this node is skipped.
    #[default]
    AllSuccess,
    /// At least one dependency succeeded (use after a conditional split to rejoin).
    AnySuccess,
    /// Every dependency has finished, however it ended (cleanup and reporting steps).
    AllDone,
}

pub(crate) enum Kind {
    Task(StepFn),
    Map {
        items: ItemsFn,
        body: ItemFn,
        concurrency: usize,
    },
    Loop {
        max_iterations: usize,
        body: LoopFn,
    },
    Approval(Arc<dyn Fn(&Ctx) -> String + Send + Sync>),
}

/// A step of a workflow.
pub struct Node {
    pub(crate) id: String,
    pub(crate) deps: Vec<String>,
    pub(crate) kind: Kind,
    pub(crate) when: Option<CondFn>,
    pub(crate) trigger: TriggerRule,
    pub(crate) retry: RetryPolicy,
    pub(crate) timeout: Option<Duration>,
    pub(crate) compensate: Option<CompensateFn>,
    pub(crate) allow_failure: bool,
}

impl Node {
    fn with(id: impl Into<String>, kind: Kind) -> Self {
        Self {
            id: id.into(),
            deps: vec![],
            kind,
            when: None,
            trigger: TriggerRule::default(),
            retry: RetryPolicy::none(),
            timeout: None,
            compensate: None,
            allow_failure: false,
        }
    }

    /// Runs an async function. It reads earlier results from the [`Ctx`].
    pub fn task<F, Fut>(id: impl Into<String>, f: F) -> Self
    where
        F: Fn(Ctx) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<Value, String>> + Send + 'static,
    {
        Self::with(id, Kind::Task(Arc::new(move |c| Box::pin(f(c)))))
    }

    /// Runs the body once per item (fan-out) and gathers the results in order (fan-in).
    /// Retry and timeout apply to each item.
    pub fn map<I, F, Fut>(id: impl Into<String>, items: I, body: F) -> Self
    where
        I: Fn(&Ctx) -> Result<Vec<Value>, String> + Send + Sync + 'static,
        F: Fn(Ctx, Value) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<Value, String>> + Send + 'static,
    {
        Self::with(
            id,
            Kind::Map {
                items: Arc::new(items),
                body: Arc::new(move |c, v| Box::pin(body(c, v))),
                concurrency: 4,
            },
        )
    }

    /// Items processed at once by a [`map`](Self::map) node.
    pub fn concurrency(mut self, n: usize) -> Self {
        if let Kind::Map { concurrency, .. } = &mut self.kind {
            *concurrency = n.max(1);
        }
        self
    }

    /// Repeats until the body says it is done, at most `max_iterations` times.
    pub fn loop_until<F, Fut>(id: impl Into<String>, max_iterations: usize, body: F) -> Self
    where
        F: Fn(Ctx, usize, Option<Value>) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<LoopStep, String>> + Send + 'static,
    {
        Self::with(
            id,
            Kind::Loop {
                max_iterations: max_iterations.max(1),
                body: Arc::new(move |c, i, p| Box::pin(body(c, i, p))),
            },
        )
    }

    /// Pauses the workflow until a person approves. The output is `{"approved": true, "note": ...}`.
    pub fn approval(
        id: impl Into<String>,
        prompt: impl Fn(&Ctx) -> String + Send + Sync + 'static,
    ) -> Self {
        Self::with(id, Kind::Approval(Arc::new(prompt)))
    }

    /// Runs an agent. The output is `{"text": ..., "status": ..., "tokens": ...}`; the node fails
    /// unless the agent completed.
    pub fn agent(
        id: impl Into<String>,
        agent: Arc<Agent>,
        input: impl Fn(&Ctx) -> String + Send + Sync + 'static,
    ) -> Self {
        let input = Arc::new(input);
        Self::task(id, move |ctx| {
            let (agent, task) = (agent.clone(), input(&ctx));
            async move {
                let report = agent
                    .run_with(task, RunOptions::default())
                    .await
                    .map_err(|e| e.to_string())?;
                if report.status != RunStatus::Completed {
                    return Err(format!("the agent did not complete: {:?}", report.status));
                }
                Ok(
                    json!({"text": report.output, "status": "completed", "tokens": report.usage.total_tokens}),
                )
            }
        })
    }

    /// Calls a tool from a registry with arguments computed from earlier results.
    pub fn tool(
        id: impl Into<String>,
        registry: ToolRegistry,
        tool: impl Into<String>,
        args: impl Fn(&Ctx) -> Value + Send + Sync + 'static,
    ) -> Self {
        let (tool, args) = (tool.into(), Arc::new(args));
        Self::task(id, move |ctx| {
            let (registry, tool, arguments) = (registry.clone(), tool.clone(), args(&ctx));
            async move {
                let tctx = ToolContext::new(ctx.run_id.clone()).with_cancel(ctx.cancel.clone());
                let run = registry
                    .execute(&tool, arguments, &tctx)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(serde_json::from_str(&run.text).unwrap_or(Value::String(run.text)))
            }
        })
    }

    /// Runs another workflow as one step. The output is the object of that workflow's node outputs.
    /// The child restarts from the beginning if this run is resumed, and cannot contain approvals.
    pub fn subworkflow(
        id: impl Into<String>,
        workflow: Arc<crate::Workflow>,
        inputs: impl Fn(&Ctx) -> Value + Send + Sync + 'static,
    ) -> Self {
        let inputs = Arc::new(inputs);
        Self::task(id, move |ctx| {
            let (wf, input) = (workflow.clone(), inputs(&ctx));
            async move {
                let control = crate::WorkflowControl::from_token(ctx.cancel.clone());
                let state = Box::pin(crate::Engine::new().run_with(&wf, input, control))
                    .await
                    .map_err(|e| e.to_string())?;
                match state.status {
                    crate::WorkflowStatus::Completed => {
                        Ok(Value::Object(state.outputs().into_iter().collect()))
                    }
                    other => Err(format!("the subworkflow `{}` ended {other:?}", wf.name())),
                }
            }
        })
    }

    /// Runs after these nodes.
    pub fn after(mut self, deps: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.deps.extend(deps.into_iter().map(Into::into));
        self
    }

    /// Runs only if the condition holds; otherwise the node is skipped.
    pub fn when(mut self, cond: impl Fn(&Ctx) -> bool + Send + Sync + 'static) -> Self {
        self.when = Some(Arc::new(cond));
        self
    }

    /// When to run given how the dependencies ended (by default, only if all succeeded).
    pub fn trigger(mut self, rule: TriggerRule) -> Self {
        self.trigger = rule;
        self
    }

    /// Retries failures by this policy.
    pub fn retry(mut self, policy: RetryPolicy) -> Self {
        self.retry = policy;
        self
    }

    /// Fails an attempt that takes longer than this.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Undoes this node's effect if the workflow later fails (see [`Workflow::compensate_on_failure`](crate::Workflow::compensate_on_failure)).
    pub fn compensate<F, Fut>(mut self, f: F) -> Self
    where
        F: Fn(Ctx, Value) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<(), String>> + Send + 'static,
    {
        self.compensate = Some(Arc::new(move |c, o| Box::pin(f(c, o))));
        self
    }

    /// A failure here does not fail the workflow; dependents with the default trigger are skipped.
    pub fn allow_failure(mut self) -> Self {
        self.allow_failure = true;
        self
    }
}
