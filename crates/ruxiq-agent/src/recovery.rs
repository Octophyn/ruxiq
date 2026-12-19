//! Telling kinds of tool failure apart and doing the sensible thing about each.
//!
//! The registry already retries idempotent tools on transient errors. This layer handles what retrying
//! cannot: expired credentials, malformed arguments, a tool that is down, a limit that needs waiting out,
//! and failures that need a person.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_tools::{Principal, ToolContext, ToolError, ToolOutput, ToolRun};
use serde::Serialize;
use serde_json::Value;

use crate::agent::{Agent, emit};
use crate::event::AgentEvent;
use crate::patterns::extract_json;

/// What kind of failure it was, and so what can be done about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FailureClass {
    /// May work if tried again.
    Transient,
    /// Took too long.
    Timeout,
    /// A limit that clears with time.
    RateLimited,
    /// Credentials missing, expired or refused.
    Auth,
    /// The arguments are wrong; the tool never ran.
    InvalidInput,
    /// The tool is off, tripped or gone.
    Unavailable,
    /// Trying again will not help.
    Permanent,
    /// The call was cancelled.
    Cancelled,
}

/// Classifies a tool error.
pub fn classify(e: &ToolError) -> FailureClass {
    match e {
        ToolError::InvalidInput(_) => FailureClass::InvalidInput,
        ToolError::Timeout(_) => FailureClass::Timeout,
        ToolError::Cancelled => FailureClass::Cancelled,
        ToolError::RateLimited { .. } => FailureClass::RateLimited,
        ToolError::CircuitOpen { .. } | ToolError::Disabled(_) | ToolError::NotFound(_) => {
            FailureClass::Unavailable
        }
        ToolError::Failed { message, retryable } => {
            let m = message.to_lowercase();
            if [
                "401",
                "403",
                "unauthorized",
                "unauthorised",
                "forbidden",
                "token expired",
                "expired token",
                "invalid token",
                "authentication",
            ]
            .iter()
            .any(|k| m.contains(k))
            {
                FailureClass::Auth
            } else if *retryable {
                FailureClass::Transient
            } else {
                FailureClass::Permanent
            }
        }
        _ => FailureClass::Permanent,
    }
}

/// Renews credentials for a tool. Return whether it did, so the call should be tried again.
#[async_trait]
pub trait AuthRefresher: Send + Sync {
    /// Tries to renew `principal`'s credentials for `tool`.
    async fn refresh(&self, tool: &str, principal: &Principal) -> bool;
}

/// A failure nothing automatic could fix.
#[derive(Debug, Clone)]
pub struct EscalationInfo {
    /// The tool.
    pub tool: String,
    /// The arguments.
    pub arguments: Value,
    /// The last error.
    pub error: String,
    /// What kind of failure it was.
    pub class: FailureClass,
    /// What was tried first (`"refreshed credentials"`, `"tried alternate fetch2"`, ...).
    pub attempted: Vec<String>,
    /// Who the call was for.
    pub principal: Principal,
}

/// What a person or policy decides about an unrecoverable failure.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Escalation {
    /// Report the failure to the model, which decides what to do.
    Continue,
    /// Stop the whole run.
    Abort(String),
    /// Use this as the tool's result instead (a person did it by hand, or knows the answer).
    Substitute(String),
}

/// Decides what happens to a tool failure that recovery could not fix, for the classes the policy escalates.
/// Called inline during the run: it may wait for a person, and the tool call waits with it.
#[async_trait]
pub trait Escalator: Send + Sync {
    /// Decides what happens.
    async fn escalate(&self, info: EscalationInfo) -> Escalation;
}

/// How an agent reacts to failing tool calls.
#[derive(Clone)]
pub struct RecoveryPolicy {
    pub(crate) alternates: HashMap<String, Vec<String>>,
    pub(crate) refresher: Option<Arc<dyn AuthRefresher>>,
    pub(crate) escalator: Option<Arc<dyn Escalator>>,
    pub(crate) escalate_on: Vec<FailureClass>,
    pub(crate) repair_arguments: bool,
    pub(crate) max_rate_limit_wait: Duration,
}

impl Default for RecoveryPolicy {
    fn default() -> Self {
        Self {
            alternates: HashMap::new(),
            refresher: None,
            escalator: None,
            escalate_on: vec![
                FailureClass::Permanent,
                FailureClass::Auth,
                FailureClass::Unavailable,
            ],
            repair_arguments: false,
            max_rate_limit_wait: Duration::from_secs(2),
        }
    }
}

impl RecoveryPolicy {
    /// The default policy.
    pub fn new() -> Self {
        Self::default()
    }

    /// If `tool` is unavailable, try these in order with the same arguments (they must accept them).
    pub fn alternate(
        mut self,
        tool: impl Into<String>,
        alternates: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.alternates
            .entry(tool.into())
            .or_default()
            .extend(alternates.into_iter().map(Into::into));
        self
    }

    /// On an authentication failure, ask this to renew credentials and retry once.
    pub fn refresh_auth(mut self, r: Arc<dyn AuthRefresher>) -> Self {
        self.refresher = Some(r);
        self
    }

    /// When the arguments are rejected, ask the model once to correct them against the tool's schema and retry
    /// without spending an agent step.
    pub fn repair_arguments(mut self) -> Self {
        self.repair_arguments = true;
        self
    }

    /// Wait out a rate limit up to this long and retry once (default 2 seconds).
    pub fn max_rate_limit_wait(mut self, d: Duration) -> Self {
        self.max_rate_limit_wait = d;
        self
    }

    /// Who decides what to do about failures that automatic recovery could not fix.
    pub fn escalate_to(mut self, e: Arc<dyn Escalator>) -> Self {
        self.escalator = Some(e);
        self
    }

    /// Which classes of unrecovered failure are escalated (default: permanent, auth, unavailable).
    pub fn escalate_on(mut self, classes: impl IntoIterator<Item = FailureClass>) -> Self {
        self.escalate_on = classes.into_iter().collect();
        self
    }
}

impl Agent {
    /// Runs a tool call, applying the recovery policy if there is one.
    pub(crate) async fn execute_with_recovery(
        &self,
        name: &str,
        arguments: Value,
        ctx: &ToolContext,
        step: usize,
        sink: &crate::agent::Sink,
        abort: &Mutex<Option<String>>,
    ) -> Result<ToolRun, ToolError> {
        let Some(policy) = self.recovery.clone() else {
            return self.tools.execute(name, arguments, ctx).await;
        };
        let mut result = self.tools.execute(name, arguments.clone(), ctx).await;
        let mut attempted: Vec<String> = vec![];
        let note = |attempted: &mut Vec<String>, class: FailureClass, action: String| {
            emit(
                sink,
                AgentEvent::Recovery {
                    step,
                    call_id: ctx.call_id.clone(),
                    tool: name.to_string(),
                    class,
                    action: action.clone(),
                },
            );
            attempted.push(action);
        };

        if let Err(e) = &result {
            let class = classify(e);
            match (class, e) {
                (FailureClass::RateLimited, ToolError::RateLimited { retry_after })
                    if *retry_after <= policy.max_rate_limit_wait =>
                {
                    note(
                        &mut attempted,
                        class,
                        format!("waited {:?} for the rate limit", retry_after),
                    );
                    tokio::select! {
                        biased;
                        _ = ctx.cancel.cancelled() => return Err(ToolError::Cancelled),
                        _ = tokio::time::sleep(*retry_after) => {}
                    }
                    result = self.tools.execute(name, arguments.clone(), ctx).await;
                }
                (FailureClass::Auth, _) => {
                    if let Some(r) = &policy.refresher
                        && r.refresh(name, &ctx.principal).await
                    {
                        note(&mut attempted, class, "refreshed credentials".into());
                        result = self.tools.execute(name, arguments.clone(), ctx).await;
                    }
                }
                (FailureClass::InvalidInput, _) if policy.repair_arguments => {
                    let reason = e.to_string();
                    if let Some(fixed) = self.repair_arguments(name, &arguments, &reason, ctx).await
                    {
                        note(&mut attempted, class, "corrected the arguments".into());
                        result = self.tools.execute(name, fixed, ctx).await;
                    }
                }
                (FailureClass::Unavailable, _) => {
                    for alt in policy.alternates.get(name).into_iter().flatten() {
                        if self.tools.spec(alt).is_none() || !self.tools.is_enabled(alt) {
                            continue;
                        }
                        note(
                            &mut attempted,
                            class,
                            format!("tried the alternate `{alt}`"),
                        );
                        if let Ok(mut run) = self.tools.execute(alt, arguments.clone(), ctx).await {
                            run.text = format!(
                                "{}\n(Note: `{name}` was unavailable, so `{alt}` answered instead.)",
                                run.text
                            );
                            result = Ok(run);
                            break;
                        }
                    }
                }
                _ => {}
            }
        }

        let Err(e) = &result else { return result };
        let class = classify(e);
        if let Some(escalator) = &policy.escalator
            && policy.escalate_on.contains(&class)
        {
            let info = EscalationInfo {
                tool: name.to_string(),
                arguments,
                error: e.to_string(),
                class,
                attempted: attempted.clone(),
                principal: ctx.principal.clone(),
            };
            note(&mut attempted, class, "escalated".into());
            match escalator.escalate(info).await {
                Escalation::Continue => {}
                Escalation::Abort(reason) => {
                    *abort.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some(format!("stopped by escalation: {reason}"));
                    return Err(ToolError::failed(format!("the run was stopped: {reason}")));
                }
                Escalation::Substitute(text) => {
                    return Ok(ToolRun {
                        output: ToolOutput::text(text.clone()),
                        text,
                        truncated: false,
                        attempts: 1,
                        elapsed: Duration::ZERO,
                        cost: 0.0,
                    });
                }
            }
        }
        result
    }

    /// Asks the model to fix arguments the tool rejected. `None` if it cannot or the answer is not JSON.
    async fn repair_arguments(
        &self,
        tool: &str,
        bad: &Value,
        error: &str,
        ctx: &ToolContext,
    ) -> Option<Value> {
        let spec = self.tools.spec(tool)?;
        let (reply, used) = self
            .complete(
                "You repair tool arguments. Reply with only the corrected JSON object, no commentary.",
                format!("Tool: {}\nSchema: {}\nArguments that were rejected: {}\nError: {}\n\nReturn arguments that satisfy the schema, changing as little as possible.", spec.name, spec.input_schema, bad, error),
            )
            .await
            .ok()?;
        // counted with the call, like anything else a tool run spends for the agent
        ctx.spend.record(used, 0.0);
        let fixed: Value = serde_json::from_str(extract_json(&reply)).ok()?;
        (fixed.is_object() && &fixed != bad).then_some(fixed)
    }
}
