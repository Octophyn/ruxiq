use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_tools::{Risk, ToolSpec};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// What the policy says about one proposed tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Verdict {
    /// Go ahead.
    Allow,
    /// A person must agree first.
    RequireApproval(String),
    /// Never allowed in this agent.
    Deny(String),
}

/// A call waiting for a decision, as shown to the approver.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApprovalRequest {
    /// The call's id; answer with it.
    pub call_id: String,
    /// The tool.
    pub tool: String,
    /// The arguments the model proposed.
    pub arguments: Value,
    /// Why approval is needed.
    pub reason: String,
    /// The tool's risk.
    pub risk: Risk,
}

/// A person's answer to an approval request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
#[non_exhaustive]
pub enum Decision {
    /// Run the call as proposed.
    Approve,
    /// Run it, but with these arguments instead of the model's. They are validated like any other.
    ApproveWith {
        /// The arguments to use.
        arguments: Value,
    },
    /// Do not run it; the model is told why.
    Deny {
        /// Why.
        reason: String,
    },
}

/// Decides approval requests, e.g. by asking a person in a UI.
#[async_trait]
pub trait Approver: Send + Sync {
    /// Decides one request.
    async fn decide(&self, request: &ApprovalRequest) -> Decision;
}

/// Approves everything. Only for trusted automation and tests.
pub struct AutoApprove;

#[async_trait]
impl Approver for AutoApprove {
    async fn decide(&self, _: &ApprovalRequest) -> Decision {
        Decision::Approve
    }
}

/// Denies everything that needs approval.
pub struct AutoDeny(pub String);

#[async_trait]
impl Approver for AutoDeny {
    async fn decide(&self, _: &ApprovalRequest) -> Decision {
        Decision::Deny {
            reason: self.0.clone(),
        }
    }
}

type ArgPredicate = Arc<dyn Fn(&Value) -> bool + Send + Sync>;

struct Rule {
    /// Exact tool name, or a prefix ending in `*`.
    pattern: String,
    when: Option<ArgPredicate>,
    verdict: Verdict,
}

impl Rule {
    fn matches(&self, tool: &str, args: &Value) -> bool {
        let name_ok = match self.pattern.strip_suffix('*') {
            Some(prefix) => tool.starts_with(prefix),
            None => self.pattern == tool,
        };
        name_ok && self.when.as_ref().is_none_or(|p| p(args))
    }
}

/// Declares which tool calls need a person's approval and which are forbidden.
///
/// Rules are checked in the order added and the first match wins. Calls no
/// rule matches fall back to the tool's declared [`Risk`]: anything at or above
/// `risk_threshold` needs approval (by default only `Dangerous` tools do).
#[derive(Clone)]
pub struct ApprovalPolicy {
    rules: Vec<Arc<Rule>>,
    risk_threshold: Option<Risk>,
}

impl Default for ApprovalPolicy {
    fn default() -> Self {
        Self {
            rules: vec![],
            risk_threshold: Some(Risk::Dangerous),
        }
    }
}

impl ApprovalPolicy {
    /// The default policy: dangerous tools need approval.
    pub fn new() -> Self {
        Self::default()
    }

    /// Never asks, never refuses.
    pub fn allow_all() -> Self {
        Self {
            risk_threshold: None,
            ..Self::default()
        }
    }

    fn with_rule(mut self, rule: Rule) -> Self {
        self.rules.push(Arc::new(rule));
        self
    }

    /// Always ask before calling tools matching `pattern`.
    pub fn require(self, pattern: impl Into<String>) -> Self {
        let pattern = pattern.into();
        let reason = format!("`{pattern}` always needs approval");
        self.with_rule(Rule {
            pattern,
            when: None,
            verdict: Verdict::RequireApproval(reason),
        })
    }

    /// Ask only when the arguments satisfy `when`, e.g. an amount over a limit.
    pub fn require_if(
        self,
        pattern: impl Into<String>,
        reason: impl Into<String>,
        when: impl Fn(&Value) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.with_rule(Rule {
            pattern: pattern.into(),
            when: Some(Arc::new(when)),
            verdict: Verdict::RequireApproval(reason.into()),
        })
    }

    /// Refuse tools matching `pattern` outright.
    pub fn deny(self, pattern: impl Into<String>, reason: impl Into<String>) -> Self {
        self.with_rule(Rule {
            pattern: pattern.into(),
            when: None,
            verdict: Verdict::Deny(reason.into()),
        })
    }

    /// Let matching calls through without asking, even if their risk would require it.
    pub fn allow(self, pattern: impl Into<String>) -> Self {
        self.with_rule(Rule {
            pattern: pattern.into(),
            when: None,
            verdict: Verdict::Allow,
        })
    }

    /// Tools at or above this risk need approval unless a rule says otherwise; `None` turns the fallback off.
    pub fn risk_threshold(mut self, threshold: Option<Risk>) -> Self {
        self.risk_threshold = threshold;
        self
    }

    /// What the policy says about calling `spec` with `args`.
    pub fn evaluate(&self, spec: &ToolSpec, args: &Value) -> Verdict {
        if let Some(rule) = self.rules.iter().find(|r| r.matches(&spec.name, args)) {
            return rule.verdict.clone();
        }
        match self.risk_threshold {
            Some(t) if spec.risk >= t => {
                Verdict::RequireApproval(format!("`{}` is rated {:?} risk", spec.name, spec.risk))
            }
            _ => Verdict::Allow,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec(name: &str, risk: Risk) -> ToolSpec {
        let mut s = ToolSpec::new(name, "d", json!({"type": "object"}));
        s.risk = risk;
        s
    }

    #[test]
    fn risk_decides_when_no_rule_matches() {
        let p = ApprovalPolicy::new();
        assert_eq!(
            p.evaluate(&spec("read", Risk::Safe), &json!({})),
            Verdict::Allow
        );
        assert_eq!(
            p.evaluate(&spec("write", Risk::Sensitive), &json!({})),
            Verdict::Allow,
            "only dangerous tools by default"
        );
        assert!(
            matches!(p.evaluate(&spec("rm", Risk::Dangerous), &json!({})), Verdict::RequireApproval(r) if r.contains("Dangerous"))
        );
        let strict = ApprovalPolicy::new().risk_threshold(Some(Risk::Sensitive));
        assert!(matches!(
            strict.evaluate(&spec("write", Risk::Sensitive), &json!({})),
            Verdict::RequireApproval(_)
        ));
        assert_eq!(
            ApprovalPolicy::allow_all().evaluate(&spec("rm", Risk::Dangerous), &json!({})),
            Verdict::Allow
        );
    }

    #[test]
    fn the_first_matching_rule_wins() {
        let p = ApprovalPolicy::new()
            .deny("shell", "no shell here")
            .allow("cleanup")
            .require("db_*");
        assert_eq!(
            p.evaluate(&spec("shell", Risk::Safe), &json!({})),
            Verdict::Deny("no shell here".into())
        );
        assert_eq!(
            p.evaluate(&spec("cleanup", Risk::Dangerous), &json!({})),
            Verdict::Allow,
            "an explicit allow beats the risk fallback"
        );
        assert!(matches!(
            p.evaluate(&spec("db_drop", Risk::Safe), &json!({})),
            Verdict::RequireApproval(_)
        ));
        assert!(matches!(
            p.evaluate(&spec("db_", Risk::Safe), &json!({})),
            Verdict::RequireApproval(_)
        ));
        assert_eq!(
            p.evaluate(&spec("database", Risk::Safe), &json!({})),
            Verdict::Allow,
            "the wildcard needs the exact prefix"
        );
        let ordered = ApprovalPolicy::new()
            .allow("send_*")
            .deny("send_email", "x");
        assert_eq!(
            ordered.evaluate(&spec("send_email", Risk::Safe), &json!({})),
            Verdict::Allow
        );
    }

    #[test]
    fn rules_can_depend_on_the_arguments() {
        let p = ApprovalPolicy::new().require_if("transfer", "large amount", |a| {
            a["amount"].as_f64().is_some_and(|x| x > 100.0)
        });
        let t = spec("transfer", Risk::Safe);
        assert_eq!(p.evaluate(&t, &json!({"amount": 20})), Verdict::Allow);
        assert_eq!(
            p.evaluate(&t, &json!({"amount": 500})),
            Verdict::RequireApproval("large amount".into())
        );
        assert_eq!(p.evaluate(&t, &json!({})), Verdict::Allow);
    }

    #[tokio::test]
    async fn decisions_serialise_for_storage_and_transport() {
        let d = Decision::ApproveWith {
            arguments: json!({"amount": 5}),
        };
        let s = serde_json::to_string(&d).unwrap();
        assert!(s.contains("\"decision\":\"approve_with\""), "{s}");
        assert_eq!(serde_json::from_str::<Decision>(&s).unwrap(), d);
        let req = ApprovalRequest {
            call_id: "c".into(),
            tool: "t".into(),
            arguments: json!({}),
            reason: "r".into(),
            risk: Risk::Dangerous,
        };
        assert_eq!(AutoApprove.decide(&req).await, Decision::Approve);
        assert_eq!(
            AutoDeny("no".into()).decide(&req).await,
            Decision::Deny {
                reason: "no".into()
            }
        );
    }
}
