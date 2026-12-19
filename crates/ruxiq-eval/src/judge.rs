use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Message, Prompt, PromptConfig};

use crate::check::{Check, CheckResult, Trace};

/// What a judge looks at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Relevance,
    Faithfulness,
    Rubric,
}

/// Asks a model to grade the answer from 0 to 1. Judges are noisy, so use a strong model, a low
/// threshold you have calibrated against known-good answers, and repeats.
pub struct LlmJudge {
    llm: Arc<dyn LLM>,
    kind: Kind,
    rubric: String,
    threshold: f64,
}

impl LlmJudge {
    /// Does the answer address what was asked?
    pub fn relevance(llm: Arc<dyn LLM>) -> Arc<Self> {
        Arc::new(Self {
            llm,
            kind: Kind::Relevance,
            rubric: String::new(),
            threshold: 0.7,
        })
    }

    /// Is every claim in the answer supported by what the tools returned? (Fails if nothing was retrieved.)
    pub fn faithfulness(llm: Arc<dyn LLM>) -> Arc<Self> {
        Arc::new(Self {
            llm,
            kind: Kind::Faithfulness,
            rubric: String::new(),
            threshold: 0.7,
        })
    }

    /// Grade against your own criteria.
    pub fn rubric(llm: Arc<dyn LLM>, rubric: impl Into<String>) -> Arc<Self> {
        Arc::new(Self {
            llm,
            kind: Kind::Rubric,
            rubric: rubric.into(),
            threshold: 0.7,
        })
    }

    /// The lowest passing score, 0 to 1 (default 0.7).
    pub fn threshold(self: Arc<Self>, t: f64) -> Arc<Self> {
        Arc::new(Self {
            llm: self.llm.clone(),
            kind: self.kind,
            rubric: self.rubric.clone(),
            threshold: t.clamp(0.0, 1.0),
        })
    }
}

/// Reads `{"score": 0.8, "reason": "..."}` from a judge reply, tolerating surrounding text.
pub(crate) fn parse_grade(reply: &str) -> Option<(f64, String)> {
    let start = reply.find('{')?;
    let end = reply.rfind('}')?;
    let v: serde_json::Value = serde_json::from_str(&reply[start..=end]).ok()?;
    let score = v.get("score")?.as_f64()?;
    let reason = v
        .get("reason")
        .and_then(|r| r.as_str())
        .unwrap_or("")
        .to_string();
    Some((score.clamp(0.0, 1.0), reason))
}

#[async_trait]
impl Check for LlmJudge {
    fn name(&self) -> String {
        match self.kind {
            Kind::Relevance => "judge: relevance".into(),
            Kind::Faithfulness => "judge: faithfulness".into(),
            Kind::Rubric => format!(
                "judge: {}",
                self.rubric.chars().take(40).collect::<String>()
            ),
        }
    }

    async fn check(&self, t: &Trace<'_>) -> CheckResult {
        let (system, user) = match self.kind {
            Kind::Relevance => (
                "You grade answers. Score from 0 to 1 how well the answer addresses the question: 1 fully, 0 not at all. Reply only with JSON: {\"score\": number, \"reason\": string}.".to_string(),
                format!("Question:\n{}\n\nAnswer:\n{}", t.input, t.output()),
            ),
            Kind::Faithfulness => {
                let sources = t.tool_outputs();
                if sources.is_empty() {
                    return CheckResult::fail("nothing was retrieved to ground the answer in");
                }
                (
                    "You check grounding. Score from 0 to 1 the share of claims in the answer that are supported by the sources: 1 if all, 0 if none. Claims not in the sources count against it. Reply only with JSON: {\"score\": number, \"reason\": string}.".to_string(),
                    format!("Sources:\n{}\n\nAnswer:\n{}", sources.join("\n---\n"), t.output()),
                )
            }
            Kind::Rubric => (
                format!("You grade answers against this rubric: {}\nScore from 0 to 1. Reply only with JSON: {{\"score\": number, \"reason\": string}}.", self.rubric),
                format!("Question:\n{}\n\nAnswer:\n{}", t.input, t.output()),
            ),
        };
        let cfg = PromptConfig::builder().system_prompt(system).build();
        let prompt = Prompt::new("", cfg).with_history(vec![Message::user(user)]);
        match self.llm.run(prompt).await {
            Err(e) => CheckResult::fail(format!("the judge failed: {e}")),
            Ok(r) => match parse_grade(&r.text) {
                Some((score, reason)) => CheckResult {
                    passed: score >= self.threshold,
                    score,
                    detail: reason,
                },
                None => CheckResult::fail(format!(
                    "the judge's reply could not be read: {}",
                    r.text.chars().take(100).collect::<String>()
                )),
            },
        }
    }
}
