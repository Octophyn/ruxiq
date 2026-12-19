//! Spending effort in proportion to the task: answer simple questions directly, look things up for knowledge
//! questions, use tools for actions, plan complex tasks and hand huge ones to a team. If a cheap route fails,
//! the request moves up to the next one.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_agent::{Agent, RunOptions, RunReport, RunStatus};
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Message, Prompt, PromptConfig};
use serde::Serialize;

use crate::error::{MultiError, Result};

/// How much machinery a request gets, cheapest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteKind {
    /// Answer from the model alone.
    Direct,
    /// Look things up first (retrieval), then answer.
    Knowledge,
    /// Use tools to do something.
    Action,
    /// Break the task into steps, then carry them out.
    Planned,
    /// Several agents working together.
    Team,
}

impl RouteKind {
    /// Every route, cheapest first.
    pub const ALL: [RouteKind; 5] = [
        RouteKind::Direct,
        RouteKind::Knowledge,
        RouteKind::Action,
        RouteKind::Planned,
        RouteKind::Team,
    ];

    /// The route's name in snake case, as classifiers write it.
    pub fn name(self) -> &'static str {
        match self {
            RouteKind::Direct => "direct",
            RouteKind::Knowledge => "knowledge",
            RouteKind::Action => "action",
            RouteKind::Planned => "planned",
            RouteKind::Team => "team",
        }
    }

    /// The route named `s` (ignoring case), if any.
    pub fn parse(s: &str) -> Option<Self> {
        let s = s
            .trim()
            .trim_matches(|c: char| !c.is_alphabetic())
            .to_ascii_lowercase();
        Self::ALL.into_iter().find(|k| k.name() == s)
    }

    fn describe(self) -> &'static str {
        match self {
            RouteKind::Direct => {
                "a simple question, greeting, or something answerable from general knowledge alone"
            }
            RouteKind::Knowledge => {
                "a question that needs facts from the organisation's documents or knowledge base"
            }
            RouteKind::Action => {
                "a request to do something with tools: send, create, change, fetch, run"
            }
            RouteKind::Planned => "a multi-step task whose steps should be worked out first",
            RouteKind::Team => {
                "a large task spanning several areas of expertise that benefits from specialists working together"
            }
        }
    }
}

/// How a route runs its agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// One run of the agent.
    Run,
    /// Plan first, then carry out each step.
    Plan,
}

/// A classifier's verdict.
#[derive(Debug, Clone, PartialEq)]
pub struct Classification {
    /// The route chosen.
    pub route: RouteKind,
    /// 0 to 1: how sure the classifier is.
    pub confidence: f64,
    /// Why, for logs and reports.
    pub reason: String,
}

/// Picks the route for a task. It should choose one of `available`; any other is replaced by the next more capable
/// available route (or the most capable one below it). An error fails the adaptive run.
#[async_trait]
pub trait Classifier: Send + Sync {
    /// Chooses a route for `task` among `available`.
    async fn classify(&self, task: &str, available: &[RouteKind]) -> Result<Classification>;
}

/// Free, instant, and good for the obvious cases: counts markers of complexity, action verbs and knowledge cues.
/// Add your own cues for your domain (`knowledge_cue("our policy")`).
pub struct RuleClassifier {
    knowledge_cues: Vec<String>,
    action_verbs: Vec<String>,
}

impl Default for RuleClassifier {
    fn default() -> Self {
        let s = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect();
        Self {
            knowledge_cues: s(&[
                "according to",
                "our ",
                "company",
                "policy",
                "documentation",
                "knowledge base",
                "manual",
                "handbook",
                "internal",
                "in the docs",
                "wiki",
            ]),
            action_verbs: s(&[
                "send ",
                "email ",
                "create ",
                "delete ",
                "remove ",
                "update ",
                "run ",
                "deploy ",
                "book ",
                "schedule ",
                "download ",
                "upload ",
                "install ",
                "restart ",
                "post ",
                "publish ",
                "fetch ",
                "open a ",
                "file a ",
                "cancel ",
            ]),
        }
    }
}

/// Whether `text` contains `phrase` as whole words (so `book` does not match inside `runbook`).
fn has_phrase(text: &str, phrase: &str) -> bool {
    let phrase = phrase.trim();
    let mut from = 0;
    while let Some(i) = text[from..].find(phrase) {
        let start = from + i;
        let end = start + phrase.len();
        let before_ok = text[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let after_ok = text[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if before_ok && after_ok {
            return true;
        }
        from = start + phrase.chars().next().map_or(1, char::len_utf8);
    }
    false
}

impl RuleClassifier {
    /// The built-in cues and verbs.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a phrase that suggests the task needs looking things up.
    pub fn knowledge_cue(mut self, cue: impl Into<String>) -> Self {
        self.knowledge_cues.push(cue.into().to_lowercase());
        self
    }

    /// Adds a verb that suggests the task needs tools.
    pub fn action_verb(mut self, verb: impl Into<String>) -> Self {
        self.action_verbs
            .push(format!("{} ", verb.into().to_lowercase().trim()));
        self
    }

    /// How demanding the task looks: sequencing words, length, several questions, big verbs.
    pub fn complexity(&self, task: &str) -> u32 {
        let t = task.to_lowercase();
        let mut score = 0;
        score += [
            "then ",
            "after that",
            "afterwards",
            "first,",
            "first ",
            "finally",
            "next,",
            "step ",
            "followed by",
        ]
        .iter()
        .filter(|m| t.contains(**m))
        .count() as u32;
        score += (task.chars().count() / 250) as u32;
        score += t.matches('?').count().saturating_sub(1) as u32;
        score += t
            .lines()
            .filter(|l| {
                let l = l.trim_start();
                l.starts_with("- ")
                    || l.starts_with("* ")
                    || l.chars().next().is_some_and(|c| c.is_ascii_digit()) && l.contains('.')
            })
            .count() as u32;
        score += [
            "research",
            "analyse",
            "analyze",
            "compare",
            "investigate",
            "report on",
            "end-to-end",
            "audit",
        ]
        .iter()
        .filter(|m| t.contains(**m))
        .count() as u32;
        score
    }
}

#[async_trait]
impl Classifier for RuleClassifier {
    async fn classify(&self, task: &str, _available: &[RouteKind]) -> Result<Classification> {
        let t = task.to_lowercase();
        let complexity = self.complexity(task);
        let verbs = self
            .action_verbs
            .iter()
            .filter(|v| has_phrase(&t, v))
            .count();
        let cues = self
            .knowledge_cues
            .iter()
            .filter(|c| has_phrase(&t, c))
            .count();
        let (route, confidence, reason) = if complexity >= 6 {
            (
                RouteKind::Team,
                0.8,
                format!("very involved task (complexity {complexity})"),
            )
        } else if complexity >= 3 {
            (
                RouteKind::Planned,
                0.75,
                format!("several steps or a long brief (complexity {complexity})"),
            )
        } else if verbs > 0 && cues == 0 {
            (
                RouteKind::Action,
                0.7,
                "asks for something to be done".into(),
            )
        } else if cues > 0 && verbs == 0 {
            (
                RouteKind::Knowledge,
                0.65,
                "refers to the organisation's own information".into(),
            )
        } else if verbs > 0 && cues > 0 {
            (
                RouteKind::Action,
                0.4,
                "mixes doing something with looking something up".into(),
            )
        } else if task.chars().count() < 160 {
            (RouteKind::Direct, 0.6, "short and self-contained".into())
        } else {
            (RouteKind::Direct, 0.3, "no clear signals".into())
        };
        Ok(Classification {
            route,
            confidence,
            reason,
        })
    }
}

/// Asks a (small, cheap) model to choose. Handles any task, costs one short call.
pub struct LlmClassifier {
    llm: Arc<dyn LLM>,
}

impl LlmClassifier {
    /// Asks `llm` to choose.
    pub fn new(llm: Arc<dyn LLM>) -> Self {
        Self { llm }
    }
}

#[async_trait]
impl Classifier for LlmClassifier {
    async fn classify(&self, task: &str, available: &[RouteKind]) -> Result<Classification> {
        let options: Vec<String> = available
            .iter()
            .map(|k| format!("- {}: {}", k.name(), k.describe()))
            .collect();
        let system = format!(
            "You route requests to the cheapest adequate handler. Choose one:\n{}\nReply only with JSON: {{\"route\": \"<name>\", \"reason\": \"<short reason>\"}}.",
            options.join("\n")
        );
        let prompt = Prompt::new(
            "",
            PromptConfig::builder()
                .system_prompt(system)
                .temperature(0.0)
                .build(),
        )
        .with_history(vec![Message::user(task.to_string())]);
        let text = self
            .llm
            .run(prompt)
            .await
            .map_err(|e| MultiError::Setup(format!("the classifier model failed: {e}")))?
            .text;
        let (start, end) = (text.find('{'), text.rfind('}'));
        let parsed = start
            .zip(end)
            .and_then(|(s, e)| serde_json::from_str::<serde_json::Value>(&text[s..=e]).ok());
        let route = parsed
            .as_ref()
            .and_then(|v| v["route"].as_str())
            .and_then(RouteKind::parse)
            .or_else(|| RouteKind::parse(&text));
        match route {
            Some(route) => Ok(Classification {
                route,
                confidence: 0.9,
                reason: parsed
                    .and_then(|v| v["reason"].as_str().map(String::from))
                    .unwrap_or_default(),
            }),
            None => Err(MultiError::Setup(format!(
                "the classifier's answer named no route: {}",
                text.chars().take(80).collect::<String>()
            ))),
        }
    }
}

/// Rules first; the model only when the rules are unsure. Most requests cost nothing to route.
pub struct HybridClassifier {
    rules: RuleClassifier,
    llm: LlmClassifier,
    threshold: f64,
}

impl HybridClassifier {
    /// Uses `rules`, and asks `llm` only when their confidence is below `threshold` (0 to 1).
    pub fn new(rules: RuleClassifier, llm: Arc<dyn LLM>, threshold: f64) -> Self {
        Self {
            rules,
            llm: LlmClassifier::new(llm),
            threshold,
        }
    }
}

#[async_trait]
impl Classifier for HybridClassifier {
    async fn classify(&self, task: &str, available: &[RouteKind]) -> Result<Classification> {
        let by_rules = self.rules.classify(task, available).await?;
        if by_rules.confidence >= self.threshold {
            return Ok(by_rules);
        }
        // a failing classifier model must not block the request: keep the rules' guess
        Ok(self.llm.classify(task, available).await.unwrap_or(by_rules))
    }
}

struct RouteImpl {
    agent: Arc<Agent>,
    mode: Mode,
}

/// What an adaptive run did.
#[derive(Debug)]
pub struct AdaptiveReport {
    /// The route that produced the answer (or the last one tried).
    pub route: RouteKind,
    /// Why this route was chosen.
    pub reason: String,
    /// Routes tried before this one, cheapest first, each with why it was not enough.
    pub escalations: Vec<(RouteKind, String)>,
    /// Tokens across every route tried.
    pub total_tokens: u64,
    /// The report of the run that produced the answer.
    pub report: RunReport,
}

impl AdaptiveReport {
    /// The answer, if the run produced one.
    pub fn text(&self) -> Option<&str> {
        self.report.text()
    }
}

/// Picks the cheapest route that suits each request and escalates when it falls short.
pub struct AdaptiveAgent {
    routes: BTreeMap<RouteKind, RouteImpl>,
    classifier: Arc<dyn Classifier>,
    escalate: bool,
}

impl AdaptiveAgent {
    /// No routes yet; `classifier` chooses among the routes added with [`route`](Self::route).
    pub fn new(classifier: Arc<dyn Classifier>) -> Self {
        Self {
            routes: BTreeMap::new(),
            classifier,
            escalate: true,
        }
    }

    /// Defines a route: the agent that handles it and how it is run.
    pub fn route(mut self, kind: RouteKind, agent: Arc<Agent>, mode: Mode) -> Self {
        self.routes.insert(kind, RouteImpl { agent, mode });
        self
    }

    /// Whether a route that fails moves the request to the next more capable one (default yes).
    pub fn escalate_on_failure(mut self, on: bool) -> Self {
        self.escalate = on;
        self
    }

    /// The configured routes, cheapest first.
    pub fn available(&self) -> Vec<RouteKind> {
        self.routes.keys().copied().collect()
    }

    /// The configured route nearest to `wanted`, preferring more capable ones.
    fn resolve(&self, wanted: RouteKind) -> Option<RouteKind> {
        self.routes
            .keys()
            .copied()
            .find(|k| *k >= wanted)
            .or_else(|| self.routes.keys().copied().rev().find(|k| *k < wanted))
    }

    /// Classifies `task`, runs it on the chosen route and escalates to more capable routes when one falls short.
    pub async fn run(&self, task: impl Into<String>, opts: RunOptions) -> Result<AdaptiveReport> {
        let task = task.into();
        let available = self.available();
        if available.is_empty() {
            return Err(MultiError::Setup("no routes are configured".into()));
        }
        let verdict = self.classifier.classify(&task, &available).await?;
        let mut current = self.resolve(verdict.route).expect("routes is not empty");
        let mut reason = if current == verdict.route {
            verdict.reason
        } else {
            format!(
                "{} (no `{}` route, used `{}`)",
                verdict.reason,
                verdict.route.name(),
                current.name()
            )
        };
        let (mut escalations, mut tokens) = (vec![], 0u64);
        loop {
            let route = &self.routes[&current];
            let attempt = match route.mode {
                Mode::Run => route.agent.run_with(task.clone(), opts.clone()).await,
                Mode::Plan => route
                    .agent
                    .run_plan(task.clone(), opts.clone())
                    .await
                    .map(|p| p.report),
            };
            let why_not = match attempt {
                Ok(report) => {
                    tokens += report.usage.total_tokens;
                    if report.status == RunStatus::Completed {
                        return Ok(AdaptiveReport {
                            route: current,
                            reason,
                            escalations,
                            total_tokens: tokens,
                            report,
                        });
                    }
                    let why = format!("{:?}", report.status);
                    match self.next_after(current) {
                        Some(next) if self.escalate => (next, why),
                        _ => {
                            return Ok(AdaptiveReport {
                                route: current,
                                reason,
                                escalations,
                                total_tokens: tokens,
                                report,
                            });
                        }
                    }
                }
                Err(e) => match self.next_after(current) {
                    Some(next) if self.escalate => (next, e.to_string()),
                    _ => return Err(e.into()),
                },
            };
            escalations.push((current, why_not.1));
            reason = format!("escalated from `{}`", current.name());
            current = why_not.0;
        }
    }

    fn next_after(&self, kind: RouteKind) -> Option<RouteKind> {
        self.routes.keys().copied().find(|k| *k > kind)
    }
}
