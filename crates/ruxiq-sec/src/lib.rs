//! Guardrails for Ruxiq agents. Each guard implements [`ruxiq_agent::Guard`] and is added with
//! `AgentBuilder::guard`; they check user input, tool arguments, tool output and final answers.
//!
//! * [`PiiGuard`] — redacts (or blocks) credentials, emails, card numbers, SSNs and phone numbers.
//! * [`InjectionGuard`] — detects prompt injection and jailbreak attempts; neutralises them in tool output.
//! * [`ToolPolicy`] — tool allow/deny lists and argument rules.
//! * [`ContentPolicy`] — length limits and banned content.
//! * [`RequestLimiter`] — per-caller request rate limit.
//!
//! These are heuristics and policy checks, not a sandbox: pair them with least-privilege tools and approvals.
#![warn(missing_docs)]

mod content;
mod injection;
mod limiter;
mod pii;
mod policy;

pub use content::ContentPolicy;
pub use injection::{Finding, InjectionGuard, Response, scan};
pub use limiter::RequestLimiter;
pub use pii::{OnFind, PiiGuard, PiiKind, find_pii, redact};
pub use policy::ToolPolicy;
