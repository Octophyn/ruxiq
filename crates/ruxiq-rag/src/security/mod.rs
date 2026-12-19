//! Multi-tenancy and access control, redaction of sensitive data at ingestion,
//! and protection against prompt injection in retrieved text.

mod access;
mod guard;
mod redact;

pub use access::{ACL_KEY, AccessContext, PUBLIC, SecureRetriever, TENANT_KEY};
pub use guard::{Finding, GuardAction, HeuristicGuard, InjectionGuard, redact_findings};
pub use redact::{PatternRedactor, Redaction, Redactor};
