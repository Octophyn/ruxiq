use std::sync::Mutex;

use serde::Serialize;

use crate::model::UnixSeconds;

/// A record of a memory operation. It names the memory but never carries its text.
#[derive(Debug, Clone, Serialize)]
pub struct AuditEvent {
    /// When, in seconds since the Unix epoch.
    pub at: UnixSeconds,
    /// What was done, such as `remember` or `forget`.
    pub operation: &'static str,
    /// The tenant.
    pub tenant: String,
    /// Who did it.
    pub actor: String,
    /// The memory concerned.
    pub memory_id: Option<String>,
    /// What happened, without the memory's text.
    pub detail: String,
}

/// Receives a record of every memory operation. Called synchronously on the operation's path, so it must not
/// block for long (queue the event if it goes over the network) and cannot fail the operation.
pub trait AuditSink: Send + Sync {
    /// Records one event.
    fn record(&self, event: AuditEvent);
}

/// Keeps events in memory, for tests and small deployments.
#[derive(Default)]
pub struct MemoryAudit(Mutex<Vec<AuditEvent>>);

impl MemoryAudit {
    /// Every event so far.
    pub fn events(&self) -> Vec<AuditEvent> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl AuditSink for MemoryAudit {
    fn record(&self, event: AuditEvent) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(event);
    }
}
