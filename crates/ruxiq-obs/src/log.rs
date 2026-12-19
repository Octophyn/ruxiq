use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use ruxiq_agent::{AgentEvent, Observer};
use serde_json::json;

/// Appends every event as one JSON line, for audit trails and offline analysis.
/// Streaming text deltas are skipped by default (they dominate volume).
pub struct JsonlLog {
    out: Mutex<BufWriter<File>>,
    include_deltas: bool,
}

impl JsonlLog {
    /// Appends events to the file at `path`, creating it if needed.
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let f = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Self {
            out: Mutex::new(BufWriter::new(f)),
            include_deltas: false,
        })
    }

    /// Also logs every streamed text piece (verbose; off by default).
    pub fn include_text_deltas(mut self) -> Self {
        self.include_deltas = true;
        self
    }

    /// Writes buffered lines to the file.
    pub fn flush(&self) {
        if let Ok(mut o) = self.out.lock() {
            let _ = o.flush();
        }
    }
}

impl Observer for JsonlLog {
    fn on_event(&self, agent: &str, event: &AgentEvent) {
        self.on_run_event(agent, "", event);
    }

    fn on_run_event(&self, agent: &str, run_id: &str, event: &AgentEvent) {
        if !self.include_deltas && matches!(event, AgentEvent::TextDelta { .. }) {
            return;
        }
        let at_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let line = json!({ "at_ms": at_ms, "agent": agent, "run_id": run_id, "event": event });
        if let Ok(mut o) = self.out.lock() {
            let _ = writeln!(o, "{line}");
            // run boundaries and approvals are the records you most need after a crash
            if matches!(
                event,
                AgentEvent::RunFinished { .. } | AgentEvent::ApprovalRequired { .. }
            ) {
                let _ = o.flush();
            }
        }
    }
}

impl Drop for JsonlLog {
    fn drop(&mut self) {
        self.flush();
    }
}
