use ruxiq_memory::{Caller, Kind, MemoryManager, NewMemory, Scope, Summarizer, Tier};

use crate::error::{Result, SessionError};
use crate::session::{EventKind, Session};

/// Longest transcript stored when no summarizer is given; older lines are dropped first.
const MAX_TRANSCRIPT_CHARS: usize = 8_000;

/// Saves what was said in a session as one long-term, episodic memory of its user, so later sessions can `recall` it.
///
/// Pass a [`Summarizer`] (for example [`LlmSummarizer`](ruxiq_memory::LlmSummarizer)) to store a summary; without one
/// the last 8,000 characters of the transcript are stored. Read the session with all its events
/// first (`store.get(&key, None)`). Returns the memory's id, or `None` if nothing was said.
///
/// The memory belongs to the session's user in its tenant (the default tenant when the session has none), tagged
/// with `session` and `app` metadata.
pub async fn ingest_session(
    memory: &MemoryManager,
    session: &Session,
    summarizer: Option<&dyn Summarizer>,
) -> Result<Option<String>> {
    let lines: Vec<String> = session
        .events
        .iter()
        .filter(|e| e.kind == EventKind::Message && !e.text.trim().is_empty())
        .map(|e| format!("{}: {}", e.author, e.text.trim()))
        .collect();
    if lines.is_empty() {
        return Ok(None);
    }
    let text = match summarizer {
        Some(s) => s.summarize(&lines).await.map_err(mem)?,
        None => tail(&lines.join("\n"), MAX_TRANSCRIPT_CHARS),
    };
    let k = &session.key;
    let tenant = if k.tenant.is_empty() {
        "default"
    } else {
        k.tenant.as_str()
    };
    let caller = Caller::new(tenant).user(&k.user).session(&k.id);
    let new = NewMemory::new(Scope::User(k.user.clone()), text)
        .kind(Kind::Episodic)
        .tier(Tier::LongTerm)
        .meta("session", &k.id)
        .meta("app", &k.app);
    Ok(Some(memory.remember(&caller, new).await.map_err(mem)?.id))
}

fn mem(e: ruxiq_memory::MemoryError) -> SessionError {
    match e {
        ruxiq_memory::MemoryError::Denied(m) => SessionError::Denied(m),
        ruxiq_memory::MemoryError::Invalid(m) => SessionError::Invalid(m),
        other => SessionError::Store(other.to_string()),
    }
}

/// The last `max` characters of `s`, starting at a line boundary when possible.
fn tail(s: &str, max: usize) -> String {
    let count = s.chars().count();
    if count <= max {
        return s.to_string();
    }
    let cut: String = s.chars().skip(count - max).collect();
    match cut.split_once('\n') {
        Some((_, rest)) if !rest.is_empty() => rest.to_string(),
        _ => cut,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_keeps_whole_lines() {
        assert_eq!(tail("abc", 10), "abc");
        assert_eq!(tail("one\ntwo\nthree", 9), "three");
    }
}
