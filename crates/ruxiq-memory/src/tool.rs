//! `remember`, `recall` and `forget` as agent tools.

use std::sync::Arc;

use ruxiq_tools::{FnTool, Risk, Tool, ToolContext, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::access::Caller;
use crate::error::MemoryError;
use crate::manager::{MemoryManager, RecallQuery};
use crate::model::{Kind, NewMemory, Scope, Tier};

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum ScopeArg {
    User,
    Session,
    Agent,
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum KindArg {
    Episodic,
    Semantic,
    Procedural,
    Preference,
    General,
}

#[derive(Deserialize, JsonSchema)]
struct RememberArgs {
    /// The fact, preference or event to remember, written so it makes sense on its own.
    text: String,
    /// Whose memory it is: the current user (default) or this conversation only.
    scope: Option<ScopeArg>,
    kind: Option<KindArg>,
    /// 0 to 1: how much it matters.
    importance: Option<f32>,
    /// Forget it after this many days.
    ttl_days: Option<u32>,
}

#[derive(Deserialize, JsonSchema)]
struct RecallArgs {
    /// What to look for.
    query: String,
    limit: Option<usize>,
}

#[derive(Deserialize, JsonSchema)]
struct ForgetArgs {
    /// The id shown by `recall`.
    id: String,
}

fn map_err(e: MemoryError) -> ToolError {
    match e {
        MemoryError::Invalid(m) => ToolError::InvalidInput(m),
        MemoryError::NotFound(id) => ToolError::failed(format!("no memory `{id}`")),
        MemoryError::Denied(m) => ToolError::Denied(m),
        other => ToolError::transient(other.to_string()),
    }
}

/// Who is calling: the tool context's principal supplies tenant and user, the run id becomes the session.
fn caller(agent: &str, ctx: &ToolContext) -> Caller {
    let mut c = Caller::new(
        ctx.principal
            .tenant
            .clone()
            .unwrap_or_else(|| "default".into()),
    )
    .agent(agent);
    if let Some(u) = &ctx.principal.subject {
        c = c.user(u.clone());
    }
    if let Some(run) = ctx.metadata.get("run_id").and_then(|v| v.as_str()) {
        c = c.session(run);
    }
    c
}

/// The three memory tools for an agent called `agent`. They act as the run's principal:
/// the user is its subject, the tenant is its tenant.
///
/// They write only to the signed-in user's scope or to the conversation's session scope, and forget only
/// those: a model talking to one user can never change what the agent remembers for everyone else.
/// Memories in the agent's scope (written by you, with a [`Caller`] of your own) are still recalled.
/// For a single-user or fully trusted deployment, [`shared_memory_tools`] also lets the model write there.
pub fn memory_tools(manager: Arc<MemoryManager>, agent: impl Into<String>) -> Vec<Arc<dyn Tool>> {
    tools(manager, agent.into().into(), false)
}

/// Like [`memory_tools`], but the model may also write to and forget from the agent's own scope, which
/// **every user of the agent recalls**. One user can then plant "facts" other users' conversations will
/// see, so use it only where every user is trusted (a personal assistant with one owner, an internal batch job).
pub fn shared_memory_tools(
    manager: Arc<MemoryManager>,
    agent: impl Into<String>,
) -> Vec<Arc<dyn Tool>> {
    tools(manager, agent.into().into(), true)
}

/// The caller for writes: without the agent, so only the user's and the session's scopes are writable,
/// unless shared writes are allowed.
fn writer(agent: &str, ctx: &ToolContext, shared: bool) -> Caller {
    let mut c = caller(agent, ctx);
    if !shared {
        c.agent = None;
    }
    c
}

fn tools(manager: Arc<MemoryManager>, agent: Arc<str>, shared: bool) -> Vec<Arc<dyn Tool>> {
    let (m, a) = (manager.clone(), agent.clone());
    let remember = FnTool::with_context(
        "remember",
        "Saves something worth remembering for later conversations: a fact, a preference, a decision.",
        move |ctx: ToolContext, args: RememberArgs| {
            let (m, a) = (m.clone(), a.clone());
            async move {
                let c = writer(&a, &ctx, shared);
                let scope = match args.scope.unwrap_or(ScopeArg::User) {
                    ScopeArg::User => c.user.clone().map(Scope::User).ok_or_else(|| ToolError::InvalidInput("there is no signed-in user to remember this for; use scope `session` to keep it for this conversation".into()))?,
                    ScopeArg::Session => c.session.clone().map(Scope::Session).ok_or_else(|| ToolError::InvalidInput("no session is active".into()))?,
                    ScopeArg::Agent if shared => Scope::Agent(a.to_string()),
                    ScopeArg::Agent => return Err(ToolError::Denied("memories for every user of this agent cannot be written from a conversation; use scope `user` or `session`".into())),
                };
                let kind = match args.kind.unwrap_or(KindArg::General) {
                    KindArg::Episodic => Kind::Episodic,
                    KindArg::Semantic => Kind::Semantic,
                    KindArg::Procedural => Kind::Procedural,
                    KindArg::Preference => Kind::Preference,
                    KindArg::General => Kind::General,
                };
                let mut new = NewMemory::new(scope, args.text).kind(kind).tier(Tier::LongTerm);
                if let Some(i) = args.importance {
                    new = new.importance(i);
                }
                if let Some(d) = args.ttl_days {
                    new = new.ttl_secs(d as u64 * 86_400);
                }
                let r = m.remember(&c, new).await.map_err(map_err)?;
                Ok(format!("Remembered (id {}).", r.id))
            }
        },
    )
    .tag("memory");

    let (m, a) = (manager.clone(), agent.clone());
    let recall = FnTool::with_context(
        "recall",
        "Looks up what is remembered about a topic from earlier conversations.",
        move |ctx: ToolContext, args: RecallArgs| {
            let (m, a) = (m.clone(), a.clone());
            async move {
                let c = caller(&a, &ctx);
                let hits = m
                    .recall(
                        &c,
                        RecallQuery::new(args.query).limit(args.limit.unwrap_or(5).min(20)),
                    )
                    .await
                    .map_err(map_err)?;
                if hits.is_empty() {
                    return Ok("Nothing relevant is remembered.".to_string());
                }
                Ok(hits
                    .iter()
                    .map(|h| format!("[{}] {}", h.memory.id, h.memory.text))
                    .collect::<Vec<_>>()
                    .join("\n"))
            }
        },
    )
    .tag("memory")
    .read_only();

    let forget = FnTool::with_context(
        "forget",
        "Deletes a remembered item by id.",
        move |ctx: ToolContext, args: ForgetArgs| {
            let (m, a) = (manager.clone(), agent.clone());
            async move {
                m.forget(&writer(&a, &ctx, shared), &args.id)
                    .await
                    .map_err(map_err)?;
                Ok("Forgotten.".to_string())
            }
        },
    )
    .tag("memory")
    .risk(Risk::Sensitive);

    vec![Arc::new(remember), Arc::new(recall), Arc::new(forget)]
}
