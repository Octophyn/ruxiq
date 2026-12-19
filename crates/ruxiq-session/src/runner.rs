use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use ruxiq_agent::{
    Agent, CallOutcome, Decision, InstructionVars, Placeholder, RunOptions, RunReport, RunState,
    placeholders,
};
use serde_json::{Map, Value, json};

use crate::artifact::ArtifactStore;
use crate::error::{Result, SessionError};
use crate::handle::SessionHandle;
use crate::session::{Commit, EventKind, Session, SessionEvent, SessionKey, TEMP_PREFIX};
use crate::store::SessionStore;

/// How often a turn's commit is retried after another process changed the session meanwhile.
const COMMIT_ATTEMPTS: usize = 4;

/// A finished turn: the agent's report and the session as saved afterwards (without events).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Turn {
    /// What the agent did.
    pub report: RunReport,
    /// The session after the turn was saved.
    pub session: Session,
}

impl Turn {
    /// The agent's final answer, if it gave one.
    pub fn text(&self) -> Option<&str> {
        self.report.text()
    }
}

enum Action {
    Input(String),
    Resume(Vec<(String, Decision)>),
    Complete { call_id: String, result: String },
}

/// Runs an agent inside sessions: each turn continues the session's conversation, sees its state in the
/// instructions, and saves what happened.
///
/// For every turn the runner
/// 1. loads the session (creating it unless [`auto_create`](Self::auto_create) is off);
/// 2. fills the instruction placeholders (`{key}`, `{user:key}`, `{artifact.name}`) from the session's state and
///    artifacts;
/// 3. hands tools and hooks a [`SessionHandle`] through the run's extensions;
/// 4. continues the stored conversation with the new input (or answers approvals, or delivers a long-running tool's
///    result);
/// 5. writes the agent's answer to its [`output_key`](ruxiq_agent::AgentBuilder::output_key), if it has one;
/// 6. commits the events, the state changes and the new conversation in one step.
///
/// Turns of one session are run one at a time within a process. If another process commits to the session during a
/// turn, the turn's events and state changes are applied on top of that, and its conversation replaces the stored one.
///
/// The tenant comes from the run's principal. When the principal names a subject, it must be the user whose session
/// is used, so one caller can never drive another's session.
pub struct Runner {
    app: String,
    agent: Arc<Agent>,
    sessions: Arc<dyn SessionStore>,
    artifacts: Option<Arc<dyn ArtifactStore>>,
    auto_create: bool,
    locks: Mutex<HashMap<SessionKey, Weak<tokio::sync::Mutex<()>>>>,
}

impl Runner {
    /// A runner for the app `app` running `agent`, keeping sessions in `sessions`.
    pub fn new(app: impl Into<String>, agent: Arc<Agent>, sessions: Arc<dyn SessionStore>) -> Self {
        Self {
            app: app.into(),
            agent,
            sessions,
            artifacts: None,
            auto_create: true,
            locks: Mutex::new(HashMap::new()),
        }
    }

    /// Where artifacts live; needed for `{artifact.…}` placeholders and the artifact tools.
    pub fn artifacts(mut self, store: Arc<dyn ArtifactStore>) -> Self {
        self.artifacts = Some(store);
        self
    }

    /// Whether a turn in an unknown session creates it (default) or fails with [`SessionError::NotFound`].
    pub fn auto_create(mut self, yes: bool) -> Self {
        self.auto_create = yes;
        self
    }

    /// The app name.
    pub fn app(&self) -> &str {
        &self.app
    }

    /// The agent it runs.
    pub fn agent(&self) -> &Arc<Agent> {
        &self.agent
    }

    /// Where sessions are kept.
    pub fn sessions(&self) -> &Arc<dyn SessionStore> {
        &self.sessions
    }

    /// Where artifacts are kept, if anywhere.
    pub fn artifact_store(&self) -> Option<&Arc<dyn ArtifactStore>> {
        self.artifacts.as_ref()
    }

    /// The key of `user`'s session `session_id` for a run with `opts` (the tenant is the principal's).
    pub fn key(&self, user: &str, session_id: &str, opts: &RunOptions) -> SessionKey {
        let tenant = opts
            .principal
            .as_ref()
            .and_then(|p| p.tenant.clone())
            .unwrap_or_default();
        SessionKey::new(&self.app, user, session_id).tenant(tenant)
    }

    /// Sends `input` to the agent in `user`'s session `session_id`.
    pub async fn run(
        &self,
        user: &str,
        session_id: &str,
        input: impl Into<String>,
        opts: RunOptions,
    ) -> Result<Turn> {
        self.turn(user, session_id, Action::Input(input.into()), opts)
            .await
    }

    /// Answers the approval requests the session's last turn stopped on.
    pub async fn resume(
        &self,
        user: &str,
        session_id: &str,
        decisions: Vec<(String, Decision)>,
        opts: RunOptions,
    ) -> Result<Turn> {
        self.turn(user, session_id, Action::Resume(decisions), opts)
            .await
    }

    /// Delivers the result of a long-running tool call started in the session.
    pub async fn complete_tool(
        &self,
        user: &str,
        session_id: &str,
        call_id: &str,
        result: impl Into<String>,
        opts: RunOptions,
    ) -> Result<Turn> {
        let action = Action::Complete {
            call_id: call_id.to_string(),
            result: result.into(),
        };
        self.turn(user, session_id, action, opts).await
    }

    fn lock_for(&self, key: &SessionKey) -> Arc<tokio::sync::Mutex<()>> {
        let mut locks = self.locks.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(l) = locks.get(key).and_then(Weak::upgrade) {
            return l;
        }
        if locks.len() >= 1024 {
            locks.retain(|_, w| w.strong_count() > 0);
        }
        let l = Arc::new(tokio::sync::Mutex::new(()));
        locks.insert(key.clone(), Arc::downgrade(&l));
        l
    }

    async fn vars(
        &self,
        key: &SessionKey,
        state: &Map<String, Value>,
        given: Option<InstructionVars>,
    ) -> Result<InstructionVars> {
        let mut vars = InstructionVars::new().with_state(state.clone());
        if let Some(store) = &self.artifacts {
            for p in placeholders(&self.agent.config().system_prompt) {
                if let Placeholder::Artifact { name, .. } = p
                    && !vars.artifacts.contains_key(&name)
                    && let Some((_, a)) = store.load(key, &name, None).await?
                    && let Some(text) = a.as_text()
                {
                    vars = vars.artifact(name.clone(), text);
                }
            }
        }
        if let Some(g) = given {
            vars.state.extend(g.state);
            vars.artifacts.extend(g.artifacts);
        }
        Ok(vars)
    }

    async fn turn(
        &self,
        user: &str,
        session_id: &str,
        action: Action,
        mut opts: RunOptions,
    ) -> Result<Turn> {
        let key = self.key(user, session_id, &opts);
        key.validate()?;
        if let Some(subject) = opts.principal.as_ref().and_then(|p| p.subject.as_deref())
            && subject != user
        {
            return Err(SessionError::Denied(format!(
                "the caller `{subject}` may not use the sessions of `{user}`"
            )));
        }
        let lock = self.lock_for(&key);
        let _guard = lock.lock().await;

        let session = match self.sessions.get(&key, Some(0)).await? {
            Some(s) => s,
            None if self.auto_create => match self.sessions.create(&key, Map::new()).await {
                Ok(s) => s,
                // created by another process just now
                Err(SessionError::Exists(_)) => self
                    .sessions
                    .get(&key, Some(0))
                    .await?
                    .ok_or_else(|| SessionError::NotFound(key.id.clone()))?,
                Err(e) => return Err(e),
            },
            None => return Err(SessionError::NotFound(key.id.clone())),
        };

        let handle = SessionHandle::new(key.clone(), session.state.clone(), self.artifacts.clone());
        let given = opts.vars.take();
        opts = opts
            .vars(self.vars(&key, &session.state, given).await?)
            .extension(handle.clone())
            .metadata("session_id", key.id.clone())
            .metadata("app", self.app.clone());

        let agent_name = self.agent.name().to_string();
        let steps_before = session.run.as_ref().map_or(0, |r| r.steps.len());
        let mut events = vec![];
        let report = match (action, session.run.clone()) {
            (Action::Input(input), prior) => {
                events.push(SessionEvent::message("user", &input));
                match prior {
                    Some(state) => self.agent.reply(state, input, opts).await?,
                    None => self.agent.run_with(input, opts).await?,
                }
            }
            (Action::Resume(decisions), Some(state)) => {
                self.agent.resume(state, decisions, opts).await?
            }
            (Action::Complete { call_id, result }, Some(state)) => {
                let tool = pending_tool(&state, &call_id);
                events.push(
                    SessionEvent::new(&agent_name, EventKind::ToolCall, tool).with_data(
                        json!({"call_id": call_id, "outcome": {"outcome": "ok", "output": result}}),
                    ),
                );
                self.agent
                    .complete_tool(state, &call_id, result, opts)
                    .await?
            }
            (_, None) => {
                return Err(SessionError::Invalid(format!(
                    "session `{}` has no conversation to continue",
                    key.id
                )));
            }
        };

        if let (Some(k), Some(out)) = (&self.agent.config().output_key, &report.output) {
            handle.set(k.clone(), out.clone());
        }
        let delta = handle.delta();
        // what events record is saved too, so it leaves out temp: keys
        let mut saved_delta = delta.clone();
        saved_delta.retain(|k, _| !k.starts_with(TEMP_PREFIX));
        let run_id = report.run_id.clone();
        for step in report.state.steps.iter().skip(steps_before) {
            for call in &step.calls {
                if matches!(call.outcome, CallOutcome::Pending) {
                    continue;
                }
                events.push(
                    SessionEvent::new(&agent_name, EventKind::ToolCall, &call.name)
                        .with_run(&run_id)
                        .with_data(json!({"call_id": call.id, "arguments": call.arguments, "outcome": call.outcome})),
                );
            }
        }
        for a in handle.saved_artifacts() {
            events.push(
                SessionEvent::new(&agent_name, EventKind::Artifact, &a.name)
                    .with_run(&run_id)
                    .with_data(json!({"name": a.name, "version": a.version, "mime_type": a.mime_type, "size": a.size})),
            );
        }
        match &report.output {
            Some(text) => events.push(
                SessionEvent::message(&agent_name, text)
                    .with_run(&run_id)
                    .with_delta(saved_delta.clone()),
            ),
            None if !saved_delta.is_empty() => events.push(
                SessionEvent::new(&agent_name, EventKind::StateChange, "")
                    .with_run(&run_id)
                    .with_delta(saved_delta),
            ),
            None => {}
        }

        let mut commit = Commit {
            expected_version: session.version,
            events,
            state_delta: delta,
            run: Some(report.state.clone()),
        };
        let mut attempt = 1;
        loop {
            match self.sessions.commit(&key, commit.clone()).await {
                Ok(_) => break,
                Err(SessionError::Conflict { actual, .. }) if attempt < COMMIT_ATTEMPTS => {
                    tracing::warn!(session = %key.id, "session changed during the turn; applying the turn on top");
                    commit.expected_version = actual;
                    attempt += 1;
                }
                Err(e) => return Err(e),
            }
        }
        let session = self
            .sessions
            .get(&key, Some(0))
            .await?
            .ok_or_else(|| SessionError::NotFound(key.id.clone()))?;
        Ok(Turn { report, session })
    }
}

fn pending_tool(state: &RunState, call_id: &str) -> String {
    state
        .pending_tools
        .iter()
        .find(|p| p.call_id == call_id)
        .map(|p| p.tool.clone())
        .unwrap_or_default()
}
