use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::model::{Memory, Scope};

/// Who is asking. Every memory operation takes one; nothing is global.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Caller {
    /// The tenant; a caller never sees another tenant's memories.
    pub tenant: String,
    /// The user it acts for.
    pub user: Option<String>,
    /// The agent asking.
    pub agent: Option<String>,
    /// Groups whose shared memories it may use.
    pub groups: BTreeSet<String>,
    /// The current session.
    pub session: Option<String>,
    /// The current task.
    pub task: Option<String>,
    /// May write organisation-wide memories.
    pub org_writer: bool,
    /// May read and change everything in the tenant (for operators and audits).
    pub admin: bool,
}

impl Caller {
    /// A caller in `tenant` with no user, agent, groups or privileges.
    pub fn new(tenant: impl Into<String>) -> Self {
        Self {
            tenant: tenant.into(),
            ..Default::default()
        }
    }
    /// Acts for user `u`.
    pub fn user(mut self, u: impl Into<String>) -> Self {
        self.user = Some(u.into());
        self
    }
    /// Is agent `a`.
    pub fn agent(mut self, a: impl Into<String>) -> Self {
        self.agent = Some(a.into());
        self
    }
    /// Joins group `g`.
    pub fn group(mut self, g: impl Into<String>) -> Self {
        self.groups.insert(g.into());
        self
    }
    /// Is in session `s`.
    pub fn session(mut self, s: impl Into<String>) -> Self {
        self.session = Some(s.into());
        self
    }
    /// Works on task `t`.
    pub fn task(mut self, t: impl Into<String>) -> Self {
        self.task = Some(t.into());
        self
    }
    /// May write organisation-wide memories.
    pub fn org_writer(mut self) -> Self {
        self.org_writer = true;
        self
    }
    /// May read and change everything in the tenant.
    pub fn admin(mut self) -> Self {
        self.admin = true;
        self
    }

    /// Whether this caller belongs to `scope` (tenant not considered).
    pub fn in_scope(&self, scope: &Scope) -> bool {
        match scope {
            Scope::Session(s) => self.session.as_deref() == Some(s),
            Scope::Task(t) => self.task.as_deref() == Some(t),
            Scope::Agent(a) => self.agent.as_deref() == Some(a),
            Scope::User(u) => self.user.as_deref() == Some(u),
            Scope::Shared(g) => self.groups.contains(g),
            Scope::Organization => true,
        }
    }

    /// The scopes this caller can read, or `None` for an admin, who reads the whole tenant.
    pub fn readable_scopes(&self) -> Option<Vec<Scope>> {
        if self.admin {
            return None;
        }
        let mut v = vec![Scope::Organization];
        v.extend(self.session.clone().map(Scope::Session));
        v.extend(self.task.clone().map(Scope::Task));
        v.extend(self.agent.clone().map(Scope::Agent));
        v.extend(self.user.clone().map(Scope::User));
        v.extend(self.groups.iter().cloned().map(Scope::Shared));
        Some(v)
    }

    /// Whether the caller may read `m`.
    pub fn can_read(&self, m: &Memory) -> bool {
        m.tenant == self.tenant && (self.admin || self.in_scope(&m.scope))
    }

    /// Whether the caller may write memories in `scope`.
    pub fn can_write_scope(&self, scope: &Scope) -> bool {
        self.admin || (self.in_scope(scope) && (*scope != Scope::Organization || self.org_writer))
    }

    /// Whether the caller may change or delete `m`.
    pub fn can_write(&self, m: &Memory) -> bool {
        m.tenant == self.tenant && self.can_write_scope(&m.scope)
    }

    pub(crate) fn actor(&self) -> String {
        self.user
            .clone()
            .or_else(|| self.agent.clone())
            .unwrap_or_else(|| "anonymous".into())
    }
}
