use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Where a job is in its life.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum JobStatus {
    /// Waiting for its time and a free worker.
    Queued,
    /// A worker is running it.
    Running,
    /// It finished with a result.
    Completed,
    /// Out of attempts (or unfixable): moved to the dead-letter state for a person to look at.
    Dead,
    /// It was cancelled.
    Cancelled,
}

impl JobStatus {
    /// The stable snake_case name (as serialised), e.g. for a database column.
    pub fn as_str(self) -> &'static str {
        match self {
            JobStatus::Queued => "queued",
            JobStatus::Running => "running",
            JobStatus::Completed => "completed",
            JobStatus::Dead => "dead",
            JobStatus::Cancelled => "cancelled",
        }
    }

    /// Whether it completed, died or was cancelled.
    pub fn is_finished(self) -> bool {
        matches!(
            self,
            JobStatus::Completed | JobStatus::Dead | JobStatus::Cancelled
        )
    }
}

/// Who a job runs as: the identity (and authority) of whoever submitted it.
///
/// It is stored with the job, so only enqueue identities your own code has authenticated; anyone who can write to the queue can
/// already run agents, but this decides which *permissions* the agent's tools see.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobIdentity {
    /// Who.
    pub subject: Option<String>,
    /// Which tenant.
    pub tenant: Option<String>,
    /// Permissions granted.
    pub permissions: Vec<String>,
}

impl JobIdentity {
    /// Captures `principal`.
    pub fn of(principal: &ruxiq_tools::Principal) -> Self {
        Self {
            subject: principal.subject.clone(),
            tenant: principal.tenant.clone(),
            permissions: principal.permissions.iter().cloned().collect(),
        }
    }

    /// The principal again.
    pub fn to_principal(&self) -> ruxiq_tools::Principal {
        let mut p = ruxiq_tools::Principal::anonymous();
        p.subject = self.subject.clone();
        p.tenant = self.tenant.clone();
        p.permissions = self.permissions.iter().cloned().collect();
        p
    }
}

/// What to run, and how.
#[derive(Debug, Clone)]
pub struct NewJob {
    /// Which of the pool's agents runs it.
    pub agent: String,
    /// What the agent is asked.
    pub input: String,
    /// Higher goes first.
    pub priority: i32,
    /// Do not start before this time (ms since the epoch); now if unset.
    pub run_at_ms: Option<u64>,
    /// Attempts before the job dies (default 3).
    pub max_attempts: u32,
    /// Whose job it is: the agent's tools act for this tenant, and the pool can cap one tenant's share.
    pub tenant: Option<String>,
    /// Enqueuing the same key twice gives the same job, so retried requests and duplicate schedulers do not double up.
    pub idempotency_key: Option<String>,
    /// Anything your code wants to keep with the job.
    pub metadata: Map<String, Value>,
    /// Stops an attempt that runs longer than this.
    pub timeout_secs: Option<u64>,
    /// The identity the agent's tools act as. Without it a job with a tenant runs as an anonymous caller of that tenant.
    pub identity: Option<JobIdentity>,
}

impl NewJob {
    /// A job for `agent` with `input`: priority 0, due now, 3 attempts.
    pub fn new(agent: impl Into<String>, input: impl Into<String>) -> Self {
        Self {
            agent: agent.into(),
            input: input.into(),
            priority: 0,
            run_at_ms: None,
            max_attempts: 3,
            tenant: None,
            idempotency_key: None,
            metadata: Map::new(),
            timeout_secs: None,
            identity: None,
        }
    }

    /// Run as this principal (subject, tenant and permissions), e.g. the user whose request created the job.
    /// Also sets the job's tenant for fairness limits.
    pub fn principal(mut self, principal: &ruxiq_tools::Principal) -> Self {
        if let Some(t) = &principal.tenant {
            self.tenant = Some(t.clone());
        }
        self.identity = Some(JobIdentity::of(principal));
        self
    }

    /// Higher goes first.
    pub fn priority(mut self, p: i32) -> Self {
        self.priority = p;
        self
    }

    /// Not before this time, in milliseconds since the Unix epoch.
    pub fn run_at_ms(mut self, t: u64) -> Self {
        self.run_at_ms = Some(t);
        self
    }

    /// Attempts before the job dies.
    pub fn max_attempts(mut self, n: u32) -> Self {
        self.max_attempts = n.max(1);
        self
    }

    /// The tenant the job belongs to.
    pub fn tenant(mut self, t: impl Into<String>) -> Self {
        self.tenant = Some(t.into());
        self
    }

    /// A key that makes enqueuing idempotent.
    pub fn idempotency_key(mut self, k: impl Into<String>) -> Self {
        self.idempotency_key = Some(k.into());
        self
    }

    /// Stops an attempt that runs longer than `s` seconds.
    pub fn timeout_secs(mut self, s: u64) -> Self {
        self.timeout_secs = Some(s);
        self
    }

    /// Adds metadata.
    pub fn meta(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }
}

/// What a completed job produced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobResult {
    /// The agent's answer.
    pub output: Option<String>,
    /// The agent run's id.
    pub run_id: String,
    /// Tokens used.
    pub tokens: u64,
    /// Set when the agent named here answered because the primary one ran out of attempts.
    pub via_fallback: Option<String>,
}

/// A job as stored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Job {
    /// Unique id.
    pub id: String,
    /// Orders jobs created in the same millisecond, so equal jobs run first come, first served.
    #[serde(default)]
    pub seq: u64,
    /// Which agent runs it.
    pub agent: String,
    /// What the agent is asked.
    pub input: String,
    /// Higher goes first.
    pub priority: i32,
    /// Not before this time, in milliseconds since the Unix epoch.
    pub run_at_ms: u64,
    /// Attempts before it dies.
    pub max_attempts: u32,
    /// Times a worker has started it.
    pub attempts: u32,
    /// The tenant it belongs to.
    pub tenant: Option<String>,
    /// The key it was enqueued with.
    pub idempotency_key: Option<String>,
    /// Your metadata.
    pub metadata: Map<String, Value>,
    /// Longest an attempt may run, in seconds.
    pub timeout_secs: Option<u64>,
    /// Who the agent's tools act as.
    #[serde(default)]
    pub identity: Option<JobIdentity>,
    /// Where it is in its life.
    pub status: JobStatus,
    /// When it was enqueued, in milliseconds since the Unix epoch.
    pub created_ms: u64,
    /// When it finished.
    pub finished_ms: Option<u64>,
    /// The worker running it.
    pub worker: Option<String>,
    /// While running: the time after which another worker may take it over.
    pub lease_until_ms: Option<u64>,
    /// Someone asked to cancel it while it ran.
    pub cancel_requested: bool,
    /// What it produced, once completed.
    pub result: Option<JobResult>,
    /// Why the last attempt failed.
    pub error: Option<String>,
}

/// Counts by state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Counts {
    /// Waiting.
    pub queued: usize,
    /// Running.
    pub running: usize,
    /// Completed.
    pub completed: usize,
    /// In the dead-letter state.
    pub dead: usize,
    /// Cancelled.
    pub cancelled: usize,
}

/// A worker's hold on a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lease {
    /// The worker still has it.
    Held,
    /// Someone else has the job now (the lease ran out and another worker took it).
    Lost,
    /// Somebody asked to cancel it.
    CancelRequested,
}
