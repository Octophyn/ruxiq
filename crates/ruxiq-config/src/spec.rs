//! The shape of a configuration file. Unknown keys are errors, so a typo is caught instead of ignored.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::Value;

use crate::error::{ConfigError, Result};

/// Everything a file can declare.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// A single agent, for small setups. Its name is `agent.name` (default `agent`).
    #[serde(default)]
    pub agent: Option<AgentSpec>,
    /// Agents, by name.
    #[serde(default)]
    pub agents: BTreeMap<String, AgentSpec>,
    /// Workflows, by name.
    #[serde(default)]
    pub workflows: BTreeMap<String, WorkflowSpec>,
    /// Stateful graphs with threads: cycles, routing, interrupts.
    #[serde(default)]
    pub graphs: BTreeMap<String, GraphSpec>,
    /// Where runs (and, with PostgreSQL, the job queue) are saved. Without it runs are not kept, so they cannot be
    /// looked up or resumed after the call that started them returns.
    #[serde(default)]
    pub store: Option<StoreSpec>,
    /// Background jobs: where the queue lives, how many workers, and recurring jobs.
    #[serde(default)]
    pub queue: Option<QueueSpec>,
    /// Plugins to load before building: their tools and models become available by name.
    #[serde(default)]
    pub plugins: Option<PluginsSpec>,
    /// Long-term memory that agents with a `memory` section recall from and write to.
    #[serde(default)]
    pub memory: Option<MemorySpec>,
    /// Knowledge bases (retrieval): agents name them in `knowledge` and get a search tool for each.
    #[serde(default)]
    pub knowledge: BTreeMap<String, KnowledgeSpec>,
    /// One model-response cache shared by every agent with a `cache` section (instead of one each).
    #[serde(default)]
    pub cache: Option<SharedCacheSpec>,
    /// Conversations across turns (`App::runner`): where sessions are kept.
    #[serde(default)]
    pub sessions: Option<SessionsSpec>,
    /// Versioned files of sessions and users: where they are kept and what is allowed.
    #[serde(default)]
    pub artifacts: Option<ArtifactsSpec>,
    /// Whether rate limits and circuit breakers are shared by every process (needs a shared backend).
    #[serde(default)]
    pub limits: Option<SharedLimitsSpec>,
}

/// `[memory]`: long-term memory. Kept in PostgreSQL with `store.postgres`, else in `sqlite`, else in memory.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemorySpec {
    /// A SQLite file for the memories (one host).
    pub sqlite: Option<String>,
}

/// `[knowledge.<name>]`: a knowledge base. Vectors (and the keyword index) are kept in PostgreSQL with
/// `store.postgres` (collection `<name>`), else in `sqlite`, else in memory.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KnowledgeSpec {
    /// The embedding model; the same one must be used for as long as the knowledge base exists.
    pub embedding: EmbeddingSpec,
    /// A SQLite file for vectors and the keyword index (one host).
    pub sqlite: Option<String>,
    /// Also search by keywords, fused with vector search (hybrid search).
    #[serde(default)]
    pub hybrid: bool,
    /// Directories `ruxiq knowledge ingest <name>` reads.
    #[serde(default)]
    pub sources: Vec<String>,
    /// Passages the search tool returns by default (5).
    pub top_k: Option<usize>,
    /// What the search tool tells the model this knowledge base holds.
    pub description: Option<String>,
}

/// An embedding model: `ollama`, `openai`, `gemini`, or `catalog` (one your code registered with
/// `Catalog::embedder`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingSpec {
    /// `ollama`, `openai`, `gemini`, or `catalog` for an embedder your code registered by name.
    pub provider: String,
    /// The model's name.
    pub model: String,
    /// Ollama host.
    pub host: Option<String>,
    /// Ollama port.
    pub port: Option<u16>,
    /// The endpoint: an OpenAI-compatible server, or another Gemini or Ollama address (Ollama also reads
    /// `OLLAMA_HOST`).
    pub base_url: Option<String>,
    /// Environment variable holding the API key.
    pub api_key_env: Option<String>,
    /// Shorter vectors, for models that support it.
    pub dimensions: Option<u32>,
}

/// `[cache]`: the shared response cache. In PostgreSQL with `store.postgres` (shared by every process), else in
/// memory.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SharedCacheSpec {
    /// Entries kept in memory (default 10000); ignored with PostgreSQL.
    pub max_entries: Option<usize>,
}

/// `[sessions]`: in PostgreSQL with `store.postgres`, else in `sqlite`, else in memory.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionsSpec {
    /// A SQLite file for sessions (one host).
    pub sqlite: Option<String>,
    /// Create a session the first time it is used (default `true`).
    pub auto_create: Option<bool>,
}

/// `[artifacts]`: in `dir` (one host), in S3 (`s3`), in PostgreSQL with `store.postgres`, else in memory.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactsSpec {
    /// A directory for artifacts on one host.
    pub dir: Option<String>,
    /// An S3 bucket for artifacts.
    pub s3: Option<S3Spec>,
    /// Largest version accepted, in bytes (default 8 MiB).
    pub max_bytes: Option<u64>,
    /// Accepted MIME types (`image/*` patterns allowed); all when empty.
    #[serde(default)]
    pub allow: Vec<String>,
}

/// An S3 bucket (or an S3-compatible service). Credentials come from the environment or the platform (web
/// identity, ECS task roles, instance metadata), never from this file.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct S3Spec {
    /// The bucket.
    pub bucket: String,
    /// Its region.
    pub region: Option<String>,
    /// For S3-compatible services: `https://…` (plain `http` only on loopback).
    pub endpoint: Option<String>,
    /// Key prefix for everything stored.
    pub prefix: Option<String>,
    /// Encrypt with this KMS key (SSE-KMS) instead of S3-managed keys (SSE-S3).
    pub kms_key: Option<String>,
}

/// `[limits]`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SharedLimitsSpec {
    /// Keep tool rate limits, circuit breakers, `guards.rate_limit` and `limits.model_rate` in the shared backend
    /// (PostgreSQL with `store.postgres`, or one your code passed to `Catalog::limits`), so they hold across every
    /// process.
    #[serde(default)]
    pub shared: bool,
}

/// An agent's use of long-term memory.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentMemorySpec {
    /// Recall relevant memories into every turn (default `true`).
    #[serde(default = "yes")]
    pub recall: bool,
    /// Give the model `remember`, `recall` and `forget` tools.
    #[serde(default)]
    pub tools: bool,
    /// Memories recalled per turn (default 5).
    pub limit: Option<usize>,
}

fn yes() -> bool {
    true
}

/// A budget of model calls.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelRateSpec {
    /// Steady calls per second.
    pub per_second: f64,
    /// Calls allowed in a burst.
    pub burst: u32,
    /// Agents with the same key share one budget (default: the agent's name).
    pub key: Option<String>,
}

/// Where runs and the threads of graphs are saved: `postgres` for both, or `runs_dir` and `threads` on one host.
#[derive(Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoreSpec {
    /// A directory holding one file per run (one host).
    pub runs_dir: Option<String>,
    /// A PostgreSQL connection string, shared by any number of hosts. Write it as `${DATABASE_URL}` to keep the
    /// password out of the file. The configuration crate does not open it itself: pass the store to
    /// [`Catalog::run_store`](crate::Catalog::run_store) (the `ruxiq` command line does).
    pub postgres: Option<String>,
    /// A SQLite file for the threads of graphs (one host). Without it, or a store given to
    /// [`Catalog::checkpoints`](crate::Catalog::checkpoints), threads are kept in memory and end with the process.
    pub threads: Option<String>,
    /// PostgreSQL schema for the tables (letters, digits and underscores).
    pub schema: Option<String>,
    /// A directory for the state of workflow runs (one host), so they can be resumed; with `postgres` it lives in
    /// the database.
    pub workflows: Option<String>,
}

impl std::fmt::Debug for StoreSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoreSpec")
            .field("runs_dir", &self.runs_dir)
            // a connection string usually carries a password
            .field("postgres", &self.postgres.as_ref().map(|_| "<redacted>"))
            .field("threads", &self.threads)
            .field("schema", &self.schema)
            .field("workflows", &self.workflows)
            .finish()
    }
}

/// `[plugins]`: external tool plugins.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginsSpec {
    /// Directories whose subdirectories are plugins (each with a `plugin.toml`).
    #[serde(default)]
    pub dirs: Vec<String>,
    /// Prefix each plugin's tools with its name.
    #[serde(default)]
    pub namespaced: bool,
    /// Run plugins without a sandbox — where the machine cannot provide one, or when a manifest turns it
    /// off. They then have the host's privileges.
    #[serde(default)]
    pub allow_unsandboxed: bool,
    /// Plugins (by name) allowed network access when their manifest asks for it.
    #[serde(default)]
    pub grant_network: Vec<String>,
    /// Host directories plugins may ask to read; each requested path must lie inside one.
    #[serde(default)]
    pub grant_read_paths: Vec<String>,
}

impl Config {
    /// Checks `value` against the schema; errors name the offending key (`agents.writer.model.temprature`).
    pub fn from_value(value: Value) -> Result<Self> {
        let mut cfg: Config =
            serde_path_to_error::deserialize(value).map_err(|e| ConfigError::Invalid {
                path: e.path().to_string(),
                message: e.inner().to_string(),
            })?;
        if let Some(a) = cfg.agent.take() {
            let name = a.name.clone().unwrap_or_else(|| "agent".into());
            if cfg.agents.insert(name.clone(), a).is_some() {
                return Err(ConfigError::Invalid {
                    path: "agent".into(),
                    message: format!("an agent called `{name}` is also defined under `agents`"),
                });
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Checks the memory, knowledge, sessions, artifacts and limits sections and the agents' use of them.
    fn validate_services(&self) -> Result<()> {
        let bad = |path: String, message: String| Err(ConfigError::Invalid { path, message });
        let postgres = self.store.as_ref().is_some_and(|s| s.postgres.is_some());
        let local = |path: &str, set: bool| {
            if set && postgres {
                bad(
                    path.into(),
                    "with `store.postgres` this lives in PostgreSQL; remove it".into(),
                )
            } else {
                Ok(())
            }
        };
        if let Some(m) = &self.memory {
            local("memory.sqlite", m.sqlite.is_some())?;
        }
        if let Some(sess) = &self.sessions {
            local("sessions.sqlite", sess.sqlite.is_some())?;
        }
        for (name, k) in &self.knowledge {
            let base = format!("knowledge.{name}");
            if !name
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
                || name.is_empty()
                || name.len() > 48
            {
                return bad(
                    base,
                    "knowledge base names use lowercase letters, digits and underscores (at most 48)".into(),
                );
            }
            local(&format!("{base}.sqlite"), k.sqlite.is_some())?;
            if !is_name(&k.embedding.provider) || k.embedding.model.trim().is_empty() {
                return bad(
                    format!("{base}.embedding"),
                    "an embedding `provider` and `model` are required".into(),
                );
            }
            if let Some((field, why)) = misplaced(
                &k.embedding.provider,
                k.embedding.host.is_some() || k.embedding.port.is_some(),
                k.embedding.base_url.is_some(),
                false,
            ) {
                return bad(format!("{base}.embedding.{field}"), why);
            }
            if k.top_k == Some(0) {
                return bad(format!("{base}.top_k"), "must be at least 1".into());
            }
        }
        if let Some(a) = &self.artifacts {
            if a.dir.is_some() && a.s3.is_some() {
                return bad(
                    "artifacts".into(),
                    "set at most one of `dir` or `s3`".into(),
                );
            }
            if a.max_bytes == Some(0) {
                return bad("artifacts.max_bytes".into(), "must be at least 1".into());
            }
        }
        for (name, a) in &self.agents {
            let base = format!("agents.{name}");
            if a.memory.is_some() && self.memory.is_none() {
                return bad(
                    format!("{base}.memory"),
                    "the agent uses memory but there is no `[memory]` section".into(),
                );
            }
            for (i, k) in a.knowledge.iter().enumerate() {
                if !self.knowledge.contains_key(k) {
                    return bad(
                        format!("{base}.knowledge[{i}]"),
                        format!(
                            "there is no knowledge base `{k}`; defined: {}",
                            self.knowledge
                                .keys()
                                .cloned()
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                    );
                }
            }
            if let Some(r) = &a.limits.model_rate
                && !(r.per_second > 0.0 && r.burst > 0)
            {
                return bad(
                    format!("{base}.limits.model_rate"),
                    "`per_second` and `burst` must be above zero".into(),
                );
            }
        }
        Ok(())
    }

    fn validate(&self) -> Result<()> {
        let bad = |path: String, message: String| Err(ConfigError::Invalid { path, message });
        for (name, a) in &self.agents {
            let base = format!("agents.{name}");
            if a.model.model.trim().is_empty() {
                return bad(
                    format!("{base}.model.model"),
                    "a model name is required".into(),
                );
            }
            // the provider itself is resolved when building: your code may register more (`Catalog::llm_provider`)
            if !is_name(&a.model.provider) {
                return bad(
                    format!("{base}.model.provider"),
                    format!(
                        "`{}` is not a provider name; use ollama, openai, anthropic, gemini, catalog or a provider your code registered",
                        a.model.provider
                    ),
                );
            }
            for (i, n) in a.context.iter().enumerate() {
                if !is_name(n) {
                    return bad(
                        format!("{base}.context[{i}]"),
                        format!("`{n}` is not a name"),
                    );
                }
            }
            if let Some((field, why)) = misplaced(
                &a.model.provider,
                a.model.host.is_some() || a.model.port.is_some(),
                a.model.base_url.is_some(),
                a.model.project.is_some() || a.model.location.is_some(),
            ) {
                return bad(format!("{base}.model.{field}"), why);
            }
            if let Some(t) = a.model.temperature
                && !(0.0..=2.0).contains(&t)
            {
                return bad(
                    format!("{base}.model.temperature"),
                    format!("{t} is outside 0 to 2"),
                );
            }
            if let Some(t) = &a.model.thinking
                && let Err(e) = t.parse::<ruxiq_models::prompt::Thinking>()
            {
                return bad(format!("{base}.model.thinking"), e);
            }
            if a.limits.max_steps == Some(0) {
                return bad(
                    format!("{base}.limits.max_steps"),
                    "must be at least 1".into(),
                );
            }
            if a.system_prompt.is_some() && a.system_prompt_file.is_some() {
                return bad(
                    format!("{base}.system_prompt"),
                    "set either `system_prompt` or `system_prompt_file`, not both".into(),
                );
            }
            if let Some(c) = &a.tools.code {
                for l in &c.languages {
                    if !matches!(l.as_str(), "python" | "shell" | "javascript") {
                        return bad(
                            format!("{base}.tools.code.languages"),
                            format!("`{l}` is not one of python, shell, javascript"),
                        );
                    }
                }
            }
            for (i, m) in a.tools.mcp.iter().enumerate() {
                if m.command.is_some() == m.url.is_some() {
                    return bad(
                        format!("{base}.tools.mcp[{i}]"),
                        "give exactly one of `command` (a local server) or `url` (a remote one)"
                            .into(),
                    );
                }
            }
            if let Some(r) = &a.approval.risk_threshold
                && !matches!(r.as_str(), "none" | "safe" | "sensitive" | "dangerous")
            {
                return bad(
                    format!("{base}.approval.risk_threshold"),
                    format!("`{r}` is not one of none, sensitive, dangerous"),
                );
            }
            if let Some(c) = &a.cache
                && !matches!(c.when.as_str(), "always" | "zero_temperature")
            {
                return bad(
                    format!("{base}.cache.when"),
                    format!("`{}` is not one of always, zero_temperature", c.when),
                );
            }
        }
        if let Some(s) = &self.store {
            let nothing = s.runs_dir.is_none()
                && s.postgres.is_none()
                && s.threads.is_none()
                && s.workflows.is_none();
            if nothing || (s.runs_dir.is_some() && s.postgres.is_some()) {
                return bad(
                    "store".into(),
                    "set exactly one of `runs_dir` or `postgres` (or only `threads` and `workflows`)".into(),
                );
            }
            if s.workflows.is_some() && s.postgres.is_some() {
                return bad(
                    "store.workflows".into(),
                    "with `store.postgres` workflow state lives in PostgreSQL; remove `workflows`"
                        .into(),
                );
            }
            if s.threads.is_some() && s.postgres.is_some() {
                return bad(
                    "store.threads".into(),
                    "with `store.postgres` the threads live in PostgreSQL; remove `threads`".into(),
                );
            }
            if s.schema.is_some() && s.postgres.is_none() {
                return bad(
                    "store.schema".into(),
                    "`schema` only applies to `postgres`".into(),
                );
            }
            if s.postgres.is_some() && self.queue.as_ref().is_some_and(|q| q.path.is_some()) {
                return bad(
                    "queue.path".into(),
                    "with `store.postgres` the queue lives in PostgreSQL; remove `path`".into(),
                );
            }
        }
        if let Some(q) = &self.queue {
            for (i, sc) in q.schedules.iter().enumerate() {
                let path = format!("queue.schedules[{i}]");
                if sc.cron.is_some() == sc.every_secs.is_some() {
                    return bad(
                        path,
                        format!(
                            "schedule `{}` needs exactly one of `cron` or `every_secs`",
                            sc.name
                        ),
                    );
                }
                if !self.agents.contains_key(&sc.agent) {
                    return bad(
                        format!("{path}.agent"),
                        format!(
                            "schedule `{}` runs agent `{}`, which is not defined",
                            sc.name, sc.agent
                        ),
                    );
                }
            }
            for (primary, fallback) in &q.fallbacks {
                for a in [primary, fallback] {
                    if !self.agents.contains_key(a) {
                        return bad(
                            format!("queue.fallbacks.{primary}"),
                            format!("`{a}` is not a defined agent"),
                        );
                    }
                }
            }
        }
        for (name, w) in &self.workflows {
            for (i, n) in w.nodes.iter().enumerate() {
                let path = format!("workflows.{name}.nodes[{i}]");
                let kinds = [
                    n.tool.is_some(),
                    n.agent.is_some(),
                    n.approval.is_some(),
                    n.set.is_some(),
                    n.task.is_some(),
                ]
                .iter()
                .filter(|b| **b)
                .count();
                if kinds != 1 {
                    return bad(
                        path,
                        format!(
                            "node `{}` must do exactly one of `tool`, `agent`, `task`, `approval` or `set`",
                            n.id
                        ),
                    );
                }
                if n.map.is_some() && n.approval.is_some() {
                    return bad(path, "a `map` node cannot be an approval".into());
                }
                if let Some(t) = &n.trigger
                    && !matches!(t.as_str(), "all_success" | "any_success" | "all_done")
                {
                    return bad(
                        format!("{path}.trigger"),
                        format!("`{t}` is not one of all_success, any_success, all_done"),
                    );
                }
            }
        }
        for (name, g) in &self.graphs {
            g.validate(&format!("graphs.{name}"))?;
        }
        self.validate_services()?;
        Ok(())
    }
}

/// One agent.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentSpec {
    /// Its name; defaults to its key.
    pub name: Option<String>,
    /// Its instructions.
    pub system_prompt: Option<String>,
    /// Read the system prompt from a file (relative to the working directory).
    pub system_prompt_file: Option<String>,
    /// The model it uses.
    pub model: ModelSpec,
    /// Limits on a run.
    #[serde(default)]
    pub limits: LimitsSpec,
    /// The tools it may use.
    #[serde(default)]
    pub tools: ToolsSpec,
    /// Which tool calls need a person's approval.
    #[serde(default)]
    pub approval: ApprovalSpec,
    /// Checks on input, output and tool calls.
    #[serde(default)]
    pub guards: GuardsSpec,
    /// Caches model replies.
    pub cache: Option<CacheSpec>,
    /// Context providers your code registered (`Catalog::context_provider`), consulted in this order at the
    /// start of every user turn; for example recalled memories or account details.
    #[serde(default)]
    pub context: Vec<String>,
    /// Hooks your code registered (`Catalog::hook`), run in this order at the agent's, model's and tools' before
    /// and after points.
    #[serde(default)]
    pub hooks: Vec<String>,
    /// Saves the agent's answer under this session-state key when it runs in a session or workflow (`ruxiq-session`,
    /// graph workflows); other agents' instructions can then use `{key}`.
    pub output_key: Option<String>,
    /// Long-term memory (needs a `[memory]` section).
    pub memory: Option<AgentMemorySpec>,
    /// Knowledge bases to search, from `[knowledge]`: a `search_<name>` tool for each.
    #[serde(default)]
    pub knowledge: Vec<String>,
    /// Give the model `save_artifact`, `load_artifact` and `list_artifacts` (for runs in a session).
    #[serde(default)]
    pub artifacts: bool,
}

/// The model an agent uses.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    /// `ollama`, `openai`, `anthropic`, `gemini`, `catalog` for a model your code registered by name
    /// (`Catalog::llm`), or the name of a provider your code registered (`Catalog::llm_provider`).
    pub provider: String,
    /// The model's name.
    pub model: String,
    /// Ollama host, e.g. `http://localhost`.
    pub host: Option<String>,
    /// Ollama port.
    pub port: Option<u16>,
    /// The endpoint: an OpenAI-compatible server, or another Anthropic, Gemini or Ollama address (Ollama also reads
    /// `OLLAMA_HOST`).
    pub base_url: Option<String>,
    /// Gemini on Vertex AI: the Google Cloud project (authenticated with application-default credentials).
    pub project: Option<String>,
    /// Gemini on Vertex AI: the region, or `global` (the default).
    pub location: Option<String>,
    /// Prefer `api_key_env`: keys do not belong in files.
    pub api_key: Option<String>,
    /// Environment variable holding the API key.
    pub api_key_env: Option<String>,
    /// Sampling temperature.
    pub temperature: Option<f64>,
    /// Longest reply, in tokens.
    pub max_tokens: Option<u32>,
    /// How much the model may reason: `off`, `low`, `medium`, `high` or a token budget.
    pub thinking: Option<String>,
    /// Settings for a provider your code registered; built-in providers ignore them.
    #[serde(default)]
    pub options: serde_json::Map<String, Value>,
}

/// Limits on an agent's runs; unset values keep the agent's defaults.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimitsSpec {
    /// Most model calls in a run.
    pub max_steps: Option<usize>,
    /// Most tool calls in a run.
    pub max_tool_calls: Option<usize>,
    /// More calls than this in one reply are not run.
    pub max_calls_per_step: Option<usize>,
    /// Runs the calls of one reply at the same time.
    pub parallel_tools: Option<bool>,
    /// Most tool calls at the same time.
    pub tool_concurrency: Option<usize>,
    /// Most tokens in a run.
    pub max_total_tokens: Option<u64>,
    /// Most cost in a run.
    pub max_cost: Option<f64>,
    /// Context window for the conversation; older turns are dropped to fit.
    pub context_tokens: Option<usize>,
    /// Summarize older turns once the conversation exceeds this many tokens.
    pub summarize_over: Option<usize>,
    /// Longest a model call may take.
    pub model_timeout_secs: Option<u64>,
    /// Retries of a failed model call.
    pub model_retries: Option<u32>,
    /// At most this many model calls (see `ModelRateSpec`); a step waits for its turn.
    pub model_rate: Option<ModelRateSpec>,
    /// Steps in which every tool call failed before the run gives up.
    pub max_consecutive_tool_errors: Option<usize>,
    /// How often the same call (tool and arguments) may be made.
    pub max_identical_calls: Option<usize>,
    /// Streams tokens from the model.
    pub stream: Option<bool>,
}

/// The tools an agent may use.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolsSpec {
    /// Names of tools your code registered in the catalog.
    #[serde(default, rename = "use")]
    pub use_: Vec<String>,
    /// File tools under one directory.
    pub files: Option<FilesSpec>,
    /// An HTTP GET tool.
    pub http: Option<HttpSpec>,
    /// A tool that runs allowed programs.
    pub shell: Option<ShellSpec>,
    /// A SQL tool over a SQLite file.
    pub sql: Option<SqlSpec>,
    /// Sandboxed code tools.
    pub code: Option<CodeSpec>,
    /// A web search tool.
    pub search: Option<SearchSpec>,
    /// MCP servers whose tools the agent may use.
    #[serde(default)]
    pub mcp: Vec<McpServerSpec>,
    /// Tools made from OpenAPI documents: one per operation.
    #[serde(default)]
    pub openapi: Vec<OpenApiSpec>,
    /// Offer the model at most this many tools.
    pub max_tools: Option<usize>,
    /// A tool selector your code registered (`Catalog::tool_selector`): offers the model only the tools that
    /// best fit each task, at most `max_tools` (default 8).
    pub selector: Option<String>,
}

/// Tools made from an OpenAPI document.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenApiSpec {
    /// The OpenAPI 3.0/3.1 document: a file path, or an `https://` URL.
    pub spec: String,
    /// Call this server instead of the document's first one.
    pub base_url: Option<String>,
    /// Only these operation ids.
    #[serde(default)]
    pub only: Vec<String>,
    /// Leave out these operation ids.
    #[serde(default)]
    pub exclude: Vec<String>,
    /// Put before every tool name, to keep several APIs apart.
    pub prefix: Option<String>,
    /// Allow private and loopback addresses, and plain HTTP (internal services).
    #[serde(default)]
    pub allow_private: bool,
    /// Security scheme → environment variable holding its token or API key.
    #[serde(default)]
    pub credentials: BTreeMap<String, String>,
    /// Security scheme → `[user variable, password variable]` for basic authentication.
    #[serde(default)]
    pub basic: BTreeMap<String, [String; 2]>,
    /// A credential provider your code registered (`Catalog::credentials`), for per-user tokens; used instead of
    /// `credentials` and `basic`.
    pub credentials_provider: Option<String>,
    /// Longest response kept.
    pub max_bytes: Option<usize>,
    /// Longest a request may take.
    pub timeout_secs: Option<u64>,
}

/// File tools.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilesSpec {
    /// The only directory the agent can touch.
    pub root: String,
    /// May also write and delete.
    #[serde(default)]
    pub writable: bool,
}

/// The HTTP GET tool.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HttpSpec {
    /// Only these hosts may be fetched (all public hosts when empty).
    #[serde(default)]
    pub hosts: Vec<String>,
    /// Longest response kept.
    pub max_bytes: Option<usize>,
}

/// The command tool.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShellSpec {
    /// Program names the agent may run.
    pub allow: Vec<String>,
    /// Working directory.
    pub cwd: Option<String>,
    /// Longest a command may take.
    pub timeout_secs: Option<u64>,
    /// Variables set in every program's environment. Programs otherwise start with a cleared environment (only
    /// `PATH`, `HOME`, locale and temporary-directory variables pass through), so secrets never reach them.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Variables passed through from the server's environment, when set.
    #[serde(default)]
    pub inherit_env: Vec<String>,
}

/// The SQL tool.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SqlSpec {
    /// Path of a SQLite database file.
    pub path: String,
    /// May also change data.
    #[serde(default)]
    pub writable: bool,
    /// Only these tables may be touched.
    pub tables: Option<Vec<String>>,
    /// Most rows returned.
    pub max_rows: Option<usize>,
}

/// Sandboxed code tools.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodeSpec {
    /// `python`, `shell` and/or `javascript`.
    pub languages: Vec<String>,
    /// Longest a run may take.
    pub timeout_secs: Option<u64>,
    /// Memory cap.
    pub memory_mb: Option<u64>,
    /// Network access (default off).
    #[serde(default)]
    pub network: bool,
    /// Run even if the machine has no sandbox (resource limits only). Off by default.
    #[serde(default)]
    pub allow_weak_isolation: bool,
}

/// The web search tool.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchSpec {
    /// Base URL of a SearXNG instance.
    pub searxng: String,
    /// Most results returned.
    pub max_results: Option<usize>,
}

/// An MCP server: `command` for a local process, or `url` for a remote one.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServerSpec {
    /// Prefix for the server's tools: `{name}__{tool}`.
    pub name: String,
    /// Program to start.
    pub command: Option<String>,
    /// Its arguments.
    #[serde(default)]
    pub args: Vec<String>,
    /// Environment variables for it.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Its working directory.
    pub cwd: Option<String>,
    /// A remote server's URL.
    pub url: Option<String>,
    /// Environment variable holding the bearer token for `url`.
    pub bearer_token_env: Option<String>,
    /// Headers sent to `url`.
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// Longest a call may take.
    pub timeout_secs: Option<u64>,
}

/// Which tool calls need a person's approval.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApprovalSpec {
    /// Tools (or `prefix*` patterns) that always need a person's approval.
    #[serde(default)]
    pub require: Vec<String>,
    /// Tools that are never allowed.
    #[serde(default)]
    pub deny: Vec<DenySpec>,
    /// Tools that never need approval, whatever their risk.
    #[serde(default)]
    pub allow: Vec<String>,
    /// Calls to tools at or above this risk need approval: `none`, `sensitive` or `dangerous` (default).
    pub risk_threshold: Option<String>,
    /// An approver your code registered (`Catalog::approver`) decides approvals inline instead of stopping the
    /// run to wait for a person.
    pub approver: Option<String>,
}

/// A tool that is never allowed.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DenySpec {
    /// The tool.
    pub tool: String,
    /// Told to the model.
    pub reason: String,
}

/// Checks on an agent's input, output and tool calls.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuardsSpec {
    /// Redacts personal data.
    #[serde(default)]
    pub pii: bool,
    /// Blocks prompt-injection attempts.
    #[serde(default)]
    pub injection: bool,
    /// Only these tools may be called.
    pub allow_tools: Option<Vec<String>>,
    /// These tools may not be called.
    #[serde(default)]
    pub deny_tools: Vec<String>,
    /// Argument patterns that block a call.
    #[serde(default)]
    pub forbid_arguments: Vec<ForbidSpec>,
    /// Longest input accepted.
    pub max_input_chars: Option<usize>,
    /// Regexes that may not appear in input or output.
    #[serde(default)]
    pub ban: Vec<String>,
    /// How often the agent may be run.
    pub rate_limit: Option<RateSpec>,
    /// Guards your code registered (`Catalog::guard`), checked after the built-in ones, in this order.
    #[serde(default, rename = "use")]
    pub use_: Vec<String>,
}

/// An argument pattern that blocks a call.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForbidSpec {
    /// A tool name, or `*`.
    pub tool: String,
    /// A regular expression over the arguments.
    pub pattern: String,
    /// Told to the model.
    pub reason: String,
}

/// A rate limit.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RateSpec {
    /// Steady calls per second.
    pub per_second: f64,
    /// Calls allowed in a burst.
    pub burst: u32,
}

fn default_when() -> String {
    "always".into()
}

fn default_entries() -> usize {
    1000
}

/// Caches model replies.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheSpec {
    /// How long a reply is kept.
    pub ttl_secs: u64,
    /// Most replies kept (default 1000).
    #[serde(default = "default_entries")]
    pub max_entries: usize,
    /// `always` or `zero_temperature`.
    #[serde(default = "default_when")]
    pub when: String,
}

/// A workflow.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowSpec {
    /// Most nodes at the same time.
    pub max_parallel: Option<usize>,
    /// Undo finished nodes when one fails.
    #[serde(default)]
    pub compensate_on_failure: bool,
    /// The nodes.
    pub nodes: Vec<NodeSpec>,
}

/// How a failed node is retried.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetrySpec {
    /// Total attempts.
    pub attempts: u32,
    /// Wait before the first retry.
    pub base_delay_ms: Option<u64>,
}

/// One workflow node: exactly one of `tool`, `task`, `agent`, `approval` or `set`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeSpec {
    /// Unique id.
    pub id: String,
    /// Runs after these nodes.
    #[serde(default)]
    pub after: Vec<String>,
    /// A condition such as `{{nodes.score}} >= 90`; the node is skipped when it is false.
    pub when: Option<String>,
    /// How failures are retried.
    pub retry: Option<RetrySpec>,
    /// Longest an attempt may take.
    pub timeout_secs: Option<u64>,
    /// A failure does not fail the workflow.
    #[serde(default)]
    pub allow_failure: bool,
    /// `all_success` (default), `any_success` or `all_done`.
    pub trigger: Option<String>,
    /// Call a catalog tool; `args` may contain `{{templates}}`.
    pub tool: Option<String>,
    /// Run a task your code registered (`Catalog::task`) with `args` (templates rendered).
    pub task: Option<String>,
    /// Arguments for `tool` or `task`.
    pub args: Option<Value>,
    /// Run a configured agent on `input`.
    pub agent: Option<String>,
    /// What the agent is asked.
    pub input: Option<String>,
    /// Pause for a person; the text is the prompt.
    pub approval: Option<String>,
    /// A value built from templates.
    pub set: Option<Value>,
    /// Repeat the node for each item of this template (use `{{item}}` inside).
    pub map: Option<String>,
    /// Most items at the same time.
    pub concurrency: Option<usize>,
}

/// A graph over a state of named fields.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphSpec {
    /// The fields of the state. Only these can be read, written or given as input.
    pub state: BTreeMap<String, FieldSpec>,
    /// The nodes.
    pub nodes: Vec<GraphNodeSpec>,
    /// Where to go after each node. `START` and `END` are the ends of the graph.
    #[serde(default)]
    pub edges: Vec<EdgeSpec>,
    /// Where to go depending on the state.
    #[serde(default)]
    pub routes: Vec<RouteSpec>,
    /// Fields clients of a server may set with their input. Default: all.
    pub client_fields: Option<Vec<String>>,
    /// Stop before these nodes run, for a person to look.
    #[serde(default)]
    pub interrupt_before: Vec<String>,
    /// Stop after these nodes run.
    #[serde(default)]
    pub interrupt_after: Vec<String>,
    /// Most steps in one run (default 25).
    pub recursion_limit: Option<usize>,
    /// Most nodes at the same time.
    pub max_concurrency: Option<usize>,
}

/// One field of a graph's state.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldSpec {
    /// How updates are combined with the value: `replace` (default), `append`, `merge`, `add`, or a name registered with
    /// [`Catalog::reducer`](crate::Catalog::reducer).
    pub reducer: Option<String>,
    /// The value in a new thread.
    pub default: Option<Value>,
}

/// One node: exactly one of `agent`, `tool`, `task`, `graph`, `interrupt`, `node` or `set`.
///
/// Templates can use `state`, `item` (for nodes reached by a route with `each`) and, in `update`, `result`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphNodeSpec {
    /// Unique id.
    pub id: String,
    /// Run a configured agent on `input`, or on the conversation in the field `chat`. The result has `text` and, when that
    /// is JSON, `json`.
    pub agent: Option<String>,
    /// What the agent is asked.
    pub input: Option<String>,
    /// A field with messages the agent continues. What it says is added to the field.
    pub chat: Option<String>,
    /// Call a catalog tool with `args`. The result is what the tool returns.
    pub tool: Option<String>,
    /// Run a task your code registered (`Catalog::task`) with `args`. Its `inputs` are the state.
    pub task: Option<String>,
    /// Run another graph of this file with `args` as its input. The result is its final state.
    pub graph: Option<String>,
    /// Arguments for `tool`, `task` or `graph`.
    pub args: Option<Value>,
    /// Stop and ask for this (any value). The result is the answer.
    pub interrupt: Option<Value>,
    /// A node your code registered (`Catalog::graph_node`).
    pub node: Option<String>,
    /// Fields to update from templates, without doing anything else.
    pub set: Option<BTreeMap<String, Value>>,
    /// Write the result to this field (for agents: its text).
    pub output: Option<String>,
    /// Or update fields from templates over `result`.
    pub update: Option<BTreeMap<String, Value>>,
    /// How failures are retried.
    pub retry: Option<RetrySpec>,
    /// Longest an attempt may take.
    pub timeout_secs: Option<u64>,
}

/// One name or several.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum OneOrMany {
    /// One name.
    One(String),
    /// Several names.
    Many(Vec<String>),
}

impl OneOrMany {
    /// The names.
    pub fn names(&self) -> Vec<String> {
        match self {
            OneOrMany::One(n) => vec![n.clone()],
            OneOrMany::Many(v) => v.clone(),
        }
    }
}

/// `to` runs after `from`. With several in `from`, after all of them; with several in `to`, they run at the same time.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EdgeSpec {
    /// The nodes it leaves.
    pub from: OneOrMany,
    /// The nodes it leads to.
    pub to: OneOrMany,
}

/// Where to go after `from`, one of:
/// * `cases`, the first whose `when` holds, or else `else` (default `END`);
/// * `each` with `to`: run the node `to` once for every item of a list;
/// * `router` with `to`: ask a router your code registered, which picks among `to`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteSpec {
    /// The node it leaves.
    pub from: String,
    /// Conditions, tried in order.
    #[serde(default)]
    pub cases: Vec<CaseSpec>,
    /// Where to go when no case holds (`else`).
    #[serde(rename = "else")]
    pub otherwise: Option<String>,
    /// A template giving the list to fan out over.
    pub each: Option<String>,
    /// A router your code registered.
    pub router: Option<String>,
    /// The nodes `each` or `router` lead to.
    pub to: Option<OneOrMany>,
}

/// One case of a route.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaseSpec {
    /// A condition such as `{{state.score}} >= 90`.
    pub when: String,
    /// Where to go when it holds.
    pub to: String,
}

impl GraphSpec {
    fn validate(&self, path: &str) -> Result<()> {
        let bad = |at: String, message: String| {
            Err(ConfigError::Invalid {
                path: format!("{path}.{at}"),
                message,
            })
        };
        let field = |at: String, name: &str| {
            if self.state.contains_key(name) {
                return Ok(());
            }
            let known: Vec<_> = self.state.keys().cloned().collect();
            bad(
                at,
                format!(
                    "`{name}` is not a field of the state ({})",
                    known.join(", ")
                ),
            )
        };
        for (i, n) in self.nodes.iter().enumerate() {
            let at = format!("nodes[{i}]");
            let kinds = [
                n.agent.is_some(),
                n.tool.is_some(),
                n.task.is_some(),
                n.graph.is_some(),
                n.interrupt.is_some(),
                n.node.is_some(),
                n.set.is_some(),
            ];
            if kinds.iter().filter(|k| **k).count() != 1 {
                return bad(
                    at,
                    format!(
                        "node `{}` must do exactly one of `agent`, `tool`, `task`, `graph`, `interrupt`, `node` or `set`",
                        n.id
                    ),
                );
            }
            if n.agent.is_some() != (n.input.is_some() || n.chat.is_some())
                || (n.input.is_some() && n.chat.is_some())
            {
                return bad(
                    at,
                    "`input` or `chat` (one of them) goes with `agent`".into(),
                );
            }
            if n.args.is_some() && n.tool.is_none() && n.task.is_none() && n.graph.is_none() {
                return bad(at, "`args` goes with `tool`, `task` or `graph`".into());
            }
            let silent = n.chat.is_some() || n.node.is_some() || n.set.is_some();
            if silent && (n.output.is_some() || n.update.is_some()) {
                return bad(
                    at,
                    "`output` and `update` do not go with `chat`, `node` or `set`, which update the state themselves".into(),
                );
            }
            if n.output.is_some() && n.update.is_some() {
                return bad(at, "use `output` or `update`, not both".into());
            }
            let written = n.output.iter().chain(&n.chat);
            for f in written.chain(n.update.iter().chain(&n.set).flat_map(|u| u.keys())) {
                field(at.clone(), f)?;
            }
        }
        for f in self.client_fields.iter().flatten() {
            field("client_fields".into(), f)?;
        }
        for (i, r) in self.routes.iter().enumerate() {
            let at = format!("routes[{i}]");
            let kinds = [!r.cases.is_empty(), r.each.is_some(), r.router.is_some()];
            if kinds.iter().filter(|k| **k).count() != 1 {
                return bad(at, "a route has `cases`, `each` or `router`".into());
            }
            if r.cases.is_empty() {
                if r.otherwise.is_some() {
                    return bad(at, "`else` goes with `cases`".into());
                }
                match &r.to {
                    None => return bad(at, "say where it leads with `to`".into()),
                    Some(t) if r.each.is_some() && t.names().len() != 1 => {
                        return bad(at, "`each` leads to one node".into());
                    }
                    _ => {}
                }
            } else if r.to.is_some() {
                return bad(at, "`to` goes inside the `cases`".into());
            }
        }
        Ok(())
    }
}

fn default_workers() -> usize {
    4
}

/// `[queue]`: background jobs for `ruxiq worker`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QueueSpec {
    /// SQLite file holding the jobs, shared by every `ruxiq worker` on the host (default `ruxiq-jobs.db`).
    /// Leave it out with `store.postgres`, where the queue lives in the database.
    pub path: Option<String>,
    /// Jobs run at the same time per process (default 4).
    #[serde(default = "default_workers")]
    pub workers: usize,
    /// How long a worker holds a job between renewals.
    pub lease_secs: Option<u64>,
    /// At most this many jobs of one tenant at once.
    pub per_tenant_limit: Option<usize>,
    /// Stop an agent's jobs for `cooldown_secs` after this many failures in a row.
    pub breaker_threshold: Option<u32>,
    /// How long an agent's jobs pause after the breaker opens.
    pub breaker_cooldown_secs: Option<u64>,
    /// Longest a job may run when it does not say.
    pub default_timeout_secs: Option<u64>,
    /// Agent to try once when another agent's job runs out of attempts: `primary = "fallback"`.
    #[serde(default)]
    pub fallbacks: BTreeMap<String, String>,
    /// Recurring jobs.
    #[serde(default)]
    pub schedules: Vec<ScheduleSpec>,
}

impl QueueSpec {
    /// The SQLite file used when the queue is not in PostgreSQL.
    pub fn sqlite_path(&self) -> &str {
        self.path.as_deref().unwrap_or("ruxiq-jobs.db")
    }
}

/// A recurring job.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleSpec {
    /// Unique name.
    pub name: String,
    /// Five-field cron expression, UTC (for example `0 9 * * mon-fri`).
    pub cron: Option<String>,
    /// Or a fixed interval.
    pub every_secs: Option<u64>,
    /// The agent to run.
    pub agent: String,
    /// What it is asked.
    pub input: String,
    /// The tenant the job belongs to.
    pub tenant: Option<String>,
    /// Higher goes first.
    #[serde(default)]
    pub priority: i32,
    /// Attempts before the job dies.
    pub max_attempts: Option<u32>,
    /// Skip an occurrence while the previous one is still queued or running.
    #[serde(default)]
    pub no_overlap: bool,
}

/// A connection setting the built-in `provider` would ignore, as `(field, message)`. Providers your code
/// registers get every field, so only the built-in ones are checked.
fn misplaced(
    provider: &str,
    host_or_port: bool,
    base_url: bool,
    vertex: bool,
) -> Option<(&'static str, String)> {
    let builtin = matches!(provider, "ollama" | "openai" | "anthropic" | "gemini");
    if !builtin {
        return None;
    }
    if host_or_port && provider != "ollama" {
        return Some((
            "host",
            format!("`host` and `port` are for ollama; `{provider}` takes `base_url`"),
        ));
    }
    if host_or_port && base_url {
        return Some((
            "base_url",
            "set either `base_url` or `host`/`port`, not both".into(),
        ));
    }
    if vertex && provider != "gemini" {
        return Some((
            "project",
            format!("`project` and `location` are for gemini on Vertex AI, not `{provider}`"),
        ));
    }
    None
}

/// Names of providers and catalog entries: letters, digits, `_`, `-` and `.`.
fn is_name(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}
