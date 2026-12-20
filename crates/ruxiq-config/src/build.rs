use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_agent::{
    Agent, AgentConfig, ApprovalPolicy, Approver, ContextProvider, FileRunStore, Guard, Observer,
    RunOptions, RunStatus, RunStore,
};
use ruxiq_models::llm::LLM;
use ruxiq_tools::{
    CredentialProvider, Principal, Risk, Tool, ToolContext, ToolRegistry, ToolSelector,
};
use ruxiq_workflow::{Ctx, Node, TriggerRule, Workflow};
use serde_json::{Value, json};

use crate::error::{ConfigError, Result};
use crate::services::Services;
use crate::spec::*;
use crate::template::{condition, render_lossy, render_str, render_value};

/// Builds a model from its settings, for a provider your code registers with [`Catalog::llm_provider`].
pub type LlmFactory =
    Arc<dyn Fn(&ModelSpec) -> std::result::Result<Arc<dyn LLM>, String> + Send + Sync>;

type TaskFuture = Pin<Box<dyn Future<Output = std::result::Result<Value, String>> + Send>>;
pub(crate) type TaskFn = Arc<dyn Fn(TaskCall) -> TaskFuture + Send + Sync>;

/// What a workflow `task` node passes to the function your code registered with [`Catalog::task`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct TaskCall {
    /// The node's `args`, with `{{templates}}` rendered.
    pub args: Value,
    /// The workflow's inputs; in a graph, its state.
    pub inputs: Value,
    /// Outputs of the nodes that have finished, by id.
    pub nodes: Value,
    /// The workflow run.
    pub run_id: String,
}

/// What your code provides to the configuration. Everything here is referred to by name from the
/// configuration file and fits in exactly where the built-in equivalents do:
///
/// | Register | Use in the configuration |
/// |---|---|
/// | [`tool`](Self::tool) | `tools.use = ["name"]`, workflow and graph `tool:` nodes |
/// | [`llm`](Self::llm) | `model = { provider = "catalog", model = "name" }` |
/// | [`llm_provider`](Self::llm_provider) | `model = { provider = "name", model = "…", options = {…} }` |
/// | [`guard`](Self::guard) | `guards.use = ["name"]` |
/// | [`approver`](Self::approver) | `approval.approver = "name"` |
/// | [`context_provider`](Self::context_provider) | `context = ["name"]` |
/// | [`tool_selector`](Self::tool_selector) | `tools.selector = "name"` |
/// | [`hook`](Self::hook) | `hooks = ["name"]` |
/// | [`credentials`](Self::credentials) | `tools.openapi` entries' `credentials_provider = "name"` |
/// | [`task`](Self::task) | workflow and graph `task:` nodes |
/// | [`graph_node`](Self::graph_node), [`router`](Self::router), [`reducer`](Self::reducer) | graph `node:` nodes, `router:` routes, field `reducer:` |
/// | [`checkpoints`](Self::checkpoints) | every graph |
/// | [`observer`](Self::observer), [`run_store`](Self::run_store) | every agent |
/// | [`embedder`](Self::embedder) | `knowledge.<name>.embedding = { provider = "catalog", model = "name" }` |
/// | [`vector_store`](Self::vector_store), [`keyword_index`](Self::keyword_index) | `[knowledge.<name>]` (instead of `sqlite`) |
/// | [`memory_store`](Self::memory_store), [`cache`](Self::cache), [`sessions`](Self::sessions), [`artifacts`](Self::artifacts) | `[memory]`, `[cache]`, `[sessions]`, `[artifacts]` |
/// | [`limits`](Self::limits) | `limits.shared = true` |
/// | [`workflow_store`](Self::workflow_store) | every workflow run through [`App::engine`] |
///
/// With `store.postgres`, the services sections need the stores passed here; the `ruxiq` command line connects
/// and passes them.
#[derive(Default, Clone)]
pub struct Catalog {
    tools: BTreeMap<String, Arc<dyn Tool>>,
    llms: BTreeMap<String, Arc<dyn LLM>>,
    providers: BTreeMap<String, LlmFactory>,
    guards: BTreeMap<String, Arc<dyn Guard>>,
    approvers: BTreeMap<String, Arc<dyn Approver>>,
    contexts: BTreeMap<String, Arc<dyn ContextProvider>>,
    selectors: BTreeMap<String, Arc<dyn ToolSelector>>,
    hooks: BTreeMap<String, Arc<dyn ruxiq_agent::Hook>>,
    credentials: BTreeMap<String, Arc<dyn CredentialProvider>>,
    pub(crate) tasks: BTreeMap<String, TaskFn>,
    observers: Vec<Arc<dyn Observer>>,
    run_store: Option<Arc<dyn RunStore>>,
    pub(crate) limits: Option<Arc<dyn ruxiq_tools::RateLimitBackend>>,
    pub(crate) workflow_store: Option<Arc<dyn ruxiq_workflow::StateStore>>,
    #[cfg(feature = "cache")]
    pub(crate) cache: Option<Arc<dyn ruxiq_cache::Cache>>,
    #[cfg(feature = "memory")]
    pub(crate) memory_store: Option<Arc<dyn ruxiq_memory::MemoryStore>>,
    #[cfg(feature = "knowledge")]
    pub(crate) embedders: BTreeMap<String, Arc<dyn ruxiq_models::embedding::EmbeddingModel>>,
    #[cfg(feature = "knowledge")]
    pub(crate) vector_stores: BTreeMap<String, Arc<dyn ruxiq_rag::VectorStore>>,
    #[cfg(feature = "knowledge")]
    pub(crate) keyword_indexes: BTreeMap<String, Arc<dyn ruxiq_rag::KeywordIndex>>,
    #[cfg(feature = "sessions")]
    pub(crate) sessions: Option<Arc<dyn ruxiq_session::SessionStore>>,
    #[cfg(feature = "sessions")]
    pub(crate) artifacts: Option<Arc<dyn ruxiq_session::ArtifactStore>>,
    #[cfg(feature = "graph")]
    pub(crate) graph: crate::graphs::GraphParts,
}

impl Catalog {
    /// An empty catalog.
    pub fn new() -> Self {
        Self::default()
    }

    /// Makes a tool available to `tools.use = ["name"]` and to workflow `tool:` nodes.
    pub fn tool(mut self, tool: Arc<dyn Tool>) -> Self {
        self.tools.insert(tool.spec().name.clone(), tool);
        self
    }

    /// Makes a model available as `provider = "catalog"`, `model = "<name>"`.
    pub fn llm(mut self, name: impl Into<String>, llm: Arc<dyn LLM>) -> Self {
        self.llms.insert(name.into(), llm);
        self
    }

    /// Adds a model provider: agents with `provider = "<name>"` get a model from `factory`, which receives the
    /// whole `model` section (`model`, `base_url`, `api_key_env`, `temperature`, free-form `options`…).
    /// The names `ollama`, `openai`, `anthropic` and `catalog` are taken by the built-in providers.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use ruxiq_config::Catalog;
    /// # use ruxiq_testkit::{Reply, ScriptedLlm};
    ///
    /// let catalog = Catalog::new().llm_provider("in-house", |spec| {
    ///     // read spec.model, spec.base_url, spec.options["region"]… and build your client
    ///     # let _ = spec;
    ///     Ok(Arc::new(ScriptedLlm::new(vec![Reply::text("hi")])))
    /// });
    /// ```
    pub fn llm_provider(
        mut self,
        name: impl Into<String>,
        factory: impl Fn(&ModelSpec) -> std::result::Result<Arc<dyn LLM>, String>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.providers.insert(name.into(), Arc::new(factory));
        self
    }

    /// Makes a guard available to `guards.use = ["name"]`.
    pub fn guard(mut self, name: impl Into<String>, guard: Arc<dyn Guard>) -> Self {
        self.guards.insert(name.into(), guard);
        self
    }

    /// Makes an approver available to `approval.approver = "name"`.
    pub fn approver(mut self, name: impl Into<String>, approver: Arc<dyn Approver>) -> Self {
        self.approvers.insert(name.into(), approver);
        self
    }

    /// Makes a context provider (recalled memories, account details…) available to `context = ["name"]`.
    pub fn context_provider(
        mut self,
        name: impl Into<String>,
        provider: Arc<dyn ContextProvider>,
    ) -> Self {
        self.contexts.insert(name.into(), provider);
        self
    }

    /// Makes a hook available to an agent's `hooks = ["name"]`.
    pub fn hook(mut self, name: impl Into<String>, hook: Arc<dyn ruxiq_agent::Hook>) -> Self {
        self.hooks.insert(name.into(), hook);
        self
    }

    /// Makes a credential provider (per-user tokens, a vault) available to OpenAPI tools'
    /// `credentials_provider = "name"`.
    pub fn credentials(
        mut self,
        name: impl Into<String>,
        provider: Arc<dyn CredentialProvider>,
    ) -> Self {
        self.credentials.insert(name.into(), provider);
        self
    }

    /// Makes a tool selector available to `tools.selector = "name"`.
    pub fn tool_selector(
        mut self,
        name: impl Into<String>,
        selector: Arc<dyn ToolSelector>,
    ) -> Self {
        self.selectors.insert(name.into(), selector);
        self
    }

    /// Makes an async function available to workflow nodes as `task = "name"`. It receives the node's rendered
    /// `args` and the workflow's state, and its result becomes the node's output; an `Err` fails the node (and
    /// is retried by the node's `retry` settings).
    ///
    /// ```
    /// use ruxiq_config::Catalog;
    /// use serde_json::json;
    ///
    /// let catalog = Catalog::new().task("score", |call| async move {
    ///     let text = call.args["text"].as_str().unwrap_or_default().to_string();
    ///     Ok(json!({ "score": text.len() }))
    /// });
    /// ```
    pub fn task<F, Fut>(mut self, name: impl Into<String>, f: F) -> Self
    where
        F: Fn(TaskCall) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = std::result::Result<Value, String>> + Send + 'static,
    {
        self.tasks
            .insert(name.into(), Arc::new(move |call| Box::pin(f(call))));
        self
    }

    /// Saves every agent's runs here, overriding the `[store]` section. Required for `store.postgres`.
    pub fn run_store(mut self, store: Arc<dyn RunStore>) -> Self {
        self.run_store = Some(store);
        self
    }

    /// Attaches an observer (metrics, logs) to every agent built.
    pub fn observer(mut self, o: Arc<dyn Observer>) -> Self {
        self.observers.push(o);
        self
    }

    /// The shared backend for `limits.shared = true`: tool rate limits and circuit breakers, `guards.rate_limit`
    /// and `limits.model_rate` count against it, so every process sharing it shares the budgets.
    pub fn limits(mut self, backend: Arc<dyn ruxiq_tools::RateLimitBackend>) -> Self {
        self.limits = Some(backend);
        self
    }

    /// Where workflow runs started through [`App::engine`] keep their state (overrides `store.workflows`).
    pub fn workflow_store(mut self, store: Arc<dyn ruxiq_workflow::StateStore>) -> Self {
        self.workflow_store = Some(store);
        self
    }

    /// The cache behind `[cache]`, shared by every agent with a `cache` section.
    #[cfg(feature = "cache")]
    pub fn cache(mut self, cache: Arc<dyn ruxiq_cache::Cache>) -> Self {
        self.cache = Some(cache);
        self
    }

    /// The store behind `[memory]`.
    #[cfg(feature = "memory")]
    pub fn memory_store(mut self, store: Arc<dyn ruxiq_memory::MemoryStore>) -> Self {
        self.memory_store = Some(store);
        self
    }

    /// Makes an embedding model available as `embedding = { provider = "catalog", model = "<name>" }`.
    #[cfg(feature = "knowledge")]
    pub fn embedder(
        mut self,
        name: impl Into<String>,
        model: Arc<dyn ruxiq_models::embedding::EmbeddingModel>,
    ) -> Self {
        self.embedders.insert(name.into(), model);
        self
    }

    /// The vector store of knowledge base `name`.
    #[cfg(feature = "knowledge")]
    pub fn vector_store(
        mut self,
        name: impl Into<String>,
        store: Arc<dyn ruxiq_rag::VectorStore>,
    ) -> Self {
        self.vector_stores.insert(name.into(), store);
        self
    }

    /// The keyword index of knowledge base `name` (used when it sets `hybrid = true`).
    #[cfg(feature = "knowledge")]
    pub fn keyword_index(
        mut self,
        name: impl Into<String>,
        index: Arc<dyn ruxiq_rag::KeywordIndex>,
    ) -> Self {
        self.keyword_indexes.insert(name.into(), index);
        self
    }

    /// The store behind `[sessions]`.
    #[cfg(feature = "sessions")]
    pub fn sessions(mut self, store: Arc<dyn ruxiq_session::SessionStore>) -> Self {
        self.sessions = Some(store);
        self
    }

    /// The store behind `[artifacts]` (wrapped in the section's size and type limits).
    #[cfg(feature = "sessions")]
    pub fn artifacts(mut self, store: Arc<dyn ruxiq_session::ArtifactStore>) -> Self {
        self.artifacts = Some(store);
        self
    }
}

/// Everything built from a configuration.
#[non_exhaustive]
pub struct App {
    /// The agents, by name.
    pub agents: BTreeMap<String, Arc<Agent>>,
    /// The workflows, by name.
    pub workflows: BTreeMap<String, Arc<Workflow>>,
    /// The graphs, by name.
    #[cfg(feature = "graph")]
    pub graphs: BTreeMap<String, ruxiq_graph::Graph<ruxiq_graph::JsonState>>,
    /// `[memory]`, shared by the agents that use it.
    #[cfg(feature = "memory")]
    pub memory: Option<Arc<ruxiq_memory::MemoryManager>>,
    /// `[knowledge.<name>]`: ingest into these; agents listing them search them.
    #[cfg(feature = "knowledge")]
    pub knowledge: BTreeMap<String, Arc<ruxiq_rag::KnowledgeBase>>,
    /// `[sessions]`.
    #[cfg(feature = "sessions")]
    pub sessions: Option<Arc<dyn ruxiq_session::SessionStore>>,
    /// `[artifacts]`, with its limits applied.
    #[cfg(feature = "sessions")]
    pub artifacts: Option<Arc<dyn ruxiq_session::ArtifactStore>>,
    /// Where workflow state is kept (`store.workflows`, or [`Catalog::workflow_store`]).
    pub workflow_store: Option<Arc<dyn ruxiq_workflow::StateStore>>,
    #[cfg(feature = "sessions")]
    auto_create: bool,
    #[cfg(feature = "knowledge")]
    knowledge_sources: BTreeMap<String, Vec<String>>,
}

impl App {
    /// The graph called `name`.
    #[cfg(feature = "graph")]
    pub fn graph(&self, name: &str) -> Option<&ruxiq_graph::Graph<ruxiq_graph::JsonState>> {
        self.graphs.get(name)
    }

    /// The agent called `name`.
    pub fn agent(&self, name: &str) -> Option<Arc<Agent>> {
        self.agents.get(name).cloned()
    }

    /// The workflow called `name`.
    pub fn workflow(&self, name: &str) -> Option<Arc<Workflow>> {
        self.workflows.get(name).cloned()
    }

    /// A workflow engine that keeps state in the configured store, so runs can be resumed.
    pub fn engine(&self) -> ruxiq_workflow::Engine {
        let e = ruxiq_workflow::Engine::new();
        match &self.workflow_store {
            Some(s) => e.store(s.clone()),
            None => e,
        }
    }

    /// Brings knowledge base `name` up to date with its `sources`: new and changed documents are ingested, and
    /// documents whose files or objects were deleted are removed. A source is a local file or directory, or
    /// `s3://bucket/prefix` (with the `s3` feature; credentials, region and endpoint come from the standard AWS
    /// variables). Returns each source with its report.
    #[cfg(feature = "knowledge")]
    pub async fn sync_knowledge(&self, name: &str) -> Result<Vec<(String, ruxiq_rag::SyncReport)>> {
        let kb = self
            .knowledge
            .get(name)
            .ok_or_else(|| unresolved("knowledge base", name, self.knowledge.keys().cloned()))?;
        let sources = &self.knowledge_sources[name];
        if sources.is_empty() {
            return Err(ConfigError::Unresolved(format!(
                "knowledge base `{name}` has no `sources` to ingest"
            )));
        }
        let mut out = vec![];
        for source in sources {
            let what = format!("knowledge base `{name}` source `{source}`");
            let loader =
                crate::services::loader(source).map_err(|e| ConfigError::build(&what, e))?;
            let report = kb
                .sync(loader.as_ref())
                .await
                .map_err(|e| ConfigError::build(&what, e))?;
            out.push((source.clone(), report));
        }
        Ok(out)
    }

    /// A session runner for agent `name`, over `[sessions]` and `[artifacts]`. `None` when the agent does not exist
    /// or no `[sessions]` section is configured.
    #[cfg(feature = "sessions")]
    pub fn runner(&self, name: &str) -> Option<ruxiq_session::Runner> {
        let agent = self.agent(name)?;
        let mut r = ruxiq_session::Runner::new(name, agent, self.sessions.clone()?)
            .auto_create(self.auto_create);
        if let Some(a) = &self.artifacts {
            r = r.artifacts(a.clone());
        }
        Some(r)
    }
}

impl Config {
    /// Builds every agent, then every workflow and graph (which can refer to the agents).
    pub async fn build(&self, catalog: &Catalog) -> Result<App> {
        let with_plugins;
        let catalog = match &self.plugins {
            Some(p) if !p.dirs.is_empty() => {
                with_plugins = load_plugins(p, catalog).await?;
                &with_plugins
            }
            _ => catalog,
        };
        let with_store;
        let catalog = match (&catalog.run_store, &self.store) {
            (None, Some(s)) if s.runs_dir.is_some() || s.postgres.is_some() => {
                with_store = catalog.clone().run_store(open_run_store(s).await?);
                &with_store
            }
            _ => catalog,
        };
        let services = crate::services::build_services(self, catalog).await?;
        let mut agents = BTreeMap::new();
        for (name, spec) in &self.agents {
            agents.insert(
                name.clone(),
                Arc::new(build_agent(name, spec, catalog, &services).await?),
            );
        }
        let registry = new_registry(&services);
        registry
            .register_all(catalog.tools.values().cloned().collect::<Vec<_>>())
            .map_err(|e| ConfigError::build("the tool catalog", e))?;
        let mut workflows = BTreeMap::new();
        for (name, spec) in &self.workflows {
            workflows.insert(
                name.clone(),
                Arc::new(build_workflow(name, spec, &agents, &registry, catalog)?),
            );
        }
        #[cfg(feature = "graph")]
        let graphs = crate::graphs::build_graphs(self, &agents, &registry, catalog)?;
        #[cfg(not(feature = "graph"))]
        if !self.graphs.is_empty() {
            return Err(ConfigError::Unresolved(
                "graphs are not compiled in; enable the `graph` feature of ruxiq-config".into(),
            ));
        }
        Ok(App {
            agents,
            workflows,
            #[cfg(feature = "graph")]
            graphs,
            #[cfg(feature = "memory")]
            memory: services.memory,
            #[cfg(feature = "knowledge")]
            knowledge: services.knowledge,
            #[cfg(feature = "sessions")]
            sessions: services.sessions,
            #[cfg(feature = "sessions")]
            artifacts: services.artifacts,
            workflow_store: services.workflow_store,
            #[cfg(feature = "sessions")]
            auto_create: services.auto_create,
            #[cfg(feature = "knowledge")]
            knowledge_sources: services
                .knowledge_specs
                .iter()
                .map(|(n, k)| (n.clone(), k.sources.clone()))
                .collect(),
        })
    }
}

async fn open_run_store(s: &StoreSpec) -> Result<Arc<dyn RunStore>> {
    match &s.runs_dir {
        Some(dir) => Ok(Arc::new(
            FileRunStore::open(dir)
                .await
                .map_err(|e| ConfigError::build(format!("the run directory `{dir}`"), e))?,
        )),
        None => Err(ConfigError::Unresolved(
            "`store.postgres` needs a database connection: pass the store to `Catalog::run_store` (the `ruxiq` command line does this)".into(),
        )),
    }
}

#[cfg(feature = "plugins")]
async fn load_plugins(p: &PluginsSpec, base: &Catalog) -> Result<Catalog> {
    use ruxiq_plugin::{PluginManager, ProcessOptions, ProcessPlugin};
    let mut manager = PluginManager::new().namespaced(p.namespaced);
    let mut options = ProcessOptions::default();
    options.allow_unsandboxed = p.allow_unsandboxed;
    options.grant_network = p.grant_network.clone();
    options.grant_read_paths = p
        .grant_read_paths
        .iter()
        .map(std::path::PathBuf::from)
        .collect();
    let mut found: Vec<Arc<dyn ruxiq_plugin::Plugin>> = vec![];
    for dir in &p.dirs {
        for plugin in ProcessPlugin::discover(dir, options.clone())
            .map_err(|e| ConfigError::build(format!("plugins in `{dir}`"), e))?
        {
            found.push(Arc::new(plugin));
        }
    }
    manager
        .load_all(found)
        .await
        .map_err(|e| ConfigError::build("the plugins", e))?;
    let mut catalog = base.clone();
    for t in manager.tools() {
        catalog = catalog.tool(t);
    }
    for (name, llm) in manager.models() {
        catalog = catalog.llm(name, llm);
    }
    for o in manager.observers() {
        catalog = catalog.observer(o);
    }
    Ok(catalog)
}

#[cfg(not(feature = "plugins"))]
async fn load_plugins(_: &PluginsSpec, _: &Catalog) -> Result<Catalog> {
    Err(ConfigError::Unresolved(
        "plugins are not compiled in; enable the `plugins` feature of ruxiq-config".into(),
    ))
}

pub(crate) fn unresolved(
    kind: &str,
    name: &str,
    known: impl Iterator<Item = String>,
) -> ConfigError {
    let known: Vec<String> = known.collect();
    ConfigError::Unresolved(format!(
        "{kind} `{name}` is not defined; known: {}",
        if known.is_empty() {
            "(none)".into()
        } else {
            known.join(", ")
        }
    ))
}

/// A secret from the environment; set-but-blank counts as missing, so a broken deployment fails at startup
/// instead of sending an empty credential.
pub(crate) fn secret_env(var: &str) -> Option<String> {
    std::env::var(var).ok().filter(|v| !v.trim().is_empty())
}

#[allow(dead_code)] // only used by the hosted providers
fn api_key(m: &ModelSpec, default_env: &str) -> Result<String> {
    if let Some(var) = &m.api_key_env {
        return secret_env(var).ok_or_else(|| ConfigError::MissingEnv(var.clone()));
    }
    if let Some(k) = &m.api_key {
        return Ok(k.clone());
    }
    secret_env(default_env).ok_or_else(|| {
        ConfigError::Unresolved(format!(
            "no API key: set `api_key_env` in the model settings, or the {default_env} variable"
        ))
    })
}

fn build_llm(m: &ModelSpec, catalog: &Catalog) -> Result<Arc<dyn LLM>> {
    let what = format!("model `{}/{}`", m.provider, m.model);
    match m.provider.as_str() {
        "catalog" => catalog
            .llms
            .get(&m.model)
            .cloned()
            .ok_or_else(|| unresolved("model", &m.model, catalog.llms.keys().cloned())),
        "ollama" => {
            // `OLLAMA_HOST` first, as Ollama's own tools read it; the file overrides it
            let mut c = ruxiq_models::llm::OllamaConfig::from_env(&m.model)
                .map_err(|err| ConfigError::build(what.clone(), err))?;
            if let Some(u) = &m.base_url {
                c = c
                    .url(u)
                    .map_err(|err| ConfigError::build(what.clone(), err))?;
            }
            if let Some(h) = &m.host {
                c = c.host(h);
            }
            if let Some(p) = m.port {
                c = c.port(p);
            }
            if m.api_key.is_some() || m.api_key_env.is_some() {
                c = c.api_key(api_key(m, "OLLAMA_API_KEY")?);
            }
            Ok(Arc::new(
                ruxiq_models::llm::Ollama::new(c).map_err(|e| ConfigError::build(what, e))?,
            ))
        }
        #[cfg(feature = "openai")]
        "openai" => {
            let mut c =
                ruxiq_models::llm::OpenAIConfig::new(api_key(m, "OPENAI_API_KEY")?, &m.model);
            if let Some(u) = &m.base_url {
                c = c.base_url(u);
            }
            Ok(Arc::new(
                ruxiq_models::llm::OpenAI::new(c).map_err(|e| ConfigError::build(what, e))?,
            ))
        }
        #[cfg(feature = "gemini")]
        "gemini" => {
            use ruxiq_models::llm::{Gemini, GeminiConfig};
            let mut c = match &m.project {
                Some(project) => {
                    let tokens = ruxiq_models::gcp::default_credentials()
                        .map_err(|e| ConfigError::build(what.clone(), e))?;
                    let location = m.location.as_deref().unwrap_or("global");
                    GeminiConfig::vertex(project, location, &m.model, tokens)
                }
                None => {
                    let key = match api_key(m, "GEMINI_API_KEY") {
                        Ok(k) => k,
                        Err(e) => secret_env("GOOGLE_API_KEY").ok_or(e)?,
                    };
                    GeminiConfig::new(key, &m.model)
                }
            };
            if let Some(u) = &m.base_url {
                c = c.base_url(u);
            }
            Ok(Arc::new(
                Gemini::new(c).map_err(|e| ConfigError::build(what, e))?,
            ))
        }
        #[cfg(feature = "anthropic")]
        "anthropic" => {
            let mut c =
                ruxiq_models::llm::AnthropicConfig::new(api_key(m, "ANTHROPIC_API_KEY")?, &m.model);
            if let Some(u) = &m.base_url {
                c = c.base_url(u);
            }
            Ok(Arc::new(
                ruxiq_models::llm::Anthropic::new(c).map_err(|e| ConfigError::build(what, e))?,
            ))
        }
        other => match catalog.providers.get(other) {
            Some(factory) => factory(m).map_err(|e| ConfigError::build(what, e)),
            None if matches!(other, "openai" | "anthropic" | "gemini") => {
                Err(ConfigError::Unresolved(format!(
                    "provider `{other}` is not compiled in; enable the `{other}` feature of ruxiq-config"
                )))
            }
            None => Err(unresolved(
                "provider",
                other,
                ["ollama", "openai", "anthropic", "gemini", "catalog"]
                    .into_iter()
                    .map(String::from)
                    .chain(catalog.providers.keys().cloned()),
            )),
        },
    }
}

fn lookup<T: Clone>(kind: &str, name: &str, map: &BTreeMap<String, T>) -> Result<T> {
    map.get(name)
        .cloned()
        .ok_or_else(|| unresolved(kind, name, map.keys().cloned()))
}

/// Several context providers as one, in order. A provider that fails is logged and skipped.
struct ContextChain(Vec<(String, Arc<dyn ContextProvider>)>);

#[async_trait]
impl ContextProvider for ContextChain {
    async fn provide(
        &self,
        input: &str,
        principal: &Principal,
        run_id: &str,
    ) -> std::result::Result<Option<String>, String> {
        let mut parts = vec![];
        for (name, p) in &self.0 {
            match p.provide(input, principal, run_id).await {
                Ok(Some(text)) if !text.trim().is_empty() => parts.push(text),
                Ok(_) => {}
                Err(e) => {
                    tracing::warn!(provider = %name, error = %e, "context provider failed; continuing without it")
                }
            }
        }
        Ok((!parts.is_empty()).then(|| parts.join("\n\n")))
    }
}

fn risk(s: &str) -> Option<Risk> {
    match s {
        "none" => None,
        "safe" => Some(Risk::Safe),
        "sensitive" => Some(Risk::Sensitive),
        _ => Some(Risk::Dangerous),
    }
}

#[cfg(feature = "builtin-tools")]
async fn build_openapi(o: &OpenApiSpec, catalog: &Catalog) -> Result<Vec<Arc<dyn Tool>>> {
    use ruxiq_tools::EnvCredentials;
    use ruxiq_tools::builtin::OpenApiToolset;
    let what = || format!("the OpenAPI tools from `{}`", o.spec);
    let mut set = if o.spec.starts_with("https://") || o.spec.starts_with("http://") {
        OpenApiToolset::from_url(&o.spec).await
    } else {
        OpenApiToolset::from_file(&o.spec)
    }
    .map_err(|e| ConfigError::build(what(), e))?;
    if let Some(u) = &o.base_url {
        set = set.base_url(u);
    }
    if !o.only.is_empty() {
        set = set.only(o.only.clone());
    }
    if !o.exclude.is_empty() {
        set = set.exclude(o.exclude.clone());
    }
    if let Some(p) = &o.prefix {
        set = set.name_prefix(p);
    }
    if o.allow_private {
        set = set.allow_private_addresses();
    }
    if let Some(n) = o.max_bytes {
        set = set.max_bytes(n);
    }
    if let Some(s) = o.timeout_secs {
        set = set.timeout(Duration::from_secs(s));
    }
    match &o.credentials_provider {
        Some(n) => set = set.credentials(lookup("credential provider", n, &catalog.credentials)?),
        None if !o.credentials.is_empty() || !o.basic.is_empty() => {
            let mut env = EnvCredentials::new();
            for (scheme, var) in &o.credentials {
                env = env.token(scheme, var);
            }
            for (scheme, [user, password]) in &o.basic {
                env = env.basic(scheme, user, password);
            }
            set = set.credentials(Arc::new(env));
        }
        None => {}
    }
    set.tools().map_err(|e| ConfigError::build(what(), e))
}

fn new_registry(services: &Services) -> ToolRegistry {
    match &services.limits {
        Some(b) => ToolRegistry::with_limits(ruxiq_tools::RegistryConfig::default(), b.clone()),
        None => ToolRegistry::new(),
    }
}

async fn build_tools(
    name: &str,
    t: &ToolsSpec,
    catalog: &Catalog,
    services: &Services,
) -> Result<ToolRegistry> {
    let registry = new_registry(services);
    let add = |tool: Arc<dyn Tool>| {
        registry
            .register(tool)
            .map_err(|e| ConfigError::build(format!("the tools of agent `{name}`"), e))
    };
    for n in &t.use_ {
        add(catalog
            .tools
            .get(n)
            .cloned()
            .ok_or_else(|| unresolved("tool", n, catalog.tools.keys().cloned()))?)?;
    }
    #[cfg(feature = "builtin-tools")]
    {
        use ruxiq_tools::builtin::{HttpGetTool, ShellTool, file_tools, read_only_file_tools};
        if let Some(f) = &t.files {
            let tools = if f.writable {
                file_tools(&f.root)
            } else {
                read_only_file_tools(&f.root)
            }
            .map_err(|e| ConfigError::build(format!("file tools for `{}`", f.root), e))?;
            for tool in tools {
                add(tool)?;
            }
        }
        if let Some(h) = &t.http {
            let mut tool = HttpGetTool::new();
            if !h.hosts.is_empty() {
                tool = tool.allow_hosts(h.hosts.clone());
            }
            if let Some(b) = h.max_bytes {
                tool = tool.max_bytes(b);
            }
            add(Arc::new(tool))?;
        }
        for o in &t.openapi {
            for tool in build_openapi(o, catalog).await? {
                add(tool)?;
            }
        }
        if let Some(q) = &t.sql {
            let mut tool = ruxiq_tools::builtin::SqlTool::open(&q.path, q.writable)
                .map_err(|e| ConfigError::build(format!("the database `{}`", q.path), e))?;
            if let Some(n) = q.max_rows {
                tool = tool.max_rows(n);
            }
            if let Some(tables) = &q.tables {
                tool = tool.allow_tables(tables.clone());
            }
            for tool in ruxiq_tools::builtin::sql_tools(tool) {
                add(tool)?;
            }
        }
        if let Some(c) = &t.code {
            use ruxiq_tools::builtin::{CodeTool, sandbox::Limits};
            let mut limits = Limits::default();
            limits.network = c.network;
            if let Some(s) = c.timeout_secs {
                limits.timeout = Duration::from_secs(s);
            }
            if let Some(m) = c.memory_mb {
                limits.memory_mb = m;
            }
            for lang in &c.languages {
                let tool = match lang.as_str() {
                    "python" => CodeTool::python(),
                    "shell" => CodeTool::shell(),
                    _ => CodeTool::node(),
                };
                let tool = tool.limits(limits.clone());
                add(Arc::new(if c.allow_weak_isolation {
                    tool.allow_weak_isolation()
                } else {
                    tool
                }))?;
            }
        }
        if let Some(s) = &t.search {
            let mut tool = ruxiq_tools::builtin::SearchTool::new(
                ruxiq_tools::builtin::SearxngProvider::new(&s.searxng),
            );
            if let Some(n) = s.max_results {
                tool = tool.max_results(n);
            }
            add(Arc::new(tool))?;
        }
        if let Some(s) = &t.shell {
            let mut tool = ShellTool::new(s.allow.clone());
            if let Some(c) = &s.cwd {
                tool = tool.cwd(c);
            }
            if let Some(secs) = s.timeout_secs {
                tool = tool.timeout(Duration::from_secs(secs));
            }
            for (k, v) in &s.env {
                tool = tool.env(k, v);
            }
            tool = tool.inherit_env(s.inherit_env.iter().cloned());
            add(Arc::new(tool))?;
        }
    }
    #[cfg(not(feature = "builtin-tools"))]
    if t.files.is_some()
        || t.http.is_some()
        || t.shell.is_some()
        || t.sql.is_some()
        || t.code.is_some()
        || t.search.is_some()
    {
        return Err(ConfigError::Unresolved(
            "built-in tools are not compiled in; enable the `builtin-tools` feature of ruxiq-config"
                .into(),
        ));
    }
    #[cfg(feature = "mcp")]
    for m in &t.mcp {
        use ruxiq_mcp::{HttpTransport, McpClient, McpTool, StdioConfig, Transport};
        let what = format!("MCP server `{}`", m.name);
        let transport: Arc<dyn Transport> = match (&m.command, &m.url) {
            (Some(cmd), _) => {
                let mut c = StdioConfig::new(cmd, m.args.clone());
                for (k, v) in &m.env {
                    c = c.env(k, v);
                }
                if let Some(d) = &m.cwd {
                    c = c.cwd(d);
                }
                Arc::new(c.spawn().map_err(|e| ConfigError::build(&what, e))?)
            }
            (None, Some(url)) => {
                let mut h = HttpTransport::new(url);
                if let Some(var) = &m.bearer_token_env {
                    h = h.bearer_token(
                        &secret_env(var).ok_or_else(|| ConfigError::MissingEnv(var.clone()))?,
                    );
                }
                for (k, v) in &m.headers {
                    h = h.header(k, v);
                }
                Arc::new(h)
            }
            (None, None) => unreachable!("validated"),
        };
        let mut client = McpClient::connect(transport, "ruxiq")
            .await
            .map_err(|e| ConfigError::build(&what, e))?;
        if let Some(s) = m.timeout_secs {
            client = client.with_timeout(Duration::from_secs(s));
        }
        for tool in McpTool::all(Arc::new(client), &format!("{}__", m.name))
            .await
            .map_err(|e| ConfigError::build(&what, e))?
        {
            add(tool)?;
        }
    }
    #[cfg(not(feature = "mcp"))]
    if !t.mcp.is_empty() {
        return Err(ConfigError::Unresolved(
            "MCP is not compiled in; enable the `mcp` feature of ruxiq-config".into(),
        ));
    }
    Ok(registry)
}

fn build_policy(a: &ApprovalSpec) -> ApprovalPolicy {
    let mut p = ApprovalPolicy::new();
    for r in &a.require {
        p = p.require(r.clone());
    }
    for d in &a.deny {
        p = p.deny(d.tool.clone(), d.reason.clone());
    }
    for t in &a.allow {
        p = p.allow(t.clone());
    }
    if let Some(r) = &a.risk_threshold {
        p = p.risk_threshold(risk(r));
    }
    p
}

#[cfg(feature = "sec")]
fn build_guards(g: &GuardsSpec, services: &Services) -> Result<Vec<Arc<dyn ruxiq_agent::Guard>>> {
    use ruxiq_sec::*;
    let mut out: Vec<Arc<dyn ruxiq_agent::Guard>> = vec![];
    if let Some(r) = &g.rate_limit {
        let mut l = RequestLimiter::new(r.per_second, r.burst);
        if let Some(b) = &services.limits {
            l = l.backend(b.clone());
        }
        out.push(Arc::new(l));
    }
    if g.max_input_chars.is_some() || !g.ban.is_empty() {
        let mut c = ContentPolicy::new();
        if let Some(n) = g.max_input_chars {
            c = c.max_input_chars(n);
        }
        if !g.ban.is_empty() {
            let pats: Vec<&str> = g.ban.iter().map(String::as_str).collect();
            c = c.ban(&pats).map_err(|e| ConfigError::Invalid {
                path: "guards.ban".into(),
                message: e.to_string(),
            })?;
        }
        out.push(Arc::new(c));
    }
    if g.injection {
        out.push(Arc::new(InjectionGuard::new()));
    }
    if g.pii {
        out.push(Arc::new(PiiGuard::new()));
    }
    if g.allow_tools.is_some() || !g.deny_tools.is_empty() || !g.forbid_arguments.is_empty() {
        let mut p = ToolPolicy::new();
        if let Some(a) = &g.allow_tools {
            p = p.allow(a.clone());
        }
        p = p.deny(g.deny_tools.clone());
        for f in &g.forbid_arguments {
            p = p
                .forbid_argument(f.tool.clone(), &f.pattern, f.reason.clone())
                .map_err(|e| ConfigError::Invalid {
                    path: "guards.forbid_arguments".into(),
                    message: e.to_string(),
                })?;
        }
        out.push(Arc::new(p));
    }
    Ok(out)
}

async fn build_agent(
    key: &str,
    a: &AgentSpec,
    catalog: &Catalog,
    services: &Services,
) -> Result<Agent> {
    let what = format!("agent `{key}`");
    #[allow(unused_mut)] // reassigned only when caching is compiled in
    let mut llm = build_llm(&a.model, catalog).map_err(|e| match e {
        ConfigError::Build {
            what: model,
            message,
        } => ConfigError::build(&what, format!("{model}: {message}")),
        other => other,
    })?;
    #[cfg(feature = "cache")]
    if let Some(c) = &a.cache {
        use ruxiq_cache::{CacheWhen, CachedLlm, MemoryCache};
        let when = if c.when == "zero_temperature" {
            CacheWhen::ZeroTemperature
        } else {
            CacheWhen::Always
        };
        let cache: Arc<dyn ruxiq_cache::Cache> = match &services.cache {
            Some(shared) => shared.clone(),
            None => Arc::new(MemoryCache::new(c.max_entries)),
        };
        llm = Arc::new(CachedLlm::new(llm, cache, Duration::from_secs(c.ttl_secs)).when(when));
    }
    #[cfg(not(feature = "cache"))]
    if a.cache.is_some() {
        return Err(ConfigError::Unresolved(
            "caching is not compiled in; enable the `cache` feature of ruxiq-config".into(),
        ));
    }

    let system = match (&a.system_prompt, &a.system_prompt_file) {
        (Some(s), _) => s.clone(),
        (None, Some(f)) => tokio::fs::read_to_string(f)
            .await
            .map_err(|e| ConfigError::Io {
                path: f.clone(),
                message: e.to_string(),
            })?,
        (None, None) => String::new(),
    };
    let mut cfg = AgentConfig::default();
    cfg.name = a.name.clone().unwrap_or_else(|| key.to_string());
    cfg.system_prompt = system;
    cfg.temperature = a.model.temperature;
    cfg.max_output_tokens = a.model.max_tokens;
    // checked when the settings were loaded
    cfg.thinking = a.model.thinking.as_deref().and_then(|t| t.parse().ok());
    let l = &a.limits;
    macro_rules! set {
        ($($f:ident),*) => {$( if let Some(v) = l.$f { cfg.$f = v; } )*};
    }
    set!(
        max_steps,
        max_tool_calls,
        max_calls_per_step,
        parallel_tools,
        tool_concurrency,
        max_consecutive_tool_errors,
        max_identical_calls,
        stream,
        model_retries
    );
    cfg.max_total_tokens = l.max_total_tokens.or(cfg.max_total_tokens);
    cfg.max_cost = l.max_cost.or(cfg.max_cost);
    cfg.context_tokens = l.context_tokens.or(cfg.context_tokens);
    cfg.summarize_over = l.summarize_over.or(cfg.summarize_over);
    if let Some(s) = l.model_timeout_secs {
        cfg.model_timeout = Some(Duration::from_secs(s));
    }
    if let Some(n) = a.tools.max_tools
        && a.tools.selector.is_none()
    {
        cfg.max_tools = n;
    }

    cfg.output_key = a.output_key.clone();
    let registry = build_tools(key, &a.tools, catalog, services).await?;
    add_service_tools(key, a, &registry, services)?;
    let mut b = Agent::builder(llm)
        .config(cfg)
        .registry(registry)
        .approval_policy(build_policy(&a.approval));
    #[cfg(feature = "sec")]
    for g in build_guards(&a.guards, services)? {
        b = b.guard(g);
    }
    for n in &a.guards.use_ {
        b = b.guard(lookup("guard", n, &catalog.guards)?);
    }
    for n in &a.hooks {
        b = b.hook(lookup("hook", n, &catalog.hooks)?);
    }
    if let Some(n) = &a.approval.approver {
        b = b.approver(lookup("approver", n, &catalog.approvers)?);
    }
    if let Some(n) = &a.tools.selector {
        b = b.tool_selector(
            lookup("tool selector", n, &catalog.selectors)?,
            a.tools.max_tools.unwrap_or(8),
        );
    }
    let mut chain = a
        .context
        .iter()
        .map(|n| Ok((n.clone(), lookup("context provider", n, &catalog.contexts)?)))
        .collect::<Result<Vec<_>>>()?;
    #[cfg(feature = "memory")]
    if let (Some(m), Some(manager)) = (&a.memory, &services.memory)
        && m.recall
    {
        let mut ctx = ruxiq_agent::MemoryContext::new(manager.clone(), key);
        if let Some(n) = m.limit {
            ctx = ctx.limit(n);
        }
        chain.insert(0, ("memory".to_string(), Arc::new(ctx)));
    }
    match chain.len() {
        0 => {}
        1 => b = b.context_provider(chain.remove(0).1),
        _ => b = b.context_provider(Arc::new(ContextChain(chain))),
    }
    if let Some(r) = &a.limits.model_rate {
        let k = r
            .key
            .clone()
            .unwrap_or_else(|| format!("{}/{}", a.model.provider, a.model.model));
        b = b.model_rate_limit(k, r.per_second, r.burst);
    }
    if let Some(backend) = &services.limits {
        b = b.limits(backend.clone());
    }
    #[cfg(not(feature = "sec"))]
    if a.guards.pii
        || a.guards.injection
        || a.guards.allow_tools.is_some()
        || !a.guards.deny_tools.is_empty()
        || !a.guards.forbid_arguments.is_empty()
        || a.guards.max_input_chars.is_some()
        || !a.guards.ban.is_empty()
        || a.guards.rate_limit.is_some()
    {
        return Err(ConfigError::Unresolved(
            "guards are not compiled in; enable the `sec` feature of ruxiq-config".into(),
        ));
    }
    for o in &catalog.observers {
        b = b.observer(o.clone());
    }
    if let Some(store) = &catalog.run_store {
        b = b.run_store(store.clone());
    }
    b.build().map_err(|e| ConfigError::build(what, e))
}

// ---------------------------------------------------------------- workflows

enum Action {
    Tool { name: String, args: Value },
    Task { f: TaskFn, args: Value },
    Agent { agent: Arc<Agent>, input: String },
    Set(Value),
}

fn template_ctx(ctx: &Ctx, item: Option<Value>) -> Value {
    json!({"inputs": ctx.inputs, "nodes": ctx.outputs(), "item": item.unwrap_or(Value::Null)})
}

async fn run_action(
    action: &Action,
    registry: &ToolRegistry,
    ctx: &Ctx,
    item: Option<Value>,
) -> std::result::Result<Value, String> {
    let t = template_ctx(ctx, item);
    match action {
        Action::Set(v) => render_value(v, &t),
        Action::Task { f, args } => {
            let call = TaskCall {
                args: render_value(args, &t)?,
                inputs: t["inputs"].clone(),
                nodes: t["nodes"].clone(),
                run_id: ctx.run_id.clone(),
            };
            tokio::select! {
                r = f(call) => r,
                _ = ctx.cancel.cancelled() => Err("cancelled".into()),
            }
        }
        Action::Tool { name, args } => {
            let args = render_value(args, &t)?;
            let tctx = ToolContext::new(ctx.run_id.clone()).with_cancel(ctx.cancel.clone());
            let run = registry
                .execute(name, args, &tctx)
                .await
                .map_err(|e| e.to_string())?;
            Ok(serde_json::from_str(&run.text).unwrap_or(Value::String(run.text)))
        }
        Action::Agent { agent, input } => {
            let task = render_str(input, &t)?;
            let task = match task {
                Value::String(s) => s,
                other => other.to_string(),
            };
            let report = agent
                .run_with(task, RunOptions::default())
                .await
                .map_err(|e| e.to_string())?;
            if report.status != RunStatus::Completed {
                return Err(format!("the agent did not complete: {:?}", report.status));
            }
            Ok(
                json!({"text": report.output, "status": "completed", "tokens": report.usage.total_tokens}),
            )
        }
    }
}

fn build_workflow(
    name: &str,
    w: &WorkflowSpec,
    agents: &BTreeMap<String, Arc<Agent>>,
    registry: &ToolRegistry,
    catalog: &Catalog,
) -> Result<Workflow> {
    let mut wf = Workflow::new(name);
    if let Some(n) = w.max_parallel {
        wf = wf.max_parallel(n);
    }
    if w.compensate_on_failure {
        wf = wf.compensate_on_failure();
    }
    for n in &w.nodes {
        let action = if let Some(tool) = &n.tool {
            if registry.spec(tool).is_none() {
                return Err(unresolved(
                    &format!("tool (used by workflow `{name}`, node `{}`)", n.id),
                    tool,
                    registry.list().into_iter().map(|s| s.name),
                ));
            }
            Some(Action::Tool {
                name: tool.clone(),
                args: n.args.clone().unwrap_or_else(|| json!({})),
            })
        } else if let Some(task) = &n.task {
            let f = catalog.tasks.get(task).cloned().ok_or_else(|| {
                unresolved(
                    &format!("task (used by workflow `{name}`, node `{}`)", n.id),
                    task,
                    catalog.tasks.keys().cloned(),
                )
            })?;
            Some(Action::Task {
                f,
                args: n.args.clone().unwrap_or_else(|| json!({})),
            })
        } else if let Some(a) = &n.agent {
            let agent = agents.get(a).cloned().ok_or_else(|| {
                unresolved(
                    &format!("agent (used by workflow `{name}`, node `{}`)", n.id),
                    a,
                    agents.keys().cloned(),
                )
            })?;
            Some(Action::Agent {
                agent,
                input: n.input.clone().ok_or_else(|| ConfigError::Invalid {
                    path: format!("workflows.{name}.{}.input", n.id),
                    message: "an agent node needs `input`".into(),
                })?,
            })
        } else {
            n.set.clone().map(Action::Set)
        };

        let mut node = if let Some(prompt) = &n.approval {
            let prompt = prompt.clone();
            Node::approval(&n.id, move |ctx| {
                render_lossy(&prompt, &template_ctx(ctx, None))
            })
        } else {
            let action =
                Arc::new(action.expect("validated: one of tool, agent, task, approval, set"));
            let registry = registry.clone();
            if let Some(items) = &n.map {
                let items = items.clone();
                let item_action = action.clone();
                let registry2 = registry.clone();
                Node::map(
                    &n.id,
                    move |ctx| match render_str(&items, &template_ctx(ctx, None))? {
                        Value::Array(a) => Ok(a),
                        other => Err(format!("`map` must produce a list, got {other}")),
                    },
                    move |ctx, item| {
                        let (a, r) = (item_action.clone(), registry2.clone());
                        async move { run_action(&a, &r, &ctx, Some(item)).await }
                    },
                )
                .concurrency(n.concurrency.unwrap_or(4))
            } else {
                Node::task(&n.id, move |ctx| {
                    let (a, r) = (action.clone(), registry.clone());
                    async move { run_action(&a, &r, &ctx, None).await }
                })
            }
        };
        node = node.after(n.after.clone());
        if let Some(c) = &n.when {
            let c = c.clone();
            node = node.when(move |ctx| condition(&c, &template_ctx(ctx, None)));
        }
        if let Some(r) = &n.retry {
            node = node.retry(ruxiq_tools::RetryPolicy::exponential(
                r.attempts,
                Duration::from_millis(r.base_delay_ms.unwrap_or(500)),
            ));
        }
        if let Some(s) = n.timeout_secs {
            node = node.timeout(Duration::from_secs(s));
        }
        if n.allow_failure {
            node = node.allow_failure();
        }
        node = node.trigger(match n.trigger.as_deref() {
            Some("any_success") => TriggerRule::AnySuccess,
            Some("all_done") => TriggerRule::AllDone,
            _ => TriggerRule::AllSuccess,
        });
        wf = wf.node(node);
    }
    wf.validate()
        .map_err(|e| ConfigError::build(format!("workflow `{name}`"), e))?;
    Ok(wf)
}

/// The tools the services sections give an agent: memory tools, a `search_<name>` tool per knowledge base, and the
/// artifact tools.
#[allow(unused_variables)] // every service is optional at compile time
fn add_service_tools(
    key: &str,
    a: &AgentSpec,
    registry: &ToolRegistry,
    services: &Services,
) -> Result<()> {
    let what = || format!("the tools of agent `{key}`");
    #[allow(unused_mut)]
    let mut tools: Vec<Arc<dyn Tool>> = vec![];
    #[cfg(feature = "memory")]
    if let (Some(m), Some(manager)) = (&a.memory, &services.memory)
        && m.tools
    {
        tools.extend(ruxiq_memory::memory_tools(manager.clone(), key));
    }
    #[cfg(feature = "knowledge")]
    for name in &a.knowledge {
        let Some(kb) = services.knowledge.get(name) else {
            continue; // checked when the settings were loaded
        };
        let spec = &services.knowledge_specs[name];
        let description = spec.description.clone().unwrap_or_else(|| {
            format!("Searches the `{name}` knowledge base and returns the most relevant passages with their sources.")
        });
        let mut tool = kb.tool(format!("search_{name}"), description);
        if let Some(k) = spec.top_k {
            tool = tool.default_top_k(k);
        }
        tools.push(Arc::new(tool.into_agent_tool()));
    }
    #[cfg(feature = "sessions")]
    if a.artifacts {
        if services.artifacts.is_none() {
            return Err(ConfigError::Unresolved(format!(
                "agent `{key}` sets `artifacts = true` but there is no `[artifacts]` section"
            )));
        }
        tools.extend(ruxiq_session::artifact_tools());
    }
    #[cfg(not(feature = "sessions"))]
    if a.artifacts {
        return Err(ConfigError::Unresolved(
            "artifacts are not compiled in; enable the `sessions` feature of ruxiq-config".into(),
        ));
    }
    registry
        .register_all(tools)
        .map_err(|e| ConfigError::build(what(), e))
}
