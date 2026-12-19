//! The shared services a configuration can declare: memory, knowledge bases, the shared cache, shared limits,
//! sessions, artifacts and workflow state.
//!
//! Each is kept in PostgreSQL when `store.postgres` is set (your code passes the connected stores to the
//! [`Catalog`]; the `ruxiq` command line does), in the local file the section names, or in memory.

#[cfg(feature = "knowledge")]
use std::collections::BTreeMap;
use std::sync::Arc;

use ruxiq_tools::RateLimitBackend;
use ruxiq_workflow::StateStore;

use crate::build::Catalog;
use crate::error::{ConfigError, Result};
use crate::spec::Config;

/// What the services sections built, shared by every agent that uses them.
#[derive(Clone, Default)]
pub(crate) struct Services {
    #[cfg(feature = "memory")]
    pub(crate) memory: Option<Arc<ruxiq_memory::MemoryManager>>,
    #[cfg(feature = "knowledge")]
    pub(crate) knowledge: BTreeMap<String, Arc<ruxiq_rag::KnowledgeBase>>,
    #[cfg(feature = "knowledge")]
    pub(crate) knowledge_specs: BTreeMap<String, crate::spec::KnowledgeSpec>,
    #[cfg(feature = "cache")]
    pub(crate) cache: Option<Arc<dyn ruxiq_cache::Cache>>,
    pub(crate) limits: Option<Arc<dyn RateLimitBackend>>,
    #[cfg(feature = "sessions")]
    pub(crate) sessions: Option<Arc<dyn ruxiq_session::SessionStore>>,
    #[cfg(feature = "sessions")]
    pub(crate) artifacts: Option<Arc<dyn ruxiq_session::ArtifactStore>>,
    #[cfg(feature = "sessions")]
    pub(crate) auto_create: bool,
    pub(crate) workflow_store: Option<Arc<dyn StateStore>>,
}

fn needs_postgres(what: &str, method: &str) -> ConfigError {
    ConfigError::Unresolved(format!(
        "{what} lives in PostgreSQL (`store.postgres`): pass the connected store to `Catalog::{method}` (the `ruxiq` command line does this)"
    ))
}

#[allow(dead_code)] // unused when every service is compiled in
fn not_compiled(section: &str, feature: &str) -> ConfigError {
    ConfigError::Unresolved(format!(
        "`{section}` is not compiled in; enable the `{feature}` feature of ruxiq-config"
    ))
}

pub(crate) async fn build_services(cfg: &Config, catalog: &Catalog) -> Result<Services> {
    let postgres = cfg.store.as_ref().is_some_and(|s| s.postgres.is_some());
    #[allow(unused_mut)] // only the compiled-in services fill it
    let mut s = Services {
        #[cfg(feature = "sessions")]
        auto_create: cfg
            .sessions
            .as_ref()
            .and_then(|x| x.auto_create)
            .unwrap_or(true),
        ..Services::default()
    };

    // ---- limits
    if cfg.limits.as_ref().is_some_and(|l| l.shared) {
        s.limits = match &catalog.limits {
            Some(b) => Some(b.clone()),
            None if postgres => return Err(needs_postgres("`limits.shared`", "limits")),
            None => {
                return Err(ConfigError::Unresolved(
                    "`limits.shared` needs a shared backend: set `store.postgres`, or pass one to `Catalog::limits`".into(),
                ));
            }
        };
    }

    // ---- workflow state
    s.workflow_store = match (&catalog.workflow_store, cfg.store.as_ref()) {
        (Some(w), _) => Some(w.clone()),
        (None, Some(st)) if st.postgres.is_some() && !cfg.workflows.is_empty() => {
            return Err(needs_postgres("workflow state", "workflow_store"));
        }
        (None, Some(st)) if st.postgres.is_some() => None,
        (None, Some(st)) => match &st.workflows {
            Some(dir) => Some(Arc::new(
                ruxiq_workflow::FileStateStore::open(dir)
                    .await
                    .map_err(|e| {
                        ConfigError::build(format!("the workflow directory `{dir}`"), e)
                    })?,
            )),
            None => None,
        },
        (None, None) => None,
    };

    // ---- shared cache
    #[cfg(feature = "cache")]
    if let Some(c) = &cfg.cache {
        s.cache = Some(match &catalog.cache {
            Some(c) => c.clone(),
            None if postgres => return Err(needs_postgres("`[cache]`", "cache")),
            None => Arc::new(ruxiq_cache::MemoryCache::new(
                c.max_entries.unwrap_or(10_000),
            )),
        });
    }

    // ---- memory
    if let Some(m) = &cfg.memory {
        #[cfg(feature = "memory")]
        {
            let store: Arc<dyn ruxiq_memory::MemoryStore> = match (&catalog.memory_store, &m.sqlite)
            {
                (Some(st), _) => st.clone(),
                (None, _) if postgres => return Err(needs_postgres("`[memory]`", "memory_store")),
                (None, Some(path)) => Arc::new(
                    ruxiq_memory::SqliteStore::open(path)
                        .map_err(|e| ConfigError::build(format!("the memory file `{path}`"), e))?,
                ),
                (None, None) => Arc::new(ruxiq_memory::InMemoryStore::new()),
            };
            s.memory = Some(Arc::new(ruxiq_memory::MemoryManager::new(store)));
        }
        #[cfg(not(feature = "memory"))]
        {
            let _ = m;
            return Err(not_compiled("[memory]", "memory"));
        }
    }

    // ---- knowledge bases
    #[cfg(feature = "knowledge")]
    for (name, k) in &cfg.knowledge {
        s.knowledge.insert(
            name.clone(),
            Arc::new(build_knowledge(name, k, postgres, catalog)?),
        );
        s.knowledge_specs.insert(name.clone(), k.clone());
    }
    #[cfg(not(feature = "knowledge"))]
    if !cfg.knowledge.is_empty() {
        return Err(not_compiled("[knowledge]", "knowledge"));
    }

    // ---- sessions and artifacts
    #[cfg(feature = "sessions")]
    {
        if let Some(sess) = &cfg.sessions {
            s.sessions = Some(match (&catalog.sessions, &sess.sqlite) {
                (Some(st), _) => st.clone(),
                (None, _) if postgres => return Err(needs_postgres("`[sessions]`", "sessions")),
                (None, Some(path)) => {
                    Arc::new(ruxiq_session::SqliteSessions::open(path).map_err(|e| {
                        ConfigError::build(format!("the sessions file `{path}`"), e)
                    })?)
                }
                (None, None) => Arc::new(ruxiq_session::InMemorySessions::new()),
            });
        }
        if let Some(a) = &cfg.artifacts {
            s.artifacts = Some(build_artifacts(a, postgres, catalog)?);
        }
    }
    #[cfg(not(feature = "sessions"))]
    if cfg.sessions.is_some() || cfg.artifacts.is_some() {
        return Err(not_compiled("[sessions]/[artifacts]", "sessions"));
    }
    Ok(s)
}

#[cfg(feature = "sessions")]
fn build_artifacts(
    a: &crate::spec::ArtifactsSpec,
    postgres: bool,
    catalog: &Catalog,
) -> Result<Arc<dyn ruxiq_session::ArtifactStore>> {
    use ruxiq_session::{ArtifactStore, FsArtifacts, InMemoryArtifacts, LimitedArtifacts};
    let inner: Arc<dyn ArtifactStore> = match (&catalog.artifacts, &a.dir, &a.s3) {
        (Some(st), None, None) => st.clone(),
        (_, Some(dir), _) => Arc::new(FsArtifacts::new(dir)),
        (_, None, Some(s3)) => {
            #[cfg(feature = "s3")]
            {
                let mut b = ruxiq_session::S3Artifacts::new(&s3.bucket);
                if let Some(r) = &s3.region {
                    b = b.region(r);
                }
                if let Some(e) = &s3.endpoint {
                    b = b.endpoint(e);
                }
                if let Some(p) = &s3.prefix {
                    b = b.prefix(p);
                }
                if let Some(k) = &s3.kms_key {
                    b = b.kms_key(k);
                }
                Arc::new(
                    b.build().map_err(|e| {
                        ConfigError::build(format!("the S3 bucket `{}`", s3.bucket), e)
                    })?,
                )
            }
            #[cfg(not(feature = "s3"))]
            {
                let _ = s3;
                return Err(not_compiled("artifacts.s3", "s3"));
            }
        }
        (None, None, None) if postgres => return Err(needs_postgres("`[artifacts]`", "artifacts")),
        (None, None, None) => Arc::new(InMemoryArtifacts::new()),
    };
    let mut limited = LimitedArtifacts::new(inner);
    if let Some(n) = a.max_bytes {
        limited = limited.max_bytes(n);
    }
    if !a.allow.is_empty() {
        limited = limited.allow(a.allow.clone());
    }
    Ok(Arc::new(limited))
}

#[cfg(feature = "knowledge")]
fn build_knowledge(
    name: &str,
    k: &crate::spec::KnowledgeSpec,
    postgres: bool,
    catalog: &Catalog,
) -> Result<ruxiq_rag::KnowledgeBase> {
    use ruxiq_rag::{KeywordIndex, KnowledgeBase, VectorStore};
    let what = format!("knowledge base `{name}`");
    let embedder = build_embedder(&k.embedding, catalog).map_err(|e| match e {
        ConfigError::Build { message, .. } => ConfigError::build(&what, message),
        other => other,
    })?;
    let vectors: Arc<dyn VectorStore> = match (catalog.vector_stores.get(name), &k.sqlite) {
        (Some(v), _) => v.clone(),
        (None, _) if postgres => {
            return Err(needs_postgres(
                &format!("`knowledge.{name}`"),
                "vector_store",
            ));
        }
        (None, Some(path)) => Arc::new(
            ruxiq_rag::store::SqliteVectorStore::open(path)
                .map_err(|e| ConfigError::build(&what, e))?,
        ),
        (None, None) => Arc::new(ruxiq_rag::InMemoryVectorStore::new()),
    };
    let mut kb = KnowledgeBase::new(embedder, vectors).map_err(|e| ConfigError::build(&what, e))?;
    if k.hybrid {
        let index: Arc<dyn KeywordIndex> = match (catalog.keyword_indexes.get(name), &k.sqlite) {
            (Some(i), _) => i.clone(),
            (None, _) if postgres => {
                return Err(needs_postgres(
                    &format!("`knowledge.{name}.hybrid`"),
                    "keyword_index",
                ));
            }
            (None, Some(path)) => Arc::new(
                ruxiq_rag::keyword::SqliteKeywordIndex::open(path)
                    .map_err(|e| ConfigError::build(&what, e))?,
            ),
            (None, None) => Arc::new(ruxiq_rag::Bm25Index::default()),
        };
        kb = kb.with_hybrid_search(index);
    }
    Ok(kb)
}

#[cfg(feature = "knowledge")]
fn build_embedder(
    e: &crate::spec::EmbeddingSpec,
    catalog: &Catalog,
) -> Result<Arc<dyn ruxiq_models::embedding::EmbeddingModel>> {
    let what = format!("embedding model `{}/{}`", e.provider, e.model);
    let key = |default_env: &str| {
        let var = e.api_key_env.as_deref().unwrap_or(default_env);
        crate::build::secret_env(var).ok_or_else(|| {
            ConfigError::Unresolved(format!(
                "{what}: the environment variable `{var}` is not set (or is empty)"
            ))
        })
    };
    match e.provider.as_str() {
        "catalog" => catalog.embedders.get(&e.model).cloned().ok_or_else(|| {
            ConfigError::Unresolved(format!(
                "embedding model `{}` is not in the catalog; known: {}",
                e.model,
                catalog
                    .embedders
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        }),
        "ollama" => {
            // `OLLAMA_HOST` first, as Ollama's own tools read it; the file overrides it
            let mut c = ruxiq_models::llm::OllamaConfig::from_env(&e.model)
                .map_err(|err| ConfigError::build(&what, err))?;
            if let Some(u) = &e.base_url {
                c = c.url(u).map_err(|err| ConfigError::build(&what, err))?;
            }
            if let Some(h) = &e.host {
                c = c.host(h);
            }
            if let Some(p) = e.port {
                c = c.port(p);
            }
            if e.api_key_env.is_some() {
                c = c.api_key(key("OLLAMA_API_KEY")?);
            }
            let mut m = ruxiq_models::embedding::OllamaEmbedding::new(c)
                .map_err(|err| ConfigError::build(&what, err))?;
            if let Some(d) = e.dimensions {
                m = m.dimensions(d);
            }
            Ok(Arc::new(m))
        }
        #[cfg(feature = "openai")]
        "openai" => {
            let mut c = ruxiq_models::llm::OpenAIConfig::new(key("OPENAI_API_KEY")?, &e.model);
            if let Some(u) = &e.base_url {
                c = c.base_url(u);
            }
            let mut m = ruxiq_models::embedding::OpenAiEmbedding::new(c)
                .map_err(|err| ConfigError::build(&what, err))?;
            if let Some(d) = e.dimensions {
                m = m.dimensions(d);
            }
            Ok(Arc::new(m))
        }
        #[cfg(feature = "gemini")]
        "gemini" => {
            let k = key("GEMINI_API_KEY")
                .or_else(|err| crate::build::secret_env("GOOGLE_API_KEY").ok_or(err))?;
            let mut c = ruxiq_models::llm::GeminiConfig::new(k, &e.model);
            if let Some(u) = &e.base_url {
                c = c.base_url(u);
            }
            let mut m = ruxiq_models::embedding::GeminiEmbedding::new(c)
                .map_err(|err| ConfigError::build(&what, err))?;
            if let Some(d) = e.dimensions {
                m = m.dimensions(d);
            }
            Ok(Arc::new(m))
        }
        other if other == "openai" || other == "gemini" => Err(ConfigError::Unresolved(format!(
            "provider `{other}` is not compiled in; enable the `{other}` feature of ruxiq-config"
        ))),
        other => Err(ConfigError::Unresolved(format!(
            "`{other}` is not an embedding provider; use ollama, openai, gemini or catalog"
        ))),
    }
}

/// The loader for one `knowledge.<name>.sources` entry.
#[cfg(feature = "knowledge")]
pub(crate) fn loader(
    source: &str,
) -> std::result::Result<Box<dyn ruxiq_rag::loader::Loader>, String> {
    if let Some(rest) = source.strip_prefix("s3://") {
        #[cfg(feature = "s3")]
        {
            let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
            let mut l = ruxiq_rag::loader::S3Loader::new(bucket).prefix(prefix);
            if let Ok(endpoint) = std::env::var("AWS_ENDPOINT_URL") {
                l = l.endpoint(endpoint);
            }
            return Ok(Box::new(l.build().map_err(|e| e.to_string())?));
        }
        #[cfg(not(feature = "s3"))]
        {
            let _ = rest;
            return Err("`s3://` sources need the `s3` feature of ruxiq-config".into());
        }
    }
    if source.contains("://") {
        return Err("a source is a local path or `s3://bucket/prefix`".into());
    }
    Ok(Box::new(ruxiq_rag::loader::FileSystemLoader::new(source)))
}
