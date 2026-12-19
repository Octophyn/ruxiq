use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_models::embedding::EmbeddingModel;
use ruxiq_models::error::ModelError;
use ruxiq_models::llm::LLM;
use ruxiq_models::prompt::{Prompt, Reasoning};
use ruxiq_models::response::{ChatResponse, ChatStream, FinishReason, StreamChunk, TokenUsage};
use ruxiq_models::tool::ToolCall;
use serde_json::{Value, json};
use tokio::time::Instant;

use crate::cache::{Cache, Flight};
use crate::key::{Scope, canonical, key};

/// Which requests may be answered from the cache.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CacheWhen {
    /// Every request.
    Always,
    /// Only requests with temperature set to 0: the same input should give the same answer anyway.
    ZeroTemperature,
    /// Only requests with a temperature set and at most this.
    TemperatureAtMost(f64),
}

impl CacheWhen {
    fn allows(self, t: Option<f64>) -> bool {
        match self {
            CacheWhen::Always => true,
            CacheWhen::ZeroTemperature => t == Some(0.0),
            CacheWhen::TemperatureAtMost(max) => t.is_some_and(|t| t <= max),
        }
    }
}

/// Answers questions that are *close to* ones already answered, using embeddings.
#[derive(Clone)]
pub struct Semantic {
    /// Embeds the question for the similarity comparison.
    pub embedder: Arc<dyn EmbeddingModel>,
    /// Cosine similarity at or above which a stored answer is reused (e.g. 0.95). Set it high:
    /// a wrong reuse is worse than a miss.
    pub threshold: f32,
    /// Most questions kept for similarity matching; the oldest are dropped first.
    pub max_entries: usize,
}

struct SemEntry {
    scope: String,
    context: String,
    embedding: Vec<f32>,
    response: Value,
    expires: Option<Instant>,
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut d, mut na, mut nb) = (0f32, 0f32, 0f32);
    for (x, y) in a.iter().zip(b) {
        d += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        d / (na.sqrt() * nb.sqrt())
    }
}

fn to_json(r: &ChatResponse) -> Value {
    json!({
        "text": r.text,
        "model": r.model,
        "usage": r.usage,
        "tool_calls": r.tool_calls,
        "reasoning": r.reasoning,
        "finish_reason": r.finish_reason,
        "provider_data": r.provider_data,
    })
}

fn from_json(v: &Value) -> Option<ChatResponse> {
    let usage = serde_json::from_value::<TokenUsage>(v["usage"].clone()).ok()?;
    let tool_calls = serde_json::from_value::<Vec<ToolCall>>(v["tool_calls"].clone()).ok()?;
    // entries written before reasoning was cached simply have none
    let reasoning =
        serde_json::from_value::<Vec<Reasoning>>(v["reasoning"].clone()).unwrap_or_default();
    let mut r = ChatResponse::new(v["text"].as_str()?, v["model"].as_str()?)
        .with_usage(usage)
        .with_tool_calls(tool_calls)
        .with_reasoning(reasoning);
    if let Ok(Some(f)) = serde_json::from_value::<Option<FinishReason>>(v["finish_reason"].clone())
    {
        r = r.with_finish_reason(f);
    }
    if let Some(d) = v.get("provider_data").filter(|d| !d.is_null()) {
        r = r.with_provider_data(d.clone());
    }
    Some(r)
}

/// A model with a response cache in front.
///
/// An exact repeat of a request (same model, instructions, tools, conversation and sampling
/// settings) is answered from the cache. With [`semantic`](Self::semantic), a request whose final
/// question is *similar* to an earlier one in the same context is answered too. Identical
/// concurrent requests share one model call. Responses are cached under the [`Scope`] you set, so
/// build one `CachedLlm` per tenant (or user) if answers must not be shared.
///
/// Streaming calls are passed through (a cached answer is replayed as a single chunk, but streams are not recorded).
pub struct CachedLlm {
    inner: Arc<dyn LLM>,
    cache: Arc<dyn Cache>,
    flight: Flight,
    scope: Scope,
    ttl: Option<Duration>,
    when: CacheWhen,
    semantic: Option<Semantic>,
    sem_entries: Mutex<Vec<SemEntry>>,
    sem_hits: std::sync::atomic::AtomicU64,
}

impl CachedLlm {
    /// Caches `inner`'s answers in `cache` for `ttl`, shared globally and for every request until `scope` and `when` say otherwise.
    pub fn new(inner: Arc<dyn LLM>, cache: Arc<dyn Cache>, ttl: Duration) -> Self {
        Self {
            inner,
            cache,
            flight: Flight::new(),
            scope: Scope::global(),
            ttl: Some(ttl),
            when: CacheWhen::Always,
            semantic: None,
            sem_entries: Mutex::new(vec![]),
            sem_hits: Default::default(),
        }
    }

    /// Who answers may be shared with (default: everyone).
    pub fn scope(mut self, scope: Scope) -> Self {
        self.scope = scope;
        self
    }

    /// Which requests are cached (default: all).
    pub fn when(mut self, when: CacheWhen) -> Self {
        self.when = when;
        self
    }

    /// Also reuses answers to questions similar to an earlier one.
    pub fn semantic(mut self, s: Semantic) -> Self {
        self.semantic = Some(s);
        self
    }

    /// How many requests the semantic layer answered.
    pub fn semantic_hits(&self) -> u64 {
        self.sem_hits.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Everything about the request except its final user text.
    fn context_key(&self, p: &Prompt) -> String {
        let history: Vec<_> = p
            .history
            .iter()
            .map(|m| json!([m.role, m.content, m.tool_calls, m.tool_call_id]))
            .collect();
        canonical(&json!({
            "provider": self.inner.provider(), "model": self.inner.model(),
            "system": p.prompt_config.system_prompt, "temperature": p.prompt_config.temperature, "max_tokens": p.prompt_config.max_tokens,
            "tools": p.tools, "history": history,
        }))
    }

    fn exact_key(&self, kind: &str, p: &Prompt, extra: &str) -> String {
        key(
            &format!("llm:{kind}"),
            &self.scope,
            &[&self.context_key(p), &p.text, extra],
        )
    }

    /// The text a semantic comparison is about: the last user message (the prompt text, or else the last user turn).
    fn question(p: &Prompt) -> Option<String> {
        if !p.text.trim().is_empty() {
            return Some(p.text.clone());
        }
        p.history
            .iter()
            .rev()
            .find(|m| m.role == ruxiq_models::prompt::Role::User)
            .map(|m| m.content.clone())
    }

    /// The prompt without its final user question, for comparing contexts.
    fn context_without_question(&self, p: &Prompt) -> String {
        let mut q = p.clone();
        if q.text.trim().is_empty()
            && let Some(i) = q
                .history
                .iter()
                .rposition(|m| m.role == ruxiq_models::prompt::Role::User)
        {
            q.history.truncate(i);
        }
        q.text.clear();
        self.context_key(&q)
    }

    async fn semantic_lookup(&self, p: &Prompt, emb: &[f32]) -> Option<ChatResponse> {
        let s = self.semantic.as_ref()?;
        let (ctx, scope) = (self.context_without_question(p), self.scope.path());
        let now = Instant::now();
        let entries = self.sem_entries.lock().unwrap_or_else(|e| e.into_inner());
        entries
            .iter()
            .filter(|e| e.scope == scope && e.context == ctx && e.expires.is_none_or(|t| t > now))
            .map(|e| (cosine(emb, &e.embedding), e))
            .filter(|(sim, _)| *sim >= s.threshold)
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .and_then(|(_, e)| from_json(&e.response))
    }

    fn semantic_store(&self, p: &Prompt, emb: Vec<f32>, resp: &ChatResponse) {
        let Some(s) = &self.semantic else { return };
        let mut entries = self.sem_entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.push(SemEntry {
            scope: self.scope.path(),
            context: self.context_without_question(p),
            embedding: emb,
            response: to_json(resp),
            expires: self.ttl.map(|t| Instant::now() + t),
        });
        let over = entries.len().saturating_sub(s.max_entries.max(1));
        entries.drain(..over);
    }

    async fn cached_run(
        &self,
        kind: &str,
        prompt: Prompt,
        extra: String,
        schema: Option<Value>,
    ) -> Result<ChatResponse, ModelError> {
        if !self.when.allows(prompt.prompt_config.temperature) {
            return self.call(kind, prompt, schema).await;
        }
        // similar question, same context
        let mut embedding = None;
        if kind == "run"
            && let (Some(s), Some(q)) = (&self.semantic, Self::question(&prompt))
        {
            // an embedding failure only costs the semantic shortcut
            if let Ok(e) = s.embedder.embed(&q).await {
                if let Some(hit) = self.semantic_lookup(&prompt, &e).await {
                    self.sem_hits
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return Ok(hit);
                }
                embedding = Some(e);
            }
        }
        let k = self.exact_key(kind, &prompt, &extra);
        let p2 = prompt.clone();
        let (value, _) = self
            .flight
            .get_or_compute(self.cache.as_ref(), &k, self.ttl, || async {
                self.call(kind, p2, schema).await.map(|r| to_json(&r))
            })
            .await?;
        let resp = from_json(&value).ok_or_else(|| ModelError::Provider {
            status: None,
            message: "a cached response could not be read".into(),
        })?;
        if let Some(e) = embedding {
            self.semantic_store(&prompt, e, &resp);
        }
        Ok(resp)
    }

    async fn call(
        &self,
        kind: &str,
        prompt: Prompt,
        schema: Option<Value>,
    ) -> Result<ChatResponse, ModelError> {
        match (kind, schema) {
            ("json", Some(s)) => self.inner.run_json(prompt, s).await,
            _ => self.inner.run(prompt).await,
        }
    }

    /// Drops everything cached by this model's scope.
    pub async fn clear(&self) -> usize {
        self.sem_entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.cache
            .invalidate_prefix(&format!("llm:run/{}/", self.scope.path()))
            .await
            + self
                .cache
                .invalidate_prefix(&format!("llm:json/{}/", self.scope.path()))
                .await
    }
}

#[async_trait]
impl LLM for CachedLlm {
    fn provider(&self) -> &str {
        self.inner.provider()
    }

    fn model(&self) -> &str {
        self.inner.model()
    }

    async fn run(&self, prompt: Prompt) -> Result<ChatResponse, ModelError> {
        self.cached_run("run", prompt, String::new(), None).await
    }

    async fn stream(&self, prompt: Prompt) -> Result<ChatStream, ModelError> {
        if self.when.allows(prompt.prompt_config.temperature)
            && let Some(v) = self.cache.peek(&self.exact_key("run", &prompt, "")).await
            && let Some(r) = from_json(&v)
        {
            let mut chunk = StreamChunk::done(Some(r.usage))
                .with_tool_calls(r.tool_calls.clone())
                .with_reasoning(r.reasoning.clone());
            chunk = chunk.with_text(r.text.clone());
            if let Some(f) = r.finish_reason.clone() {
                chunk = chunk.with_finish_reason(f);
            }
            if let Some(d) = r.provider_data.clone() {
                chunk = chunk.with_provider_data(d);
            }
            return Ok(Box::pin(futures_util::stream::iter(vec![Ok(chunk)])));
        }
        self.inner.stream(prompt).await
    }

    async fn run_json(&self, prompt: Prompt, schema: Value) -> Result<ChatResponse, ModelError> {
        let extra = canonical(&schema);
        self.cached_run("json", prompt, extra, Some(schema)).await
    }
}
