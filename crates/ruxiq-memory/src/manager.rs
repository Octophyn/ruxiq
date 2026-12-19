use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use regex::Regex;
use ruxiq_models::embedding::EmbeddingModel;
use serde::Serialize;

use crate::access::Caller;
use crate::audit::{AuditEvent, AuditSink};
use crate::error::{MemoryError, Result};
use crate::intel::{ContradictionDetector, Summarizer};
use crate::model::{Clock, Kind, Memory, NewMemory, Scope, SystemClock, Tier, UnixSeconds};
use crate::store::MemoryStore;

/// Tunable behaviour. The defaults suit a conversational assistant.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MemoryConfig {
    /// Seconds for recency to halve, per tier.
    pub half_life_working: u64,
    /// Short-term half-life (default one day).
    pub half_life_short: u64,
    /// Long-term half-life (default 30 days).
    pub half_life_long: u64,
    /// Lifetime given to new memories of a tier when they set none. `None` keeps them forever.
    pub ttl_working: Option<u64>,
    /// Short-term lifetime (default one day).
    pub ttl_short: Option<u64>,
    /// Long-term lifetime (default forever).
    pub ttl_long: Option<u64>,
    /// Weight of relevance in the recall score (default 0.6).
    pub w_relevance: f32,
    /// Weight of recency (default 0.2).
    pub w_recency: f32,
    /// Weight of importance (default 0.2).
    pub w_importance: f32,
    /// Memories less relevant than this are never recalled.
    pub min_relevance: f32,
    /// At or above this similarity a new memory is merged into an existing one.
    pub dedup_similarity: f32,
    /// At or above this similarity an existing memory is checked for contradiction.
    pub contradiction_similarity: f32,
    /// Memories whose strength (importance × confidence × recency) falls below this are pruned by `sweep`.
    pub prune_below: f32,
    /// Longest text accepted (default 4000 characters).
    pub max_text_chars: usize,
    /// Importance gained each time a memory is recalled.
    pub reinforce: f32,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            half_life_working: 3600,
            half_life_short: 86_400,
            half_life_long: 30 * 86_400,
            ttl_working: Some(3600),
            ttl_short: Some(86_400),
            ttl_long: None,
            w_relevance: 0.6,
            w_recency: 0.2,
            w_importance: 0.2,
            min_relevance: 0.15,
            dedup_similarity: 0.92,
            contradiction_similarity: 0.6,
            prune_below: 0.02,
            max_text_chars: 4000,
            reinforce: 0.05,
        }
    }
}

/// What remembering did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Outcome {
    /// Stored a new memory.
    Created,
    /// Matched an existing memory, which was reinforced instead of duplicated.
    Merged,
}

/// The result of remembering.
#[derive(Debug, Clone, Serialize)]
pub struct Remembered {
    /// The memory's id (the existing one when merged).
    pub id: String,
    /// What happened.
    pub outcome: Outcome,
    /// Older memories this one replaced because they contradicted it.
    pub superseded: Vec<String>,
}

/// What to recall.
#[derive(Debug, Clone, Default)]
pub struct RecallQuery {
    /// What to look for.
    pub text: String,
    /// Most memories to return.
    pub limit: usize,
    /// Only these kinds (all when empty).
    pub kinds: Vec<Kind>,
    /// Only these tiers (all when empty).
    pub tiers: Vec<Tier>,
    /// Only these scopes (all the caller can see when empty).
    pub scopes: Vec<Scope>,
}

impl RecallQuery {
    /// Looks for `text`, returning up to 5 memories.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            limit: 5,
            ..Default::default()
        }
    }
    /// Returns up to `n` memories.
    pub fn limit(mut self, n: usize) -> Self {
        self.limit = n.max(1);
        self
    }
    /// Adds a kind to look in.
    pub fn kind(mut self, k: Kind) -> Self {
        self.kinds.push(k);
        self
    }
    /// Adds a tier to look in.
    pub fn tier(mut self, t: Tier) -> Self {
        self.tiers.push(t);
        self
    }
    /// Adds a scope to look in.
    pub fn scope(mut self, s: Scope) -> Self {
        self.scopes.push(s);
        self
    }
}

/// A recalled memory with its score.
#[derive(Debug, Clone)]
pub struct Recalled {
    /// Without its embedding.
    pub memory: Memory,
    /// The combined score of relevance, recency and importance.
    pub score: f32,
    /// How well it matches the query, 0 to 1.
    pub relevance: f32,
}

/// What a sweep removed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SweepReport {
    /// Memories past their lifetime.
    pub expired: usize,
    /// Memories too weak to keep.
    pub pruned: usize,
}

/// Changes to a memory; `None` leaves a field alone.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Update {
    /// New text.
    pub text: Option<String>,
    /// New importance, 0 to 1.
    pub importance: Option<f32>,
    /// New confidence, 0 to 1.
    pub confidence: Option<f32>,
    /// Pins or unpins it.
    pub pinned: Option<bool>,
}

/// The result of consolidating.
#[derive(Debug, Clone)]
pub struct Consolidated {
    /// The new summary memory.
    pub summary_id: String,
    /// How many memories it replaced.
    pub merged: usize,
}

/// Stores, ranks, ages and governs memories.
pub struct MemoryManager {
    store: Arc<dyn MemoryStore>,
    embedder: Option<Arc<dyn EmbeddingModel>>,
    clock: Arc<dyn Clock>,
    config: MemoryConfig,
    audit: Option<Arc<dyn AuditSink>>,
    detector: Option<Arc<dyn ContradictionDetector>>,
    redactors: Vec<(Regex, String)>,
    seq: AtomicU64,
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0f32, 0f32, 0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn tokens(s: &str) -> std::collections::HashSet<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 1)
        .map(str::to_lowercase)
        .collect()
}

fn jaccard(a: &str, b: &str) -> f32 {
    let (x, y) = (tokens(a), tokens(b));
    if x.is_empty() || y.is_empty() {
        return 0.0;
    }
    x.intersection(&y).count() as f32 / x.union(&y).count() as f32
}

impl MemoryManager {
    /// A manager over `store` with default settings, no embedder (word overlap for relevance) and no audit.
    pub fn new(store: Arc<dyn MemoryStore>) -> Self {
        Self {
            store,
            embedder: None,
            clock: Arc::new(SystemClock),
            config: MemoryConfig::default(),
            audit: None,
            detector: None,
            redactors: vec![],
            seq: AtomicU64::new(0),
        }
    }

    /// With an embedder, relevance is semantic; without, it is word overlap.
    pub fn embedder(mut self, e: Arc<dyn EmbeddingModel>) -> Self {
        self.embedder = Some(e);
        self
    }
    /// Uses this clock instead of the system clock.
    pub fn clock(mut self, c: Arc<dyn Clock>) -> Self {
        self.clock = c;
        self
    }
    /// Replaces the settings.
    pub fn config(mut self, c: MemoryConfig) -> Self {
        self.config = c;
        self
    }
    /// Records every operation to `a`.
    pub fn audit(mut self, a: Arc<dyn AuditSink>) -> Self {
        self.audit = Some(a);
        self
    }
    /// Checks new memories against similar old ones and supersedes those they contradict.
    pub fn contradiction_detector(mut self, d: Arc<dyn ContradictionDetector>) -> Self {
        self.detector = Some(d);
        self
    }

    /// Replaces text matching `pattern` before anything is stored (privacy policy).
    pub fn redact(mut self, pattern: &str, replacement: impl Into<String>) -> Result<Self> {
        let re = Regex::new(pattern)
            .map_err(|e| MemoryError::Invalid(format!("bad redaction pattern: {e}")))?;
        self.redactors.push((re, replacement.into()));
        Ok(self)
    }

    /// Redacts email addresses and card-like digit runs.
    pub fn redact_common_pii(self) -> Self {
        self.redact(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[email]")
            .and_then(|m| m.redact(r"\b(?:\d[ -]?){13,19}\b", "[number]"))
            .expect("built-in patterns are valid")
    }

    fn now(&self) -> UnixSeconds {
        self.clock.now()
    }

    fn log(
        &self,
        operation: &'static str,
        caller: &Caller,
        memory_id: Option<&str>,
        detail: impl Into<String>,
    ) {
        if let Some(a) = &self.audit {
            a.record(AuditEvent {
                at: self.now(),
                operation,
                tenant: caller.tenant.clone(),
                actor: caller.actor(),
                memory_id: memory_id.map(String::from),
                detail: detail.into(),
            });
        }
    }

    fn new_id(&self) -> String {
        format!(
            "mem_{:x}_{}",
            self.now(),
            self.seq.fetch_add(1, Ordering::Relaxed)
        ) + &format!(
            "{:x}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        )
    }

    fn clean(&self, text: &str) -> Result<String> {
        let mut t = text.trim().to_string();
        for (re, rep) in &self.redactors {
            t = re.replace_all(&t, rep.as_str()).into_owned();
        }
        if t.is_empty() {
            return Err(MemoryError::Invalid("the memory text is empty".into()));
        }
        if t.chars().count() > self.config.max_text_chars {
            return Err(MemoryError::Invalid(format!(
                "the memory is longer than {} characters",
                self.config.max_text_chars
            )));
        }
        Ok(t)
    }

    async fn embed(&self, text: &str) -> Result<Option<Vec<f32>>> {
        match &self.embedder {
            Some(e) => Ok(Some(e.embed(text).await?)),
            None => Ok(None),
        }
    }

    /// A recall query, embedded the way the model wants queries (memories are embedded as documents).
    async fn embed_query(&self, text: &str) -> Result<Option<Vec<f32>>> {
        match &self.embedder {
            Some(e) => Ok(Some(e.embed_query(text).await?)),
            None => Ok(None),
        }
    }

    fn similarity(&self, m: &Memory, text: &str, emb: Option<&[f32]>) -> f32 {
        match (emb, m.embedding.as_deref()) {
            (Some(q), Some(e)) => cosine(q, e).max(0.0),
            _ => jaccard(text, &m.text),
        }
    }

    fn half_life(&self, tier: Tier) -> f32 {
        (match tier {
            Tier::Working => self.config.half_life_working,
            Tier::ShortTerm => self.config.half_life_short,
            Tier::LongTerm => self.config.half_life_long,
        }) as f32
    }

    fn recency(&self, m: &Memory, now: UnixSeconds) -> f32 {
        if m.pinned {
            return 1.0;
        }
        let age = now.saturating_sub(m.last_accessed.max(m.updated_at)) as f32;
        0.5f32.powf(age / self.half_life(m.tier).max(1.0))
    }

    fn expired(m: &Memory, now: UnixSeconds) -> bool {
        !m.pinned && m.expires_at.is_some_and(|e| e <= now)
    }

    fn default_ttl(&self, tier: Tier) -> Option<u64> {
        match tier {
            Tier::Working => self.config.ttl_working,
            Tier::ShortTerm => self.config.ttl_short,
            Tier::LongTerm => self.config.ttl_long,
        }
    }

    /// Stores a memory, merging it into a near-identical one and replacing any it contradicts.
    pub async fn remember(&self, caller: &Caller, new: NewMemory) -> Result<Remembered> {
        if !caller.can_write_scope(&new.scope) {
            return Err(MemoryError::Denied(format!(
                "not allowed to write to scope {:?}",
                new.scope
            )));
        }
        let text = self.clean(&new.text)?;
        let embedding = self.embed(&text).await?;
        let now = self.now();
        let existing: Vec<Memory> = self
            .store
            .list_scopes(&caller.tenant, std::slice::from_ref(&new.scope))
            .await?
            .into_iter()
            .filter(|m| m.is_active() && m.scope == new.scope && !Self::expired(m, now))
            .collect();

        // an equivalent memory is reinforced rather than duplicated
        let duplicate = existing.iter().find(|m| {
            let same_text = m.text.trim().eq_ignore_ascii_case(&text);
            same_text
                || (embedding.is_some()
                    && self.similarity(m, &text, embedding.as_deref())
                        >= self.config.dedup_similarity)
        });
        if let Some(dup) = duplicate {
            let mut m = dup.clone();
            m.importance = m.importance.max(new.importance);
            m.confidence = m.confidence.max(new.confidence);
            m.updated_at = now;
            m.pinned |= new.pinned;
            if let (Some(ttl), Some(_)) = (new.ttl_secs, m.expires_at) {
                m.expires_at = m.expires_at.map(|e| e.max(now + ttl));
            }
            let id = m.id.clone();
            self.store.put(m).await?;
            self.log("merge", caller, Some(&id), "duplicate reinforced");
            return Ok(Remembered {
                id,
                outcome: Outcome::Merged,
                superseded: vec![],
            });
        }

        let id = self.new_id();
        let mut superseded = vec![];
        if let Some(detector) = &self.detector {
            for old in &existing {
                if self.similarity(old, &text, embedding.as_deref())
                    < self.config.contradiction_similarity
                {
                    continue;
                }
                // a failed check must not lose what the user said: keep both and say so
                let contradicts = match detector.contradicts(&text, &old.text).await {
                    Ok(c) => c,
                    Err(e) => {
                        tracing::warn!(memory = %old.id, error = %e, "the contradiction check failed; keeping both memories");
                        self.log(
                            "contradiction_check_failed",
                            caller,
                            Some(&old.id),
                            e.to_string(),
                        );
                        false
                    }
                };
                if contradicts {
                    let mut o = old.clone();
                    o.superseded_by = Some(id.clone());
                    o.confidence *= 0.5;
                    self.store.put(o).await?;
                    self.log(
                        "supersede",
                        caller,
                        Some(&old.id),
                        format!("replaced by {id}"),
                    );
                    superseded.push(old.id.clone());
                }
            }
        }

        let ttl = new.ttl_secs.or_else(|| self.default_ttl(new.tier));
        let memory = Memory {
            id: id.clone(),
            tenant: caller.tenant.clone(),
            scope: new.scope,
            kind: new.kind,
            tier: new.tier,
            text,
            metadata: new.metadata,
            importance: new.importance.clamp(0.0, 1.0),
            confidence: new.confidence.clamp(0.0, 1.0),
            created_at: now,
            updated_at: now,
            last_accessed: now,
            access_count: 0,
            expires_at: if new.pinned {
                None
            } else {
                ttl.map(|t| now + t)
            },
            pinned: new.pinned,
            superseded_by: None,
            embedding,
            author: Some(caller.actor()),
        };
        self.store.put(memory).await?;
        self.log("remember", caller, Some(&id), "created");
        Ok(Remembered {
            id,
            outcome: Outcome::Created,
            superseded,
        })
    }

    /// The memories most useful for `query`: relevant, recent, important and trusted.
    pub async fn recall(&self, caller: &Caller, query: RecallQuery) -> Result<Vec<Recalled>> {
        let now = self.now();
        let q_emb = self.embed_query(&query.text).await?;
        let c = &self.config;
        let total_w = (c.w_relevance + c.w_recency + c.w_importance).max(f32::EPSILON);
        let candidates = match caller.readable_scopes() {
            Some(scopes) => self.store.list_scopes(&caller.tenant, &scopes).await?,
            None => self.store.list(&caller.tenant).await?,
        };
        let mut scored: Vec<Recalled> = candidates
            .into_iter()
            .filter(|m| {
                m.is_active()
                    && !Self::expired(m, now)
                    && caller.can_read(m)
                    && (query.kinds.is_empty() || query.kinds.contains(&m.kind))
                    && (query.tiers.is_empty() || query.tiers.contains(&m.tier))
                    && (query.scopes.is_empty() || query.scopes.contains(&m.scope))
            })
            .filter_map(|m| {
                let relevance = self.similarity(&m, &query.text, q_emb.as_deref());
                if relevance < c.min_relevance {
                    return None;
                }
                let score = (c.w_relevance * relevance
                    + c.w_recency * self.recency(&m, now)
                    + c.w_importance * m.importance)
                    / total_w
                    * m.confidence;
                Some(Recalled {
                    memory: m,
                    score,
                    relevance,
                })
            })
            .collect();
        scored.sort_by(|a, b| b.score.total_cmp(&a.score));
        scored.truncate(query.limit.max(1));

        // being recalled keeps a memory alive
        for r in &mut scored {
            let mut m = r.memory.clone();
            m.access_count += 1;
            m.last_accessed = now;
            m.importance = (m.importance + c.reinforce).min(1.0);
            self.store.put(m).await?;
            r.memory.embedding = None;
        }
        self.log("recall", caller, None, format!("{} results", scored.len()));
        Ok(scored)
    }

    /// One memory, if the caller may see it (a hidden memory looks the same as a missing one).
    pub async fn get(&self, caller: &Caller, id: &str) -> Result<Memory> {
        match self.store.get(&caller.tenant, id).await? {
            Some(mut m) if caller.can_read(&m) => {
                m.embedding = None;
                Ok(m)
            }
            _ => Err(MemoryError::NotFound(id.to_string())),
        }
    }

    async fn writable(&self, caller: &Caller, id: &str) -> Result<Memory> {
        let m = self
            .store
            .get(&caller.tenant, id)
            .await?
            .filter(|m| caller.can_read(m))
            .ok_or_else(|| MemoryError::NotFound(id.to_string()))?;
        if !caller.can_write(&m) {
            return Err(MemoryError::Denied(
                "this memory is read-only for you".into(),
            ));
        }
        Ok(m)
    }

    /// Corrects a memory's text or ratings.
    pub async fn update(&self, caller: &Caller, id: &str, change: Update) -> Result<Memory> {
        let mut m = self.writable(caller, id).await?;
        if let Some(t) = change.text {
            m.text = self.clean(&t)?;
            m.embedding = self.embed(&m.text).await?;
            m.confidence = 1.0;
        }
        if let Some(i) = change.importance {
            m.importance = i.clamp(0.0, 1.0);
        }
        if let Some(c) = change.confidence {
            m.confidence = c.clamp(0.0, 1.0);
        }
        if let Some(p) = change.pinned {
            m.pinned = p;
        }
        m.updated_at = self.now();
        self.store.put(m.clone()).await?;
        self.log("update", caller, Some(id), "updated");
        m.embedding = None;
        Ok(m)
    }

    /// Deletes a memory for good.
    pub async fn forget(&self, caller: &Caller, id: &str) -> Result<()> {
        self.writable(caller, id).await?;
        self.store.remove(&caller.tenant, id).await?;
        self.log("forget", caller, Some(id), "deleted");
        Ok(())
    }

    /// Deletes everything in `scope` the caller may change, including replaced memories (right to erasure).
    pub async fn erase(&self, caller: &Caller, scope: &Scope) -> Result<usize> {
        if !caller.can_write_scope(scope) {
            return Err(MemoryError::Denied(format!(
                "not allowed to erase scope {scope:?}"
            )));
        }
        let mut n = 0;
        for m in self
            .store
            .list_scopes(&caller.tenant, std::slice::from_ref(scope))
            .await?
        {
            if &m.scope == scope && self.store.remove(&caller.tenant, &m.id).await? {
                n += 1;
            }
        }
        self.log("erase", caller, None, format!("{n} memories in {scope:?}"));
        Ok(n)
    }

    /// Removes expired memories and those that have faded below the keep threshold.
    pub async fn sweep(&self, tenant: &str) -> Result<SweepReport> {
        let now = self.now();
        let mut report = SweepReport::default();
        for m in self.store.list(tenant).await? {
            if Self::expired(&m, now) {
                self.store.remove(tenant, &m.id).await?;
                report.expired += 1;
            } else if !m.pinned
                && m.importance * m.confidence * self.recency(&m, now) < self.config.prune_below
            {
                self.store.remove(tenant, &m.id).await?;
                report.pruned += 1;
            }
        }
        if let Some(a) = &self.audit {
            a.record(AuditEvent {
                at: now,
                operation: "sweep",
                tenant: tenant.into(),
                actor: "system".into(),
                memory_id: None,
                detail: format!("{} expired, {} pruned", report.expired, report.pruned),
            });
        }
        Ok(report)
    }

    /// Folds old episodic memories of a scope into one semantic summary.
    /// Needs at least `min_items` memories older than `older_than_secs`.
    pub async fn consolidate(
        &self,
        caller: &Caller,
        scope: &Scope,
        summarizer: &dyn Summarizer,
        min_items: usize,
        older_than_secs: u64,
    ) -> Result<Option<Consolidated>> {
        if !caller.can_write_scope(scope) {
            return Err(MemoryError::Denied(format!(
                "not allowed to change scope {scope:?}"
            )));
        }
        let now = self.now();
        let group: Vec<Memory> = self
            .store
            .list_scopes(&caller.tenant, std::slice::from_ref(scope))
            .await?
            .into_iter()
            .filter(|m| {
                &m.scope == scope
                    && m.kind == Kind::Episodic
                    && m.is_active()
                    && !m.pinned
                    && !Self::expired(m, now)
                    && now.saturating_sub(m.created_at) >= older_than_secs
            })
            .collect();
        if group.len() < min_items.max(2) {
            return Ok(None);
        }
        let texts: Vec<String> = group.iter().map(|m| m.text.clone()).collect();
        let summary = summarizer.summarize(&texts).await?;
        let importance = group.iter().map(|m| m.importance).fold(0.0, f32::max);
        let made = self
            .remember(
                caller,
                NewMemory::new(scope.clone(), summary)
                    .kind(Kind::Semantic)
                    .tier(Tier::LongTerm)
                    .importance(importance)
                    .meta("consolidated_from", group.len().to_string()),
            )
            .await?;
        for mut m in group.iter().cloned() {
            m.superseded_by = Some(made.id.clone());
            self.store.put(m).await?;
        }
        self.log(
            "consolidate",
            caller,
            Some(&made.id),
            format!("{} memories folded", group.len()),
        );
        Ok(Some(Consolidated {
            summary_id: made.id,
            merged: group.len(),
        }))
    }
}
