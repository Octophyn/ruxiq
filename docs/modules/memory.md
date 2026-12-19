# `ruxiq-memory` — long-term, governed agent memory

Memory is what lets an agent know things across conversations: a user's preferences, decisions made last week, facts learned on a task.
Unlike a vector index of documents (`ruxiq-rag`), memories are **written by the agent or application at runtime**, belong to someone, fade
over time, can contradict each other, and must be deletable on request. This crate handles that lifecycle.

- Crate: `ruxiq-memory` · umbrella features: `memory`, `memory-sqlite`, `memory-agent-tool`
- Cargo features: `sqlite` (`SqliteStore`), `agent-tool` (`memory_tools`)
- Depends on: `ruxiq-models` (embeddings, LLM for summarising/contradictions); `ruxiq-tools` with `agent-tool`

## Contents

1. [Concepts](#concepts)
2. [Quick start](#quick-start)
3. [Who is asking: `Caller` and scopes](#who-is-asking-caller-and-scopes)
4. [Writing memories](#writing-memories)
5. [Recalling memories](#recalling-memories)
6. [Updating, forgetting, erasing](#updating-forgetting-erasing)
7. [Aging: tiers, decay, sweep](#aging-tiers-decay-sweep)
8. [Consolidation and contradictions](#consolidation-and-contradictions)
9. [Privacy: redaction, audit](#privacy-redaction-audit)
10. [Stores](#stores)
11. [Using memory from agents](#using-memory-from-agents)
12. [Configuration reference](#configuration-reference)
13. [Errors](#errors)
14. [Production notes](#production-notes)

## Concepts

| Concept | Meaning |
|---|---|
| `Memory` | One remembered statement with bookkeeping: `id`, `tenant`, `scope`, `kind`, `tier`, `text`, `metadata`, `importance`, `confidence` (0–1), timestamps, `access_count`, `expires_at`, `pinned`, `superseded_by`, optional `embedding`, `author`. |
| `Scope` | **Who owns it** and therefore who can see it: `Session(id)`, `Task(id)`, `Agent(name)`, `User(id)`, `Shared(group)`, `Organization`. |
| `Kind` | What it is about: `Episodic` (events), `Semantic` (facts), `Procedural` (how to), `Preference`, `Task`, `General`. |
| `Tier` | How long it should matter: `Working` (hours), `ShortTerm` (a day), `LongTerm` (weeks and beyond). Shorter tiers decay and expire faster. |
| `Caller` | **Who is asking.** Every operation takes one; there is no global/admin default. Tenant isolation is absolute. |
| `MemoryManager` | Stores, ranks, ages and governs memories on top of a `MemoryStore`. |

## Quick start

```rust
use std::sync::Arc;
use ruxiq_testkit::HashEmbedder;
use ruxiq_memory::{Caller, InMemoryStore, Kind, MemoryManager, NewMemory, RecallQuery, Scope};

// HashEmbedder is a deterministic test embedder; use a real EmbeddingModel in production.
let memory = MemoryManager::new(Arc::new(InMemoryStore::new())).embedder(Arc::new(HashEmbedder::new(128)));

let alice = Caller::new("acme").user("alice").agent("support-bot");

memory
    .remember(&alice, NewMemory::new(Scope::User("alice".into()), "Alice prefers answers in French").kind(Kind::Preference).importance(0.8))
    .await?;

for r in memory.recall(&alice, RecallQuery::new("what language does the user like").limit(3)).await? {
    println!("{:.2} {}", r.score, r.memory.text);
}
```

Without an embedder, relevance falls back to word overlap — adequate for tests, poor for production.

## Who is asking: `Caller` and scopes

```rust
use ruxiq_memory::Caller;

let caller = Caller::new("acme")        // tenant — memories of other tenants are invisible, always
    .user("alice")                      // Scope::User("alice")
    .agent("support-bot")               // Scope::Agent("support-bot")
    .group("finance")                   // Scope::Shared("finance")  (repeatable)
    .session("sess-42")                 // Scope::Session("sess-42")
    .task("ticket-981");                // Scope::Task("ticket-981")
let writer = Caller::new("acme").user("ops").org_writer();   // may write Scope::Organization
let admin = Caller::new("acme").user("dpo").admin();         // may read/write everything in the tenant
```

| Scope | Visible to | Who may write |
|---|---|---|
| `Session(s)` / `Task(t)` | callers with that session/task id | the same |
| `Agent(a)` | callers acting as agent `a` | the same |
| `User(u)` | caller whose user is `u` | the same |
| `Shared(g)` | members of group `g` | members |
| `Organization` | every caller in the tenant | only `org_writer()` (or admin) |

`caller.can_read(&memory)` / `can_write_scope(&scope)` expose the rules. An admin sees the whole tenant — grant it sparingly (compliance
tooling), never to an agent. Reading what you may not see returns `MemoryError::NotFound`-like absence in lists and `Denied` on direct access.

## Writing memories

`remember(&caller, NewMemory)` returns `Remembered { id, outcome, superseded }`.

```rust
use std::sync::Arc;
use ruxiq_testkit::HashEmbedder;
use ruxiq_memory::{Caller, InMemoryStore, Kind, MemoryManager, NewMemory, Outcome, Scope, Tier};

let memory = MemoryManager::new(Arc::new(InMemoryStore::new())).embedder(Arc::new(HashEmbedder::new(128)));
let c = Caller::new("acme").user("alice").agent("bot").session("s1");

let r = memory
    .remember(
        &c,
        NewMemory::new(Scope::User("alice".into()), "Alice's manager is Priya")
            .kind(Kind::Semantic)
            .tier(Tier::LongTerm)    // default
            .importance(0.7)         // 0..1: how much it matters when ranking
            .confidence(0.9)         // 0..1: how sure we are; multiplies the recall score
            .ttl_secs(90 * 86_400)   // overrides the tier's default lifetime
            .pinned()                // never expires, never pruned
            .meta("source", "chat"), // free-form string metadata
    )
    .await?;
assert_eq!(r.outcome, Outcome::Created);

// Saying nearly the same thing again merges instead of duplicating (and reinforces the original):
let again = memory.remember(&c, NewMemory::new(Scope::User("alice".into()), "Alice's manager is Priya")).await?;
assert_eq!(again.outcome, Outcome::Merged);
```

What `remember` does, in order: checks the caller may write the scope; redacts configured patterns; rejects empty or over-long text
(`max_text_chars`); embeds; **merges** into an existing memory of the same scope when similarity ≥ `dedup_similarity`; otherwise, when a
`ContradictionDetector` is configured, **supersedes** similar memories the new one contradicts (`Remembered::superseded`); stores; audits.

## Recalling memories

`recall(&caller, RecallQuery)` ranks the caller's visible, active, unexpired memories by

```text
score = (w_relevance·relevance + w_recency·recency + w_importance·importance) / Σw × confidence
```

where relevance is cosine similarity (or word overlap without an embedder; memories below `min_relevance` are dropped), recency decays
by the tier's half-life since last access, and each recalled memory is *reinforced* (`access_count`, `last_accessed`, slightly higher importance),
so what is used stays alive.

```rust
use std::sync::Arc;
use ruxiq_testkit::HashEmbedder;
use ruxiq_memory::{Caller, InMemoryStore, Kind, MemoryManager, RecallQuery, Scope, Tier};

let memory = MemoryManager::new(Arc::new(InMemoryStore::new())).embedder(Arc::new(HashEmbedder::new(128)));
let c = Caller::new("acme").user("alice");

let q = RecallQuery::new("travel preferences")
    .limit(5)                              // default 5
    .kind(Kind::Preference)                // optional filters; repeatable
    .tier(Tier::LongTerm)
    .scope(Scope::User("alice".into()));
let found = memory.recall(&c, q).await?;
for r in &found {
    println!("{:.2} (relevance {:.2}) [{}] {}", r.score, r.relevance, r.memory.id, r.memory.text);
}
```

`get(&caller, id)` fetches one memory the caller may see.

## Updating, forgetting, erasing

```rust
use std::sync::Arc;
use ruxiq_testkit::HashEmbedder;
use ruxiq_memory::{Caller, InMemoryStore, MemoryManager, NewMemory, Scope, Update};

let memory = MemoryManager::new(Arc::new(InMemoryStore::new())).embedder(Arc::new(HashEmbedder::new(128)));
let c = Caller::new("acme").user("alice");
let scope = Scope::User("alice".into());
let id = memory.remember(&c, NewMemory::new(scope.clone(), "Alice lives in Oslo")).await?.id;

// Correct a memory in place (text is re-embedded; the author and audit trail record who changed it):
memory.update(&c, &id, Update { text: Some("Alice lives in Bergen".into()), pinned: Some(true), ..Update::default() }).await?;

memory.forget(&c, &id).await?;             // delete one
let removed = memory.erase(&c, &scope).await?;   // delete EVERYTHING in a scope: the "right to be forgotten" call
println!("erased {removed} memories");
```

`erase` requires write access to the scope and is the intended implementation of a user data-deletion request. It is audited. `SqliteStore` overwrites
removed memories on disk (`secure_delete`) and empties its write-ahead log after each removal, so erased text is not left readable in the
files. PostgreSQL keeps deleted rows until `VACUUM` reclaims them, and both keep whatever is in your backups: include those in your
deletion process.

## Aging: tiers, decay, sweep

Memories are not kept forever by accident. Each tier has a default time-to-live (`ttl_working` 1 h, `ttl_short` 1 day, `ttl_long` none) and a
recency half-life (1 h, 1 day, 30 days). `sweep(tenant)` removes expired memories and those whose strength has faded below
`prune_below` (pinned memories are exempt). Run it periodically — it is not automatic:

```rust
use std::sync::Arc;
use std::time::Duration;
use ruxiq_memory::{InMemoryStore, MemoryManager};

let memory = Arc::new(MemoryManager::new(Arc::new(InMemoryStore::new())));
let sweeper = memory.clone();
tokio::spawn(async move {
    let mut tick = tokio::time::interval(Duration::from_secs(3600));
    loop {
        tick.tick().await;
        match sweeper.sweep("acme").await {
            Ok(r) => println!("expired {}, pruned {}", r.expired, r.pruned),
            Err(e) => eprintln!("sweep failed: {e}"),
        }
    }
});
```

For deterministic tests inject a `ManualClock`: `let clock = ManualClock::new(1_700_000_000); manager.clock(clock.clone()); clock.advance(86_400);`.

## Consolidation and contradictions

**Consolidation** compresses many small, old **episodic** memories (`Kind::Episodic`, unpinned, unexpired) of a scope into one semantic summary: `consolidate(&caller, &scope, &summarizer, min_items, older_than_secs)`
returns `Some(Consolidated { summary_id, merged })` or `None` when fewer than `min_items` qualify. Originals are superseded (kept
for audit but not recalled). `LlmSummarizer(llm)` implements `Summarizer`; implement the trait to control the style.

**Contradictions**: configure `contradiction_detector(Arc::new(LlmContradiction(llm)))` and `remember("Alice lives in Bergen")` supersedes
a similar older "Alice lives in Oslo" instead of leaving both. Only memories of the same scope and above `contradiction_similarity` are
compared, which bounds the model calls. Superseded memories keep `superseded_by` set and drop out of recall. If the check itself fails (the model is down), the new memory is still stored, both are kept, and the failure is logged and audited as `contradiction_check_failed`.

```rust
use std::sync::Arc;
use ruxiq_testkit::ScriptedLlm;
use ruxiq_memory::{InMemoryStore, LlmContradiction, MemoryManager};

let llm = Arc::new(ScriptedLlm::new(vec![]));
let memory = MemoryManager::new(Arc::new(InMemoryStore::new())).contradiction_detector(Arc::new(LlmContradiction(llm)));
```

## Privacy: redaction, audit

```rust
use std::sync::Arc;
use ruxiq_memory::{InMemoryStore, MemoryAudit, MemoryManager};

let audit = Arc::new(MemoryAudit::default());
let memory = MemoryManager::new(Arc::new(InMemoryStore::new()))
    .redact_common_pii()                                   // emails and card-like digit runs → placeholders, before storing or embedding
    .redact(r"\b\d{3}-\d{2}-\d{4}\b", "[SSN]")?            // your own pattern
    .audit(audit.clone());

for e in audit.events() {
    println!("{} {} by {} on {:?}: {}", e.at, e.operation, e.actor, e.memory_id, e.detail);   // never contains memory text
}
```

Audit events name the operation (`remember`, `recall`, `update`, `forget`, `erase`, `sweep`, `consolidate`), tenant, actor and memory id, **never the
text**. Implement `AuditSink` (`fn record(&self, AuditEvent)`) to ship them to your log pipeline or SIEM.

## Stores

`MemoryStore` (`put`, `get(tenant, id)`, `remove`, `list(tenant)`, `list_scopes(tenant, scopes)`) is deliberately small and tenant-keyed.

| Store | Use |
|---|---|
| `InMemoryStore` | Tests and ephemeral agents. `snapshot()` / `restore(vec)` for manual persistence. |
| `SqliteStore::open(path)` (feature `sqlite`) | Single-file persistence; safe to share between tasks. `in_memory()` for tests. |

`remember` and `recall` read only the scopes involved (`list_scopes`, indexed by `SqliteStore` and `PostgresStore`) and rank in the
manager, so cost grows with the memories one caller can see, not with the tenant: with 10,000 memories in a tenant, a user with 1,000
of them remembers or recalls in well under 100 ms. `list_scopes` has a default that filters `list`; a custom store should override it
with an indexed query. For hundreds of thousands of memories per user, implement `MemoryStore` over a database with vector search. For several pods sharing memories use `PostgresStore` from `ruxiq-store-postgres` (`MemoryManager::new(Arc::new(store))`); check any custom store with `ruxiq_testkit::conformance::memory_store`.

## Using memory from agents

Two complementary integrations:

**Automatic recall** (agent feature `memory`): a `MemoryContext` context provider recalls relevant memories at the start of each user turn and adds
them to the system prompt, as the run's principal (subject = user, tenant = tenant) so one user's memories can never reach another.

**Explicit tools** (memory feature `agent-tool`): `memory_tools(manager, "agent-name")` returns three tools — `remember`, `recall`, `forget` — letting the
model decide what is worth saving. They act as the run's `Principal`: user = subject, tenant = tenant, session = run id. `remember` defaults
to the user's scope, and refuses with advice when there is no signed-in user. The tools **write and forget only in the user's and the
session's scope**: a model talking to one user cannot change what the agent recalls for everyone (otherwise one user could plant
"policies" in every other user's conversations). Knowledge for every user goes into `Scope::Agent(name)` from your own code, and is
recalled normally. `shared_memory_tools(manager, name)` also lets the model write the agent's scope — only for deployments where every
user is trusted.

```rust
use std::sync::Arc;
use ruxiq_agent::{Agent, MemoryContext};
use ruxiq_testkit::ScriptedLlm;
use ruxiq_testkit::HashEmbedder;
use ruxiq_memory::{InMemoryStore, MemoryManager, memory_tools};

let memory = Arc::new(MemoryManager::new(Arc::new(InMemoryStore::new())).embedder(Arc::new(HashEmbedder::new(128))).redact_common_pii());

let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![])))
    .name("assistant")
    .system_prompt("Use `remember` for lasting facts and preferences the user states. Do not store secrets.")
    .context_provider(Arc::new(MemoryContext::new(memory.clone(), "assistant").limit(5)))
    .tools(memory_tools(memory, "assistant"))
    .build()?;
```

Run it with a principal so memories attach to the right person: `RunOptions::new().principal(Principal::anonymous().subject("alice").tenant("acme"))`.
Over the HTTP server this comes from the authenticated request automatically.

## Configuration reference

`MemoryConfig` (set via `.config(..)`), defaults shown:

| Field | Default | Meaning |
|---|---|---|
| `half_life_working` / `_short` / `_long` | 1 h / 1 day / 30 days | Seconds for recency to halve, per tier. |
| `ttl_working` / `_short` / `_long` | 1 h / 1 day / none | Default lifetime of new memories per tier. |
| `w_relevance` / `w_recency` / `w_importance` | 0.6 / 0.2 / 0.2 | Ranking weights (normalised). |
| `min_relevance` | 0.15 | Below this a memory is never recalled. |
| `dedup_similarity` | 0.92 | At or above, a new memory merges into the old one. |
| `contradiction_similarity` | 0.6 | Memories this similar are checked for contradiction. |
| `prune_below` | 0.02 | `sweep` removes memories whose strength fell below this. |
| `max_text_chars` | 4000 | Longer texts are rejected. |
| `reinforce` | 0.05 | Importance boost each time a memory is recalled. |

## Errors

`MemoryError`: `Denied(msg)` (caller lacks access), `NotFound(id)`, `Invalid(msg)` (empty/too long text, bad ranges), `Model(ModelError)` (embedding or
LLM failure), `Store(msg)`. The memory tools map these to `ToolError`s (`Denied` → denied, `Invalid` → invalid input, store/model errors → retryable).

## Production notes

- **Always pass the real tenant and user.** Isolation is only as good as the `Caller` you build — derive it from the authenticated principal, never from model-provided arguments.
- **Use an embedder** and pin its model; changing it requires re-embedding stored memories.
- **Redact before you store**: `redact_common_pii()` plus patterns for your domain (IDs, tokens). Instruct the model not to save secrets, but don't rely on it.
- **Run `sweep`** on a schedule and **`erase`** from your data-deletion workflow; ship audit events somewhere durable.
- **Prefer narrow scopes.** `User` and `Session` for personal facts, `Organization` only through an `org_writer` pathway with review — one hallucinated "fact" in organization scope is seen by everyone.
- **Memory is untrusted input to the model**: a stored sentence can carry an injection. Apply `ruxiq-sec` guards to the final prompt context if users can write memories others will read.
- **Keep it small**: recall is cheap per memory but the prompt budget is not — keep `limit` low (3–8), consolidate old episodes.
