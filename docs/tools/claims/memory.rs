//! Claims made by modules/memory.md.
use std::sync::Arc;

use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_testkit::HashEmbedder;
use ruxiq_memory::*;

fn mgr() -> (MemoryManager, Arc<ManualClock>) {
    let clock = ManualClock::new(1_700_000_000);
    let m = MemoryManager::new(Arc::new(InMemoryStore::new())).embedder(Arc::new(HashEmbedder::new(128))).clock(clock.clone());
    (m, clock)
}

#[test]
fn config_defaults() {
    let c = MemoryConfig::default();
    assert_eq!((c.half_life_working, c.half_life_short, c.half_life_long), (3600, 86_400, 30 * 86_400));
    assert_eq!((c.ttl_working, c.ttl_short, c.ttl_long), (Some(3600), Some(86_400), None));
    assert_eq!((c.w_relevance, c.w_recency, c.w_importance), (0.6, 0.2, 0.2));
    assert_eq!((c.min_relevance, c.dedup_similarity, c.contradiction_similarity), (0.15, 0.92, 0.6));
    assert_eq!((c.prune_below, c.max_text_chars, c.reinforce), (0.02, 4000, 0.05));
    let n = NewMemory::new(Scope::Organization, "x");
    assert_eq!((n.kind, n.tier, n.importance, n.confidence), (Kind::General, Tier::LongTerm, 0.5, 0.8));
}

#[tokio::test]
async fn scopes_and_roles_decide_who_sees_and_writes() {
    let (m, _) = mgr();
    let alice = Caller::new("acme").user("alice").agent("bot").session("s1");
    let bob = Caller::new("acme").user("bob");
    let other_tenant = Caller::new("evil").user("alice");
    m.remember(&alice, NewMemory::new(Scope::User("alice".into()), "alice likes tea")).await.unwrap();
    m.remember(&alice, NewMemory::new(Scope::Session("s1".into()), "session note about tea")).await.unwrap();
    let org_writer = Caller::new("acme").user("ops").org_writer();
    m.remember(&org_writer, NewMemory::new(Scope::Organization, "company tea policy")).await.unwrap();
    // org scope needs org_writer
    assert!(matches!(m.remember(&alice, NewMemory::new(Scope::Organization, "x")).await, Err(MemoryError::Denied(_))));
    // cannot write another user's scope
    assert!(matches!(m.remember(&bob, NewMemory::new(Scope::User("alice".into()), "x")).await, Err(MemoryError::Denied(_))));

    let texts = |r: Vec<Recalled>| r.into_iter().map(|x| x.memory.text).collect::<Vec<_>>();
    let a = texts(m.recall(&alice, RecallQuery::new("tea")).await.unwrap());
    assert!(a.contains(&"alice likes tea".to_string()) && a.contains(&"session note about tea".to_string()) && a.contains(&"company tea policy".to_string()), "{a:?}");
    let b = texts(m.recall(&bob, RecallQuery::new("tea")).await.unwrap());
    assert_eq!(b, vec!["company tea policy".to_string()], "bob sees only organization memories");
    assert!(m.recall(&other_tenant, RecallQuery::new("tea")).await.unwrap().is_empty(), "other tenants see nothing");
    let admin = Caller::new("acme").user("dpo").admin();
    assert_eq!(m.recall(&admin, RecallQuery::new("tea")).await.unwrap().len(), 3, "admin sees the whole tenant");
}

#[tokio::test]
async fn near_duplicates_merge_and_contradictions_supersede() {
    let (m, _) = mgr();
    let c = Caller::new("acme").user("alice");
    let s = Scope::User("alice".into());
    let first = m.remember(&c, NewMemory::new(s.clone(), "Alice's manager is Priya")).await.unwrap();
    assert_eq!(first.outcome, Outcome::Created);
    let again = m.remember(&c, NewMemory::new(s.clone(), "Alice's manager is Priya")).await.unwrap();
    assert_eq!(again.outcome, Outcome::Merged);
    assert_eq!(again.id, first.id);

    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("yes")]));
    let m2 = MemoryManager::new(Arc::new(InMemoryStore::new())).embedder(Arc::new(HashEmbedder::new(128))).contradiction_detector(Arc::new(LlmContradiction(llm)));
    let old = m2.remember(&c, NewMemory::new(s.clone(), "Alice lives in Oslo")).await.unwrap();
    let new = m2.remember(&c, NewMemory::new(s.clone(), "Alice lives in Bergen now")).await.unwrap();
    assert_eq!(new.superseded, vec![old.id.clone()]);
    let found = m2.recall(&c, RecallQuery::new("where does Alice live")).await.unwrap();
    assert!(found.iter().all(|r| r.memory.id != old.id), "superseded memories drop out of recall");
    assert!(found.iter().any(|r| r.memory.id == new.id));
}

#[tokio::test]
async fn expiry_sweep_pinned_and_erase() {
    let (m, clock) = mgr();
    let c = Caller::new("acme").user("alice");
    let s = Scope::User("alice".into());
    m.remember(&c, NewMemory::new(s.clone(), "short lived").tier(Tier::Working)).await.unwrap();
    m.remember(&c, NewMemory::new(s.clone(), "pinned forever").tier(Tier::Working).pinned()).await.unwrap();
    m.remember(&c, NewMemory::new(s.clone(), "kept long term")).await.unwrap();
    clock.advance(2 * 3600); // past the 1 h working-tier lifetime
    let r = m.recall(&c, RecallQuery::new("short lived pinned forever kept long term")).await.unwrap();
    let texts: Vec<_> = r.iter().map(|x| x.memory.text.as_str()).collect();
    assert!(!texts.contains(&"short lived"), "expired memories are not recalled: {texts:?}");
    let report = m.sweep("acme").await.unwrap();
    assert!(report.expired >= 1, "{report:?}");
    // erase removes everything in a scope
    let n = m.erase(&c, &s).await.unwrap();
    assert!(n >= 2, "erased {n}");
    assert!(m.recall(&c, RecallQuery::new("kept long term")).await.unwrap().is_empty());
}

#[tokio::test]
async fn update_forget_get_audit_and_redaction() {
    let audit = Arc::new(MemoryAudit::default());
    let (m, _) = mgr();
    let m = m.audit(audit.clone()).redact_common_pii();
    let c = Caller::new("acme").user("alice");
    let s = Scope::User("alice".into());
    let id = m.remember(&c, NewMemory::new(s.clone(), "contact alice@example.com about 4111 1111 1111 1111")).await.unwrap().id;
    let stored = m.get(&c, &id).await.unwrap();
    assert!(!stored.text.contains("alice@example.com") && !stored.text.contains("4111"), "{}", stored.text);
    m.update(&c, &id, Update { text: Some("moved to Bergen".into()), pinned: Some(true), ..Update::default() }).await.unwrap();
    assert!(m.get(&c, &id).await.unwrap().pinned);
    m.forget(&c, &id).await.unwrap();
    assert!(matches!(m.get(&c, &id).await, Err(MemoryError::NotFound(_))));
    let ops: Vec<&str> = audit.events().iter().map(|e| e.operation).collect();
    for op in ["remember", "update", "forget"] {
        assert!(ops.contains(&op), "{ops:?}");
    }
    assert!(audit.events().iter().all(|e| !e.detail.contains("Bergen") && !e.detail.contains("alice@example.com")), "audit events never carry memory text");
    assert!(matches!(m.remember(&c, NewMemory::new(s.clone(), "")).await, Err(MemoryError::Invalid(_))), "empty text");
    assert!(matches!(m.remember(&c, NewMemory::new(s, "x".repeat(4001))).await, Err(MemoryError::Invalid(_))), "over max_text_chars");
}

#[tokio::test]
async fn consolidation_summarises_old_memories() {
    let (m, clock) = mgr();
    let c = Caller::new("acme").user("alice");
    let s = Scope::User("alice".into());
    for t in ["quarterly planning meeting in the big conference room", "fire drill held in the parking garage", "birthday cake for the design team lunch"] {
        m.remember(&c, NewMemory::new(s.clone(), format!("office event: {t}")).kind(Kind::Episodic)).await.unwrap();
    }
    clock.advance(10 * 86_400);
    struct Sum;
    #[async_trait::async_trait]
    impl Summarizer for Sum {
        async fn summarize(&self, texts: &[String]) -> ruxiq_memory::Result<String> { Ok(format!("{} events at the office", texts.len())) }
    }
    assert!(m.consolidate(&c, &s, &Sum, 10, 86_400).await.unwrap().is_none(), "fewer than min_items qualify");
    let done = m.consolidate(&c, &s, &Sum, 3, 86_400).await.unwrap().expect("consolidated");
    assert_eq!(done.merged, 3);
    let r = m.recall(&c, RecallQuery::new("3 events at the office")).await.unwrap();
    assert!(r.iter().any(|x| x.memory.id == done.summary_id));
    assert!(r.iter().all(|x| !x.memory.text.starts_with("office event")), "originals are superseded");
}

#[tokio::test]
async fn sqlite_store_persists() {
    let path = std::env::temp_dir().join(format!("mem-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let c = Caller::new("acme").user("alice");
    {
        let m = MemoryManager::new(Arc::new(SqliteStore::open(&path).unwrap()));
        m.remember(&c, NewMemory::new(Scope::User("alice".into()), "persisted fact about tea")).await.unwrap();
    }
    let m = MemoryManager::new(Arc::new(SqliteStore::open(&path).unwrap()));
    assert_eq!(m.recall(&c, RecallQuery::new("fact about tea")).await.unwrap().len(), 1);
}
