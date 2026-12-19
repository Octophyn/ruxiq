use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_memory::*;
use ruxiq_testkit::HashEmbedder;

struct Fixture {
    mgr: MemoryManager,
    clock: Arc<ManualClock>,
    audit: Arc<MemoryAudit>,
    store: Arc<InMemoryStore>,
}

fn fixture() -> Fixture {
    let clock = ManualClock::new(1_000_000);
    let audit = Arc::new(MemoryAudit::default());
    let store = Arc::new(InMemoryStore::new());
    let mgr = MemoryManager::new(store.clone())
        .embedder(Arc::new(HashEmbedder::default()))
        .clock(clock.clone())
        .audit(audit.clone());
    Fixture {
        mgr,
        clock,
        audit,
        store,
    }
}

fn alice() -> Caller {
    Caller::new("acme").user("alice").agent("bot")
}

fn user_scope() -> Scope {
    Scope::User("alice".into())
}

#[tokio::test]
async fn remembers_and_recalls_the_relevant_memory() {
    let f = fixture();
    let c = alice();
    f.mgr
        .remember(
            &c,
            NewMemory::new(user_scope(), "Alice prefers dark mode in every editor"),
        )
        .await
        .unwrap();
    f.mgr
        .remember(
            &c,
            NewMemory::new(user_scope(), "The quarterly report is due on Friday"),
        )
        .await
        .unwrap();
    let hits = f
        .mgr
        .recall(
            &c,
            RecallQuery::new("which editor mode does alice prefer").limit(1),
        )
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert!(hits[0].memory.text.contains("dark mode"));
    assert!(hits[0].memory.embedding.is_none());
}

#[tokio::test]
async fn unrelated_queries_recall_nothing() {
    let f = fixture();
    f.mgr
        .remember(
            &alice(),
            NewMemory::new(user_scope(), "Alice prefers dark mode"),
        )
        .await
        .unwrap();
    assert!(
        f.mgr
            .recall(&alice(), RecallQuery::new("zebra giraffe"))
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn duplicates_are_merged_not_stored_twice() {
    let f = fixture();
    let c = alice();
    let a = f
        .mgr
        .remember(
            &c,
            NewMemory::new(user_scope(), "Alice prefers dark mode").importance(0.3),
        )
        .await
        .unwrap();
    let b = f
        .mgr
        .remember(
            &c,
            NewMemory::new(user_scope(), "alice prefers dark mode").importance(0.9),
        )
        .await
        .unwrap();
    assert_eq!(a.outcome, Outcome::Created);
    assert_eq!(b.outcome, Outcome::Merged);
    assert_eq!(a.id, b.id);
    assert_eq!(f.store.snapshot().len(), 1);
    assert!((f.mgr.get(&c, &a.id).await.unwrap().importance - 0.9).abs() < 1e-6);
}

#[tokio::test]
async fn scopes_and_tenants_are_isolated() {
    let f = fixture();
    let a = alice();
    let bob = Caller::new("acme").user("bob");
    let other_tenant = Caller::new("globex").user("alice");
    let id = f
        .mgr
        .remember(
            &a,
            NewMemory::new(user_scope(), "Alice has a secret project called Falcon"),
        )
        .await
        .unwrap()
        .id;
    for c in [&bob, &other_tenant] {
        assert!(
            f.mgr
                .recall(c, RecallQuery::new("secret project Falcon"))
                .await
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            f.mgr.get(c, &id).await,
            Err(MemoryError::NotFound(_))
        ));
        assert!(matches!(
            f.mgr.forget(c, &id).await,
            Err(MemoryError::NotFound(_))
        ));
    }
    assert!(matches!(
        f.mgr
            .remember(&bob, NewMemory::new(user_scope(), "x"))
            .await,
        Err(MemoryError::Denied(_))
    ));
}

#[tokio::test]
async fn shared_and_organisation_scopes() {
    let f = fixture();
    let a = alice().group("sales");
    let teammate = Caller::new("acme").user("carol").group("sales");
    let outsider = Caller::new("acme").user("dave");
    f.mgr
        .remember(
            &a,
            NewMemory::new(
                Scope::Shared("sales".into()),
                "Pricing sheet lives in the finance drive",
            ),
        )
        .await
        .unwrap();
    assert_eq!(
        f.mgr
            .recall(&teammate, RecallQuery::new("pricing sheet"))
            .await
            .unwrap()
            .len(),
        1
    );
    assert!(
        f.mgr
            .recall(&outsider, RecallQuery::new("pricing sheet"))
            .await
            .unwrap()
            .is_empty()
    );

    // anyone in the tenant reads organisation memory, only org writers change it
    assert!(matches!(
        f.mgr
            .remember(&a, NewMemory::new(Scope::Organization, "Holiday is Monday"))
            .await,
        Err(MemoryError::Denied(_))
    ));
    f.mgr
        .remember(
            &a.clone().org_writer(),
            NewMemory::new(Scope::Organization, "Holiday is Monday"),
        )
        .await
        .unwrap();
    assert_eq!(
        f.mgr
            .recall(&outsider, RecallQuery::new("holiday monday"))
            .await
            .unwrap()
            .len(),
        1
    );
}

#[tokio::test]
async fn ttl_expires_memories() {
    let f = fixture();
    let c = alice();
    f.mgr
        .remember(
            &c,
            NewMemory::new(user_scope(), "Meeting room is B12")
                .tier(Tier::ShortTerm)
                .ttl_secs(60),
        )
        .await
        .unwrap();
    assert_eq!(
        f.mgr
            .recall(&c, RecallQuery::new("meeting room"))
            .await
            .unwrap()
            .len(),
        1
    );
    f.clock.advance(61);
    assert!(
        f.mgr
            .recall(&c, RecallQuery::new("meeting room"))
            .await
            .unwrap()
            .is_empty()
    );
    let r = f.mgr.sweep("acme").await.unwrap();
    assert_eq!(r.expired, 1);
    assert!(f.store.snapshot().is_empty());
}

#[tokio::test]
async fn recency_breaks_ties_and_pinned_never_fades() {
    let f = fixture();
    let c = alice();
    f.mgr
        .remember(
            &c,
            NewMemory::new(user_scope(), "Deploy window is Tuesday morning").importance(0.5),
        )
        .await
        .unwrap();
    f.clock.advance(60 * 86_400);
    f.mgr
        .remember(
            &c,
            NewMemory::new(user_scope(), "Deploy window is Thursday evening").importance(0.5),
        )
        .await
        .unwrap();
    let hits = f
        .mgr
        .recall(&c, RecallQuery::new("deploy window").limit(2))
        .await
        .unwrap();
    assert!(
        hits[0].memory.text.contains("Thursday"),
        "{:?}",
        hits.iter()
            .map(|h| (&h.memory.text, h.score))
            .collect::<Vec<_>>()
    );

    let f = fixture();
    f.mgr
        .remember(
            &c,
            NewMemory::new(user_scope(), "Never forget the safe word is plum")
                .pinned()
                .importance(0.1),
        )
        .await
        .unwrap();
    f.mgr
        .remember(
            &c,
            NewMemory::new(user_scope(), "Lunch was at noon today").importance(0.1),
        )
        .await
        .unwrap();
    f.clock.advance(400 * 86_400);
    let r = f.mgr.sweep("acme").await.unwrap();
    assert_eq!(r.pruned, 1);
    assert_eq!(f.store.snapshot().len(), 1);
    assert!(f.store.snapshot()[0].pinned);
}

#[tokio::test]
async fn recalling_reinforces() {
    let f = fixture();
    let c = alice();
    let id = f
        .mgr
        .remember(
            &c,
            NewMemory::new(user_scope(), "Favourite colour is green").importance(0.4),
        )
        .await
        .unwrap()
        .id;
    f.mgr
        .recall(&c, RecallQuery::new("favourite colour"))
        .await
        .unwrap();
    let m = f.mgr.get(&c, &id).await.unwrap();
    assert_eq!(m.access_count, 1);
    assert!(m.importance > 0.4);
}

struct Opposites;
#[async_trait]
impl ContradictionDetector for Opposites {
    async fn contradicts(&self, new: &str, old: &str) -> Result<bool> {
        Ok(new.contains("not") != old.contains("not"))
    }
}

#[tokio::test]
async fn contradicted_memories_are_replaced() {
    let f = fixture();
    let mgr = f.mgr.contradiction_detector(Arc::new(Opposites));
    let c = alice();
    let old = mgr
        .remember(
            &c,
            NewMemory::new(user_scope(), "Alice drinks coffee every morning"),
        )
        .await
        .unwrap();
    let new = mgr
        .remember(
            &c,
            NewMemory::new(
                user_scope(),
                "Alice does not drink coffee every morning anymore",
            ),
        )
        .await
        .unwrap();
    assert_eq!(new.superseded, vec![old.id.clone()]);
    let hits = mgr
        .recall(&c, RecallQuery::new("alice coffee morning"))
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].memory.id, new.id);
    // kept for audit
    assert_eq!(f.store.snapshot().len(), 2);
}

struct Concat;
#[async_trait]
impl Summarizer for Concat {
    async fn summarize(&self, texts: &[String]) -> Result<String> {
        Ok(format!("Summary of {} events", texts.len()))
    }
}

#[tokio::test]
async fn old_episodes_consolidate_into_a_summary() {
    let f = fixture();
    let c = alice();
    for t in [
        "Visited the Paris office",
        "Met the Berlin team",
        "Toured the Tokyo lab",
    ] {
        f.mgr
            .remember(&c, NewMemory::new(user_scope(), t).kind(Kind::Episodic))
            .await
            .unwrap();
    }
    assert!(
        f.mgr
            .consolidate(&c, &user_scope(), &Concat, 3, 3600)
            .await
            .unwrap()
            .is_none(),
        "too recent"
    );
    f.clock.advance(7200);
    let done = f
        .mgr
        .consolidate(&c, &user_scope(), &Concat, 3, 3600)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(done.merged, 3);
    let hits = f
        .mgr
        .recall(&c, RecallQuery::new("summary events"))
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].memory.kind, Kind::Semantic);
}

#[tokio::test]
async fn pii_is_redacted_before_storage() {
    let f = fixture();
    let mgr = f.mgr.redact_common_pii();
    let c = alice();
    let id = mgr
        .remember(
            &c,
            NewMemory::new(
                user_scope(),
                "Email me at alice@example.com, card 4111 1111 1111 1111",
            ),
        )
        .await
        .unwrap()
        .id;
    let m = mgr.get(&c, &id).await.unwrap();
    assert!(
        m.text.contains("[email]") && m.text.contains("[number]"),
        "{}",
        m.text
    );
    assert!(!m.text.contains("example.com"));
}

#[tokio::test]
async fn erasure_removes_a_scope_and_everything_is_audited() {
    let f = fixture();
    let c = alice();
    f.mgr
        .remember(&c, NewMemory::new(user_scope(), "First note"))
        .await
        .unwrap();
    f.mgr
        .remember(&c, NewMemory::new(user_scope(), "Second note"))
        .await
        .unwrap();
    f.mgr
        .remember(&c, NewMemory::new(Scope::Agent("bot".into()), "Agent note"))
        .await
        .unwrap();
    assert_eq!(f.mgr.erase(&c, &user_scope()).await.unwrap(), 2);
    assert_eq!(f.store.snapshot().len(), 1);
    assert!(matches!(
        f.mgr
            .erase(&Caller::new("acme").user("bob"), &user_scope())
            .await,
        Err(MemoryError::Denied(_))
    ));
    let ops: Vec<_> = f.audit.events().iter().map(|e| e.operation).collect();
    assert!(ops.contains(&"remember") && ops.contains(&"erase"));
    assert!(
        f.audit
            .events()
            .iter()
            .all(|e| !e.detail.contains("First note")),
        "audit must not carry memory text"
    );
}

#[tokio::test]
async fn update_corrects_text_and_validates_input() {
    let f = fixture();
    let c = alice();
    let id = f
        .mgr
        .remember(
            &c,
            NewMemory::new(user_scope(), "Alice lives in Oslo").confidence(0.4),
        )
        .await
        .unwrap()
        .id;
    let m = f
        .mgr
        .update(
            &c,
            &id,
            Update {
                text: Some("Alice lives in Bergen".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(m.text, "Alice lives in Bergen");
    assert_eq!(m.confidence, 1.0);
    assert!(
        f.mgr
            .recall(&c, RecallQuery::new("where does alice live"))
            .await
            .unwrap()[0]
            .memory
            .text
            .contains("Bergen")
    );
    assert!(matches!(
        f.mgr
            .remember(&c, NewMemory::new(user_scope(), "   "))
            .await,
        Err(MemoryError::Invalid(_))
    ));
}

#[tokio::test]
async fn works_without_an_embedder_using_word_overlap() {
    let mgr = MemoryManager::new(Arc::new(InMemoryStore::new()));
    let c = alice();
    mgr.remember(&c, NewMemory::new(user_scope(), "Alice prefers dark mode"))
        .await
        .unwrap();
    assert_eq!(
        mgr.recall(&c, RecallQuery::new("dark mode preference"))
            .await
            .unwrap()
            .len(),
        1
    );
}

struct Down;
#[async_trait]
impl ContradictionDetector for Down {
    async fn contradicts(&self, _: &str, _: &str) -> Result<bool> {
        Err(MemoryError::Store("the model is down".into()))
    }
}

#[tokio::test]
async fn a_failed_contradiction_check_keeps_both_memories() {
    let f = fixture();
    let mgr = f.mgr.contradiction_detector(Arc::new(Down));
    let c = alice();
    mgr.remember(
        &c,
        NewMemory::new(user_scope(), "Alice drinks coffee every morning"),
    )
    .await
    .unwrap();
    let new = mgr
        .remember(
            &c,
            NewMemory::new(user_scope(), "Alice drinks tea every morning"),
        )
        .await
        .expect("a model failure must not lose the memory");
    assert!(new.superseded.is_empty());
    let hits = mgr
        .recall(&c, RecallQuery::new("alice drinks every morning"))
        .await
        .unwrap();
    assert_eq!(hits.len(), 2);
    assert!(
        f.audit
            .events()
            .iter()
            .any(|e| e.operation == "contradiction_check_failed")
    );
}
