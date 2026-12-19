#![cfg(feature = "sqlite")]

use std::sync::Arc;

use ruxiq_memory::*;
use ruxiq_testkit::HashEmbedder;

fn mgr(store: SqliteStore) -> MemoryManager {
    MemoryManager::new(Arc::new(store)).embedder(Arc::new(HashEmbedder::default()))
}

fn alice() -> Caller {
    Caller::new("acme").user("alice")
}

#[tokio::test]
async fn memories_survive_reopening_the_database() {
    let dir = std::env::temp_dir().join(format!("ruxiq_mem_{}.db", std::process::id()));
    let _ = std::fs::remove_file(&dir);
    {
        let m = mgr(SqliteStore::open(&dir).unwrap());
        m.remember(
            &alice(),
            NewMemory::new(Scope::User("alice".into()), "Alice's cat is called Miso").pinned(),
        )
        .await
        .unwrap();
    }
    let m = mgr(SqliteStore::open(&dir).unwrap());
    let hits = m
        .recall(&alice(), RecallQuery::new("cat name"))
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert!(hits[0].memory.pinned && hits[0].memory.text.contains("Miso"));
    for ext in ["", "-wal", "-shm"] {
        let _ = std::fs::remove_file(format!("{}{ext}", dir.display()));
    }
}

#[tokio::test]
async fn the_manager_works_the_same_on_sqlite() {
    let m = mgr(SqliteStore::in_memory().unwrap());
    let a = alice();
    let s = Scope::User("alice".into());
    let id = m
        .remember(&a, NewMemory::new(s.clone(), "Deploys happen on Tuesdays"))
        .await
        .unwrap()
        .id;
    assert_eq!(
        m.remember(&a, NewMemory::new(s.clone(), "deploys happen on tuesdays"))
            .await
            .unwrap()
            .outcome,
        Outcome::Merged
    );
    // tenants are separate
    assert!(
        m.recall(
            &Caller::new("globex").user("alice"),
            RecallQuery::new("deploys")
        )
        .await
        .unwrap()
        .is_empty()
    );
    m.update(
        &a,
        &id,
        Update {
            importance: Some(0.9),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert!((m.get(&a, &id).await.unwrap().importance - 0.9).abs() < 1e-6);
    assert_eq!(m.erase(&a, &s).await.unwrap(), 1);
    assert!(
        m.recall(&a, RecallQuery::new("deploys"))
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn erased_text_is_not_left_on_disk() {
    let dir = std::env::temp_dir().join(format!("ruxiq_mem_erase_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let m = mgr(SqliteStore::open(dir.join("m.db")).unwrap());
    let scope = Scope::User("alice".into());
    for i in 0..20 {
        m.remember(
            &alice(),
            NewMemory::new(scope.clone(), format!("Alice's diary entry {i}: ZEBRA-{i}")),
        )
        .await
        .unwrap();
    }
    assert_eq!(m.erase(&alice(), &scope).await.unwrap(), 20);
    // checked while the store is still open, as a running service would be
    for f in std::fs::read_dir(&dir).unwrap() {
        let p = f.unwrap().path();
        let text = String::from_utf8_lossy(&std::fs::read(&p).unwrap()).into_owned();
        assert!(
            !text.contains("ZEBRA-"),
            "erased text is readable in {}",
            p.display()
        );
    }
    drop(m);
    let _ = std::fs::remove_dir_all(&dir);
}
