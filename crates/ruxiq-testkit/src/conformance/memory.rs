//! A behaviour suite every [`MemoryStore`] must pass: `ruxiq_testkit::conformance::memory_store(|| async { MyStore::fresh().await })`.
//! The factory must return an **empty** store each time it is called.

use std::future::Future;

use ruxiq_memory::{Kind, Memory, MemoryStore, Scope, Tier};

fn mem(tenant: &str, id: &str, text: &str) -> Memory {
    Memory {
        id: id.into(),
        tenant: tenant.into(),
        scope: Scope::User("alice".into()),
        kind: Kind::Semantic,
        tier: Tier::LongTerm,
        text: text.into(),
        metadata: [("k".to_string(), "v".to_string())].into(),
        importance: 0.7,
        confidence: 0.9,
        created_at: 100,
        updated_at: 200,
        last_accessed: 300,
        access_count: 2,
        expires_at: Some(9_000),
        pinned: true,
        superseded_by: None,
        embedding: Some(vec![0.25, -0.5, 1.0]),
        author: Some("alice".into()),
    }
}

/// Runs every scenario against fresh stores made by `fresh`.
pub async fn memory_store<S, F, Fut>(fresh: F)
where
    S: MemoryStore,
    F: Fn() -> Fut,
    Fut: Future<Output = S>,
{
    let s = fresh().await;
    // round trip keeps every field
    let m = mem("acme", "m1", "likes tea — «ünïcode»");
    s.put(m.clone()).await.unwrap();
    assert_eq!(
        s.get("acme", "m1").await.unwrap().unwrap(),
        m,
        "[round trip] every field survives"
    );
    // put replaces
    let mut changed = m.clone();
    changed.text = "likes coffee".into();
    changed.superseded_by = Some("m2".into());
    s.put(changed.clone()).await.unwrap();
    assert_eq!(
        s.get("acme", "m1").await.unwrap().unwrap(),
        changed,
        "[put] replaces the memory with the same id"
    );
    // tenants are isolated, even with equal ids
    s.put(mem("other", "m1", "other tenant's memory"))
        .await
        .unwrap();
    assert_eq!(
        s.get("other", "m1").await.unwrap().unwrap().text,
        "other tenant's memory",
        "[tenants] the same id in another tenant is another memory"
    );
    assert!(
        s.get("acme", "missing").await.unwrap().is_none(),
        "[get] unknown id"
    );
    assert!(
        s.get("nobody", "m1").await.unwrap().is_none(),
        "[get] unknown tenant"
    );
    // list: one tenant's data only, superseded memories included
    s.put(mem("acme", "m3", "third")).await.unwrap();
    let mut ids: Vec<String> = s
        .list("acme")
        .await
        .unwrap()
        .into_iter()
        .map(|m| m.id)
        .collect();
    ids.sort();
    assert_eq!(
        ids,
        vec!["m1", "m3"],
        "[list] every memory of the tenant, active or not, and nothing of other tenants"
    );
    assert!(
        s.list("nobody").await.unwrap().is_empty(),
        "[list] unknown tenant"
    );
    // list_scopes: only the asked scopes of the one tenant, ids with separators kept apart
    let scoped = |tenant: &str, id: &str, scope: Scope| {
        let mut m = mem(tenant, id, id);
        m.scope = scope;
        m
    };
    for m in [
        scoped("scopes", "u", Scope::User("a:b".into())),
        scoped("scopes", "u2", Scope::User("a".into())),
        scoped("scopes", "s", Scope::Session("a:b".into())),
        scoped("scopes", "g", Scope::Shared("ops".into())),
        scoped("scopes", "o", Scope::Organization),
        scoped("elsewhere", "o", Scope::Organization),
    ] {
        s.put(m).await.unwrap();
    }
    let ids = |v: Vec<Memory>| {
        let mut ids: Vec<String> = v.into_iter().map(|m| m.id).collect();
        ids.sort();
        ids
    };
    assert_eq!(
        ids(s
            .list_scopes("scopes", &[Scope::User("a:b".into()), Scope::Organization])
            .await
            .unwrap()),
        vec!["o", "u"],
        "[list_scopes] exactly the asked scopes of the tenant"
    );
    assert_eq!(
        ids(s
            .list_scopes(
                "scopes",
                &[Scope::Shared("ops".into()), Scope::Task("t".into())]
            )
            .await
            .unwrap()),
        vec!["g"],
        "[list_scopes] a scope with nothing in it adds nothing"
    );
    assert!(
        s.list_scopes("scopes", &[]).await.unwrap().is_empty(),
        "[list_scopes] no scopes, no memories"
    );
    // remove
    assert!(
        s.remove("acme", "m1").await.unwrap(),
        "[remove] true when something was removed"
    );
    assert!(
        !s.remove("acme", "m1").await.unwrap(),
        "[remove] false when nothing was"
    );
    assert!(
        s.get("other", "m1").await.unwrap().is_some(),
        "[remove] only the named tenant's memory"
    );
}
