//! Behaviour suites every [`SessionStore`] and [`ArtifactStore`] must pass.
//!
//! ```ignore
//! #[tokio::test]
//! async fn my_stores_conform() {
//!     ruxiq_testkit::conformance::session_store(|| async { MySessions::connect_fresh().await }).await;
//!     ruxiq_testkit::conformance::artifact_store(|| async { MyArtifacts::connect_fresh().await }).await;
//! }
//! ```
//!
//! Each factory must return an **empty** store each time it is called.

use std::future::Future;
use std::sync::Arc;

use ruxiq_agent::RunState;
use ruxiq_session::{
    Artifact, ArtifactStore, Commit, EventKind, SessionError, SessionEvent, SessionKey,
    SessionOwner, SessionStore,
};
use serde_json::{Map, Value, json};

fn obj(v: Value) -> Map<String, Value> {
    v.as_object().cloned().unwrap_or_default()
}

/// Runs every session scenario against fresh stores made by `fresh`.
pub async fn session_store<S, F, Fut>(fresh: F)
where
    S: SessionStore + 'static,
    F: Fn() -> Fut,
    Fut: Future<Output = S>,
{
    create_get_delete(&fresh().await).await;
    commits_and_versions(&fresh().await).await;
    scoped_state(&fresh().await).await;
    events_in_order(&fresh().await).await;
    listing_and_isolation(&fresh().await).await;
    conversation_round_trip(&fresh().await).await;
    concurrent_commits(Arc::new(fresh().await)).await;
}

async fn create_get_delete(s: &impl SessionStore) {
    let k = SessionKey::new("app", "ada", "s1");
    assert!(
        s.get(&k, None).await.unwrap().is_none(),
        "[get] unknown session"
    );
    let made = s
        .create(&k, obj(json!({"topic": "billing"})))
        .await
        .unwrap();
    assert_eq!(made.version, 1, "[create] starts at version 1");
    assert_eq!(
        made.state.get("topic"),
        Some(&json!("billing")),
        "[create] initial state"
    );
    assert!(
        matches!(s.create(&k, Map::new()).await, Err(SessionError::Exists(_))),
        "[create] twice fails with Exists"
    );
    let got = s.get(&k, None).await.unwrap().unwrap();
    assert_eq!(
        (got.key.clone(), got.version, got.run.is_none()),
        (k.clone(), 1, true),
        "[get]"
    );
    assert!(
        s.delete(&k).await.unwrap(),
        "[delete] returns true when something was removed"
    );
    assert!(
        !s.delete(&k).await.unwrap(),
        "[delete] and false when there was nothing"
    );
    assert!(s.get(&k, None).await.unwrap().is_none(), "[delete] gone");
    assert!(
        matches!(
            s.commit(&k, Commit::new(1)).await,
            Err(SessionError::NotFound(_))
        ),
        "[commit] to a missing session fails with NotFound"
    );
}

async fn commits_and_versions(s: &impl SessionStore) {
    let k = SessionKey::new("app", "ada", "s1");
    s.create(&k, obj(json!({"a": 1, "b": 2}))).await.unwrap();
    let v = s
        .commit(
            &k,
            Commit::new(1)
                .set("a", 10)
                .set("b", Value::Null)
                .set("c", "x"),
        )
        .await
        .unwrap();
    assert_eq!(v, 2, "[commit] returns the next version");
    let got = s.get(&k, None).await.unwrap().unwrap();
    assert_eq!(got.version, 2, "[commit] version advances");
    assert_eq!(
        Value::Object(got.state),
        json!({"a": 10, "c": "x"}),
        "[commit] null removes, others set"
    );
    match s.commit(&k, Commit::new(1).set("a", 99)).await {
        Err(SessionError::Conflict {
            expected, actual, ..
        }) => {
            assert_eq!(
                (expected, actual),
                (1, 2),
                "[conflict] reports both versions"
            )
        }
        other => panic!("[conflict] a stale commit must fail with Conflict, got {other:?}"),
    }
    assert_eq!(
        s.get(&k, None).await.unwrap().unwrap().state.get("a"),
        Some(&json!(10)),
        "[conflict] a refused commit changes nothing"
    );
}

async fn scoped_state(s: &impl SessionStore) {
    let a1 = SessionKey::new("app", "ada", "s1");
    let a2 = SessionKey::new("app", "ada", "s2");
    let b1 = SessionKey::new("app", "bob", "s1");
    let other_app = SessionKey::new("other", "ada", "s1");
    let other_tenant = SessionKey::new("app", "ada", "s3").tenant("t2");
    for k in [&a1, &a2, &b1, &other_app, &other_tenant] {
        s.create(k, Map::new()).await.unwrap();
    }
    s.commit(
        &a1,
        Commit::new(1)
            .set("mine", 1)
            .set("user:name", "Ada")
            .set("app:motd", "hello")
            .set("temp:scratch", "gone"),
    )
    .await
    .unwrap();
    let st = |k: &SessionKey| {
        let k = k.clone();
        async move { s.get(&k, Some(0)).await.unwrap().unwrap().state }
    };
    assert_eq!(
        Value::Object(st(&a1).await),
        json!({"mine": 1, "user:name": "Ada", "app:motd": "hello"}),
        "[scopes] temp: keys are never saved"
    );
    assert_eq!(
        Value::Object(st(&a2).await),
        json!({"user:name": "Ada", "app:motd": "hello"}),
        "[scopes] user: and app: keys reach the user's other sessions"
    );
    assert_eq!(
        Value::Object(st(&b1).await),
        json!({"app:motd": "hello"}),
        "[scopes] app: keys reach other users"
    );
    assert_eq!(
        Value::Object(st(&other_app).await),
        json!({}),
        "[scopes] nothing crosses apps"
    );
    assert_eq!(
        Value::Object(st(&other_tenant).await),
        json!({}),
        "[scopes] nothing crosses tenants"
    );
    // shared keys merge key by key, and null removes
    s.commit(
        &a2,
        Commit::new(1)
            .set("user:lang", "en")
            .set("app:motd", Value::Null),
    )
    .await
    .unwrap();
    assert_eq!(
        Value::Object(st(&a1).await),
        json!({"mine": 1, "user:name": "Ada", "user:lang": "en"}),
        "[scopes] shared keys merge; null removes"
    );
    // initial state at creation may set shared keys too
    let a4 = SessionKey::new("app", "ada", "s4");
    s.create(&a4, obj(json!({"user:tier": "gold", "temp:x": 1})))
        .await
        .unwrap();
    assert_eq!(
        st(&a1).await.get("user:tier"),
        Some(&json!("gold")),
        "[scopes] create applies shared keys"
    );
    assert!(
        !st(&a4).await.contains_key("temp:x"),
        "[scopes] create drops temp: keys"
    );
    // deleting a session keeps the shared state
    s.delete(&a1).await.unwrap();
    assert_eq!(
        st(&a2).await.get("user:name"),
        Some(&json!("Ada")),
        "[scopes] delete keeps user state"
    );
}

async fn events_in_order(s: &impl SessionStore) {
    let k = SessionKey::new("app", "ada", "s1");
    s.create(&k, Map::new()).await.unwrap();
    let mut v = 1;
    for i in 0..5 {
        let e = SessionEvent::message(if i % 2 == 0 { "user" } else { "agent" }, format!("m{i}"))
            .with_delta(obj(json!({"n": i})))
            .with_run(format!("run_{i}"))
            .with_data(json!({"i": i}));
        v = s.commit(&k, Commit::new(v).event(e)).await.unwrap();
    }
    s.commit(
        &k,
        Commit::new(v)
            .event(SessionEvent::new("agent", EventKind::ToolCall, "m5"))
            .event(SessionEvent::new("agent", EventKind::Custom, "m6")),
    )
    .await
    .unwrap();
    let all = s.get(&k, None).await.unwrap().unwrap().events;
    let texts: Vec<_> = all.iter().map(|e| e.text.as_str()).collect();
    assert_eq!(
        texts,
        ["m0", "m1", "m2", "m3", "m4", "m5", "m6"],
        "[events] oldest first, all of them"
    );
    assert_eq!(
        (
            all[1].author.as_str(),
            all[1].kind,
            all[1].run_id.as_deref(),
            &all[1].data
        ),
        ("agent", EventKind::Message, Some("run_1"), &json!({"i": 1})),
        "[events] fields survive"
    );
    assert_eq!(
        all[3].state_delta.get("n"),
        Some(&json!(3)),
        "[events] delta survives"
    );
    let recent = s.get(&k, Some(2)).await.unwrap().unwrap().events;
    let texts: Vec<_> = recent.iter().map(|e| e.text.as_str()).collect();
    assert_eq!(
        texts,
        ["m5", "m6"],
        "[events] the most recent n, oldest first"
    );
    assert!(
        s.get(&k, Some(0)).await.unwrap().unwrap().events.is_empty(),
        "[events] zero means none"
    );
    s.delete(&k).await.unwrap();
    s.create(&k, Map::new()).await.unwrap();
    assert!(
        s.get(&k, None).await.unwrap().unwrap().events.is_empty(),
        "[events] a deleted session's events are gone"
    );
}

async fn listing_and_isolation(s: &impl SessionStore) {
    let ada = SessionOwner::new("app", "ada");
    for id in ["s1", "s2", "s3"] {
        s.create(&ada.session(id), Map::new()).await.unwrap();
    }
    s.create(&SessionKey::new("app", "bob", "s9"), Map::new())
        .await
        .unwrap();
    s.create(
        &SessionKey::new("app", "ada", "s8").tenant("t2"),
        Map::new(),
    )
    .await
    .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    s.commit(&ada.session("s1"), Commit::new(1).set("x", 1))
        .await
        .unwrap();
    let ids: Vec<String> = s
        .list(&ada)
        .await
        .unwrap()
        .into_iter()
        .map(|i| i.id)
        .collect();
    assert_eq!(
        ids.len(),
        3,
        "[list] only the owner's sessions, in their tenant: {ids:?}"
    );
    assert_eq!(ids[0], "s1", "[list] most recently updated first");
    let mut sorted = ids.clone();
    sorted.sort();
    assert_eq!(
        sorted,
        ["s1", "s2", "s3"],
        "[list] every session of the owner"
    );
    assert!(
        s.get(&SessionKey::new("app", "bob", "s1"), None)
            .await
            .unwrap()
            .is_none(),
        "[isolation] another user's id is another session"
    );
    assert!(
        s.list(&SessionOwner::new("app", "ada").tenant("t2"))
            .await
            .unwrap()
            .len()
            == 1,
        "[list] per tenant"
    );
}

async fn conversation_round_trip(s: &impl SessionStore) {
    let k = SessionKey::new("app", "ada", "s1");
    s.create(&k, Map::new()).await.unwrap();
    let mut run = RunState::new("run_1");
    run.output = Some("hello".into());
    s.commit(&k, Commit::new(1).run(run.clone())).await.unwrap();
    assert_eq!(
        s.get(&k, Some(0)).await.unwrap().unwrap().run,
        Some(run.clone()),
        "[run] the conversation round-trips"
    );
    s.commit(&k, Commit::new(2).set("x", 1)).await.unwrap();
    assert_eq!(
        s.get(&k, Some(0)).await.unwrap().unwrap().run,
        Some(run),
        "[run] a commit without one keeps the stored conversation"
    );
}

async fn concurrent_commits<S: SessionStore + 'static>(s: Arc<S>) {
    let k = SessionKey::new("app", "ada", "s1");
    s.create(&k, Map::new()).await.unwrap();
    let mut tasks = vec![];
    for i in 0..8 {
        let (s, k) = (s.clone(), k.clone());
        tasks.push(tokio::spawn(async move {
            s.commit(&k, Commit::new(1).set(format!("k{i}"), i)).await
        }));
    }
    let mut ok = 0;
    for t in tasks {
        match t.await.unwrap() {
            Ok(v) => {
                assert_eq!(v, 2, "[concurrency] the winner moves to version 2");
                ok += 1;
            }
            Err(SessionError::Conflict { .. }) => {}
            Err(e) => panic!("[concurrency] losers must see Conflict, got {e}"),
        }
    }
    assert_eq!(
        ok, 1,
        "[concurrency] exactly one commit based on version 1 succeeds"
    );
    let got = s.get(&k, None).await.unwrap().unwrap();
    assert_eq!(
        (got.version, got.state.len()),
        (2, 1),
        "[concurrency] only the winner's change is kept"
    );
}

/// Runs every artifact scenario against fresh stores made by `fresh`.
pub async fn artifact_store<S, F, Fut>(fresh: F)
where
    S: ArtifactStore + 'static,
    F: Fn() -> Fut,
    Fut: Future<Output = S>,
{
    versions(&fresh().await).await;
    scopes_and_listing(&fresh().await).await;
    binary_and_names(&fresh().await).await;
    concurrent_saves(Arc::new(fresh().await)).await;
}

async fn versions(s: &impl ArtifactStore) {
    let k = SessionKey::new("app", "ada", "s1");
    assert!(
        s.load(&k, "a.txt", None).await.unwrap().is_none(),
        "[load] unknown name"
    );
    let v1 = s.save(&k, "a.txt", &Artifact::text("one")).await.unwrap();
    let v2 = s
        .save(&k, "a.txt", &Artifact::new("text/markdown", "# two"))
        .await
        .unwrap();
    assert_eq!(
        (v1.version, v2.version),
        (1, 2),
        "[save] versions start at 1 and count up"
    );
    assert_eq!(
        (v2.name.as_str(), v2.mime_type.as_str(), v2.size),
        ("a.txt", "text/markdown", 5),
        "[save] info"
    );
    let (info, latest) = s.load(&k, "a.txt", None).await.unwrap().unwrap();
    assert_eq!(
        (info.version, latest.as_text()),
        (2, Some("# two")),
        "[load] latest by default"
    );
    assert_eq!(latest.mime_type, "text/markdown", "[load] type survives");
    let (_, first) = s.load(&k, "a.txt", Some(1)).await.unwrap().unwrap();
    assert_eq!(first.as_text(), Some("one"), "[load] a specific version");
    assert!(
        s.load(&k, "a.txt", Some(3)).await.unwrap().is_none(),
        "[load] unknown version"
    );
    let vs: Vec<u64> = s
        .versions(&k, "a.txt")
        .await
        .unwrap()
        .iter()
        .map(|i| i.version)
        .collect();
    assert_eq!(vs, [1, 2], "[versions] oldest first");
    assert!(
        s.delete(&k, "a.txt").await.unwrap(),
        "[delete] true when something was removed"
    );
    assert!(
        !s.delete(&k, "a.txt").await.unwrap(),
        "[delete] false when nothing was"
    );
    assert!(
        s.load(&k, "a.txt", None).await.unwrap().is_none(),
        "[delete] every version gone"
    );
    assert_eq!(
        s.save(&k, "a.txt", &Artifact::text("again"))
            .await
            .unwrap()
            .version,
        1,
        "[delete] a name saved again starts over"
    );
}

async fn scopes_and_listing(s: &impl ArtifactStore) {
    let s1 = SessionKey::new("app", "ada", "s1");
    let s2 = SessionKey::new("app", "ada", "s2");
    let bob = SessionKey::new("app", "bob", "s1");
    let t2 = SessionKey::new("app", "ada", "s1").tenant("t2");
    s.save(&s1, "notes.md", &Artifact::text("s1 notes"))
        .await
        .unwrap();
    s.save(
        &s1,
        "user:profile.json",
        &Artifact::new("application/json", "{}"),
    )
    .await
    .unwrap();
    s.save(&s2, "draft.txt", &Artifact::text("s2"))
        .await
        .unwrap();
    assert_eq!(
        s.list(&s1).await.unwrap(),
        ["notes.md", "user:profile.json"],
        "[list] session and user names, sorted"
    );
    assert_eq!(
        s.list(&s2).await.unwrap(),
        ["draft.txt", "user:profile.json"],
        "[scopes] user: names reach other sessions"
    );
    assert!(
        s.load(&s2, "notes.md", None).await.unwrap().is_none(),
        "[scopes] session names stay in the session"
    );
    assert!(
        s.load(&s2, "user:profile.json", None)
            .await
            .unwrap()
            .is_some(),
        "[scopes] user: names load anywhere"
    );
    assert!(
        s.list(&bob).await.unwrap().is_empty(),
        "[isolation] nothing crosses users"
    );
    assert!(
        s.list(&t2).await.unwrap().is_empty(),
        "[isolation] nothing crosses tenants"
    );
    assert!(
        s.load(&bob, "user:profile.json", None)
            .await
            .unwrap()
            .is_none(),
        "[isolation] user: is per user"
    );
}

async fn binary_and_names(s: &impl ArtifactStore) {
    let k = SessionKey::new("app", "ada", "s1");
    let bytes: Vec<u8> = (0..=255).chain([b'\n', 0, b'\n']).collect();
    s.save(
        &k,
        "blob.bin",
        &Artifact::new("application/octet-stream", bytes.clone()),
    )
    .await
    .unwrap();
    assert_eq!(
        s.load(&k, "blob.bin", None).await.unwrap().unwrap().1.data,
        bytes,
        "[binary] bytes survive"
    );
    s.save(&k, "empty", &Artifact::text("")).await.unwrap();
    assert!(
        s.load(&k, "empty", None)
            .await
            .unwrap()
            .unwrap()
            .1
            .data
            .is_empty(),
        "[binary] empty content"
    );
    for bad in ["../escape", "a/b", "", ".hidden"] {
        assert!(
            matches!(
                s.save(&k, bad, &Artifact::text("x")).await,
                Err(SessionError::Invalid(_))
            ),
            "[names] `{bad}` is refused"
        );
    }
    let odd = SessionKey::new("app/../x", "ad a", "s/1");
    s.save(&odd, "ok.txt", &Artifact::text("x")).await.unwrap();
    assert_eq!(
        s.list(&odd).await.unwrap(),
        ["ok.txt"],
        "[names] odd ids are just ids"
    );
}

async fn concurrent_saves<S: ArtifactStore + 'static>(s: Arc<S>) {
    let k = SessionKey::new("app", "ada", "s1");
    let mut tasks = vec![];
    for i in 0..8 {
        let (s, k) = (s.clone(), k.clone());
        tasks.push(tokio::spawn(async move {
            s.save(&k, "log.txt", &Artifact::text(format!("{i}")))
                .await
                .unwrap()
                .version
        }));
    }
    let mut got = vec![];
    for t in tasks {
        got.push(t.await.unwrap());
    }
    got.sort_unstable();
    assert_eq!(
        got,
        (1..=8).collect::<Vec<_>>(),
        "[concurrency] every save gets its own version"
    );
    assert_eq!(
        s.versions(&k, "log.txt").await.unwrap().len(),
        8,
        "[concurrency] none is lost"
    );
}
