//! A behaviour suite every [`CheckpointStore`] must pass:
//! `ruxiq_testkit::conformance::checkpoint_store(|| async { MyStore::fresh().await })`.
//! The factory must return an **empty** store each time it is called.

use std::future::Future;

use futures_util::future::join_all;
use ruxiq_graph::{Checkpoint, CheckpointStore, GraphError, Source, ThreadKey};
use ruxiq_tools::Principal;
use serde_json::json;

fn cp(seq: u64) -> Checkpoint {
    Checkpoint::new(
        seq,
        Source::Step,
        json!({"n": seq, "text": "héllo \"q\" \n ✓", "big": u64::MAX, "f": 0.1, "none": null}),
    )
}

/// Runs every scenario against fresh stores made by `fresh`.
pub async fn checkpoint_store<S, F, Fut>(fresh: F)
where
    S: CheckpointStore,
    F: Fn() -> Fut,
    Fut: Future<Output = S>,
{
    round_trip(&fresh().await).await;
    replace_and_conflict(&fresh().await).await;
    listing(&fresh().await).await;
    owners_are_separate(&fresh().await).await;
    deleting(&fresh().await).await;
    thread_listing(&fresh().await).await;
    one_of_many_wins(&fresh().await).await;
}

async fn round_trip(s: &impl CheckpointStore) {
    let key = ThreadKey::new("g", "t ünï'\"\\");
    assert!(
        s.get(&key, None).await.unwrap().is_none(),
        "[get] unknown thread"
    );
    let mut c = cp(0);
    c.parent = Some("cp_parent".into());
    c.joins
        .insert("[\"a\"]".into(), ["a".to_string()].into_iter().collect());
    c.metadata.insert("who".into(), json!("me"));
    c.tasks = serde_json::from_value(json!([
        {"id": "t1", "node": "a", "item": {"x": 1}, "answers": {"t1:0": true}, "saved": {"k": [1]}},
        {"id": "t2", "node": "b", "result": {"update": {"n": 1}, "goto": [{"node": "c"}]}},
        {"id": "t3", "node": "c", "interrupts": [{"id": "t3:0", "node": "c", "payload": "?"}], "error": "boom"},
    ]))
    .unwrap();
    s.put(&key, &c).await.unwrap();
    assert_eq!(
        s.get(&key, None).await.unwrap().as_ref(),
        Some(&c),
        "[round trip] the checkpoint comes back exactly"
    );
    assert_eq!(
        s.get(&key, Some(&c.id)).await.unwrap().as_ref(),
        Some(&c),
        "[get] by id"
    );
    assert!(
        s.get(&key, Some("nope")).await.unwrap().is_none(),
        "[get] unknown id"
    );
}

async fn replace_and_conflict(s: &impl CheckpointStore) {
    let key = ThreadKey::new("g", "t");
    let mut c = cp(3);
    s.put(&key, &c).await.unwrap();
    c.state = json!({"changed": true});
    s.put(&key, &c).await.unwrap();
    assert_eq!(
        s.get(&key, None).await.unwrap().as_ref(),
        Some(&c),
        "[put] the same checkpoint is replaced"
    );
    assert!(
        matches!(s.put(&key, &cp(3)).await, Err(GraphError::Concurrent)),
        "[put] a taken seq is refused with GraphError::Concurrent"
    );
    assert_eq!(
        s.get(&key, None).await.unwrap().as_ref(),
        Some(&c),
        "[put] a refused checkpoint changes nothing"
    );
}

async fn listing(s: &impl CheckpointStore) {
    let key = ThreadKey::new("g", "t");
    let all: Vec<Checkpoint> = (0..12).map(cp).collect();
    for c in &all {
        s.put(&key, c).await.unwrap();
    }
    let seqs = |v: Vec<Checkpoint>| v.into_iter().map(|c| c.seq).collect::<Vec<_>>();
    assert_eq!(
        s.get(&key, None).await.unwrap().unwrap().seq,
        11,
        "[get] the newest is the highest seq (numerically)"
    );
    assert_eq!(
        seqs(s.list(&key, None, 3).await.unwrap()),
        [11, 10, 9],
        "[list] newest first, limited"
    );
    assert_eq!(
        seqs(s.list(&key, Some(2), 10).await.unwrap()),
        [1, 0],
        "[list] before excludes the given seq"
    );
    assert!(
        s.list(&key, Some(0), 10).await.unwrap().is_empty(),
        "[list] nothing before the first"
    );
    assert!(
        s.list(&key, None, 0).await.unwrap().is_empty(),
        "[list] limit 0"
    );
}

async fn owners_are_separate(s: &impl CheckpointStore) {
    let p = |t: Option<&str>, u: Option<&str>| {
        let mut p = Principal::anonymous();
        p.tenant = t.map(String::from);
        p.subject = u.map(String::from);
        p
    };
    let mut keys = vec![ThreadKey::new("g", "t"), ThreadKey::new("h", "t")];
    for who in [
        p(Some("acme"), Some("alice")),
        p(Some("acme"), Some("bob")),
        p(Some("other"), Some("alice")),
        p(Some("acme"), None),
        p(None, Some("alice")),
        p(Some(""), Some("")),
    ] {
        keys.push(ThreadKey::new("g", "t").owned_by(&who));
    }
    for k in &keys {
        assert!(
            s.get(k, None).await.unwrap().is_none(),
            "[isolation] {k:?} sees another owner's thread"
        );
        let c = cp(0);
        s.put(k, &c).await.unwrap();
        for other in keys.iter().filter(|o| *o != k) {
            assert!(
                s.get(other, Some(&c.id)).await.unwrap().is_none(),
                "[isolation] {other:?} can read a checkpoint of {k:?} by id"
            );
        }
    }
    for k in &keys {
        assert_eq!(s.list(k, None, 10).await.unwrap().len(), 1, "[isolation]");
        assert_eq!(s.threads(k, None, 10).await.unwrap(), ["t"], "[isolation]");
    }
    assert!(s.delete_thread(&keys[0]).await.unwrap());
    for k in &keys[1..] {
        assert!(
            s.get(k, None).await.unwrap().is_some(),
            "[isolation] deleting one owner's thread leaves the others"
        );
    }
}

async fn deleting(s: &impl CheckpointStore) {
    let key = ThreadKey::new("g", "t");
    assert!(
        !s.delete_thread(&key).await.unwrap(),
        "[delete_thread] false when there was none"
    );
    assert_eq!(s.delete_after(&key, 0).await.unwrap(), 0);
    for i in 0..5 {
        s.put(&key, &cp(i)).await.unwrap();
    }
    assert_eq!(
        s.delete_after(&key, 2).await.unwrap(),
        2,
        "[delete_after] returns how many"
    );
    assert_eq!(s.get(&key, None).await.unwrap().unwrap().seq, 2);
    s.put(&key, &cp(3)).await.unwrap();
    assert!(
        s.delete_thread(&key).await.unwrap(),
        "[delete_thread] true when removed"
    );
    assert!(s.get(&key, None).await.unwrap().is_none());
    assert!(s.threads(&key, None, 10).await.unwrap().is_empty());
}

async fn thread_listing(s: &impl CheckpointStore) {
    for t in ["b", "d", "a", "c"] {
        for i in 0..2 {
            s.put(&ThreadKey::new("g", t), &cp(i)).await.unwrap();
        }
    }
    let scope = ThreadKey::new("g", "");
    assert_eq!(
        s.threads(&scope, None, 3).await.unwrap(),
        ["a", "b", "c"],
        "[threads] sorted, once each, limited"
    );
    assert_eq!(
        s.threads(&scope, Some("b"), 10).await.unwrap(),
        ["c", "d"],
        "[threads] after excludes the given id"
    );
}

async fn one_of_many_wins(s: &impl CheckpointStore) {
    let key = ThreadKey::new("g", "t");
    let all: Vec<Checkpoint> = (0..8).map(|_| cp(0)).collect();
    let results = join_all(all.iter().map(|c| s.put(&key, c))).await;
    let won: Vec<_> = results
        .iter()
        .zip(&all)
        .filter(|(r, _)| r.is_ok())
        .collect();
    assert_eq!(
        won.len(),
        1,
        "[concurrency] exactly one of several runs gets a seq"
    );
    assert_eq!(
        s.get(&key, None).await.unwrap().as_ref(),
        Some(won[0].1),
        "[concurrency] and it is the one stored"
    );
}
