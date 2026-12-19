use ruxiq_graph::InMemoryCheckpoints;
use ruxiq_testkit::conformance::checkpoint_store;

#[tokio::test]
async fn the_in_memory_store_passes_the_suite() {
    checkpoint_store(|| async { InMemoryCheckpoints::new() }).await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn the_sqlite_store_passes_the_suite() {
    checkpoint_store(|| async { ruxiq_graph::SqliteCheckpoints::in_memory().unwrap() }).await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn sqlite_threads_survive_reopening_the_file() {
    use ruxiq_graph::{
        Checkpoint, CheckpointStore, GraphError, Source, SqliteCheckpoints, ThreadKey,
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("threads.db");
    let key = ThreadKey::new("g", "t");
    let cp = Checkpoint::new(0, Source::Input, serde_json::json!({"a": 1}));
    SqliteCheckpoints::open(&path)
        .unwrap()
        .put(&key, &cp)
        .await
        .unwrap();
    // two processes with the file open see each other's checkpoints
    let (a, b) = (
        SqliteCheckpoints::open(&path).unwrap(),
        SqliteCheckpoints::open(&path).unwrap(),
    );
    assert_eq!(a.get(&key, None).await.unwrap(), Some(cp));
    a.put(
        &key,
        &Checkpoint::new(1, Source::Step, serde_json::json!({})),
    )
    .await
    .unwrap();
    assert!(matches!(
        b.put(
            &key,
            &Checkpoint::new(1, Source::Step, serde_json::json!({}))
        )
        .await,
        Err(GraphError::Concurrent)
    ));
}
