//! Every built-in store passes the same behaviour suites as custom ones must.

use std::sync::Arc;

use ruxiq_session::*;
use ruxiq_testkit::conformance::{artifact_store, session_store};

#[tokio::test]
async fn in_memory_sessions() {
    session_store(|| async { InMemorySessions::new() }).await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn sqlite_sessions() {
    session_store(|| async { SqliteSessions::in_memory().unwrap() }).await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn sqlite_sessions_survive_reopening() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s.db");
    let k = SessionKey::new("app", "ada", "s1");
    {
        let s = SqliteSessions::open(&path).unwrap();
        s.create(&k, Default::default()).await.unwrap();
        s.commit(&k, Commit::new(1).set("user:name", "Ada"))
            .await
            .unwrap();
    }
    let s = SqliteSessions::open(&path).unwrap();
    let got = s.get(&k, None).await.unwrap().unwrap();
    assert_eq!(
        (got.version, got.state.get("user:name").cloned()),
        (2, Some("Ada".into()))
    );
}

#[tokio::test]
async fn in_memory_artifacts() {
    artifact_store(|| async { InMemoryArtifacts::new() }).await;
}

#[tokio::test]
async fn limited_artifacts_pass_through() {
    artifact_store(|| async { LimitedArtifacts::new(Arc::new(InMemoryArtifacts::new())) }).await;
}

#[tokio::test]
async fn file_system_artifacts() {
    let root = tempfile::tempdir().unwrap();
    let n = std::sync::atomic::AtomicUsize::new(0);
    artifact_store(|| {
        let dir = root.path().join(
            n.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                .to_string(),
        );
        async move { FsArtifacts::new(dir) }
    })
    .await;
}

#[tokio::test]
async fn file_system_artifacts_stay_inside_their_root() {
    let root = tempfile::tempdir().unwrap();
    let inner = root.path().join("store");
    let s = FsArtifacts::new(&inner);
    let k = SessionKey::new("..", "..", "..").tenant("..");
    s.save(&k, "user:x", &Artifact::text("x")).await.unwrap();
    let outside: Vec<_> = std::fs::read_dir(root.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(outside, ["store"], "nothing written next to the root");
}

#[cfg(feature = "object-store")]
#[tokio::test]
async fn object_store_artifacts() {
    artifact_store(|| async {
        ObjectStoreArtifacts::new(Arc::new(object_store::memory::InMemory::new()), "ruxiq")
    })
    .await;
}

#[cfg(feature = "object-store")]
#[tokio::test]
async fn object_store_artifacts_on_local_files() {
    let root = tempfile::tempdir().unwrap();
    let n = std::sync::atomic::AtomicUsize::new(0);
    artifact_store(|| {
        let dir = root.path().join(
            n.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                .to_string(),
        );
        std::fs::create_dir_all(&dir).unwrap();
        async move {
            ObjectStoreArtifacts::new(
                Arc::new(object_store::local::LocalFileSystem::new_with_prefix(dir).unwrap()),
                "",
            )
        }
    })
    .await;
}
