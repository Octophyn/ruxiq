use ruxiq_agent::*;
use ruxiq_testkit::conformance;

#[tokio::test]
async fn the_in_memory_store_passes_the_run_store_suite() {
    conformance::run_store(|| async { InMemoryRunStore::new() }).await;
}

#[tokio::test]
async fn the_file_store_passes_the_run_store_suite() {
    let n = std::sync::atomic::AtomicUsize::new(0);
    let base = std::env::temp_dir().join(format!("run-conf-{}", std::process::id()));
    conformance::run_store(|| {
        let dir = base.join(
            n.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                .to_string(),
        );
        async move { FileRunStore::open(dir).await.unwrap() }
    })
    .await;
    let _ = std::fs::remove_dir_all(&base);
}
