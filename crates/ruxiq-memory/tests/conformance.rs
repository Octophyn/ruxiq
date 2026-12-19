use ruxiq_memory::*;
use ruxiq_testkit::conformance;

#[tokio::test]
async fn the_in_memory_store_passes_the_memory_store_suite() {
    conformance::memory_store(|| async { InMemoryStore::new() }).await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn the_sqlite_store_passes_the_memory_store_suite() {
    conformance::memory_store(|| async { SqliteStore::in_memory().unwrap() }).await;
}
