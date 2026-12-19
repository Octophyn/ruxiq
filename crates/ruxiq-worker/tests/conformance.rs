use ruxiq_testkit::conformance;
use ruxiq_worker::*;

#[tokio::test]
async fn the_in_memory_store_passes_the_job_store_suite() {
    conformance::job_store(|| async { InMemoryJobStore::new() }).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_sqlite_store_passes_the_job_store_suite() {
    conformance::job_store(|| async { SqliteJobStore::in_memory().unwrap() }).await;
}
