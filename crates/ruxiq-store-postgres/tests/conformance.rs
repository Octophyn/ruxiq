//! Needs a PostgreSQL server: set `RUXIQ_TEST_POSTGRES=postgres://user:pw@host:port/db`. Without it these tests are skipped.
//!
//!     podman run -d --name ruxiq-pg -e POSTGRES_PASSWORD=pw -e POSTGRES_USER=ruxiq -e POSTGRES_DB=ruxiq -p 55432:5432 postgres:17-alpine
//!     RUXIQ_TEST_POSTGRES=postgres://ruxiq:pw@127.0.0.1:55432/ruxiq cargo test -p ruxiq-store-postgres

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use ruxiq_store_postgres::PostgresStore;

fn url() -> Option<String> {
    let u = std::env::var("RUXIQ_TEST_POSTGRES").ok();
    if u.is_none() {
        eprintln!("skipped: set RUXIQ_TEST_POSTGRES to run the PostgreSQL tests");
    }
    u
}

static N: AtomicUsize = AtomicUsize::new(0);

/// A store in a schema of its own, so scenarios start empty and cannot disturb each other.
async fn fresh(url: &str) -> PostgresStore {
    let schema = format!(
        "t_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::SeqCst)
    );
    PostgresStore::with_schema(url, &schema)
        .await
        .expect("connect")
}

#[tokio::test]
async fn passes_the_run_store_suite() {
    let Some(url) = url() else { return };
    ruxiq_testkit::conformance::run_store(|| fresh(&url)).await;
}

#[tokio::test]
async fn passes_the_memory_store_suite() {
    let Some(url) = url() else { return };
    ruxiq_testkit::conformance::memory_store(|| fresh(&url)).await;
}

#[tokio::test]
async fn passes_the_state_store_suite() {
    let Some(url) = url() else { return };
    ruxiq_testkit::conformance::state_store(|| fresh(&url)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn passes_the_checkpoint_store_suite() {
    let Some(url) = url() else { return };
    ruxiq_testkit::conformance::checkpoint_store(|| fresh(&url)).await;
}

#[tokio::test]
async fn checkpoints_may_contain_any_text_a_model_writes() {
    use ruxiq_graph::{Checkpoint, CheckpointStore, Source, ThreadKey};
    let Some(url) = url() else { return };
    let s = fresh(&url).await;
    let cp = Checkpoint::new(
        0,
        Source::Input,
        serde_json::json!({"text": "nul \0 inside"}),
    );
    let key = ThreadKey::new("g", "t");
    s.put(&key, &cp).await.unwrap();
    assert_eq!(s.get(&key, None).await.unwrap(), Some(cp));
}

#[tokio::test]
async fn passes_the_cache_suite() {
    let Some(url) = url() else { return };
    ruxiq_testkit::conformance::cache(|| fresh(&url)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn passes_the_job_store_suite() {
    let Some(url) = url() else { return };
    ruxiq_testkit::conformance::job_store(|| fresh(&url)).await;
}

/// What the suites cannot show: several independent clients (as in several pods) sharing one database.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn separate_clients_share_one_queue_without_duplicates() {
    use ruxiq_worker::{Eligible, JobStore, NewJob};
    let Some(url) = url() else { return };
    let schema = format!("shared_{}", std::process::id());
    let producer = PostgresStore::with_schema(&url, &schema).await.unwrap();
    let workers: Vec<Arc<PostgresStore>> = {
        let mut v = vec![];
        for _ in 0..4 {
            v.push(Arc::new(
                PostgresStore::with_schema(&url, &schema).await.unwrap(),
            )); // four "pods", four pools
        }
        v
    };
    for i in 0..60u64 {
        producer
            .enqueue(NewJob::new("a", format!("j{i}")), 1_000 + i)
            .await
            .unwrap();
    }
    let accept: Eligible = Arc::new(|_| true);
    let mut tasks = vec![];
    for (w, store) in workers.iter().enumerate() {
        let (store, accept) = (store.clone(), accept.clone());
        tasks.push(tokio::spawn(async move {
            let mut mine = vec![];
            while let Some(j) = store
                .claim(&format!("pod{w}"), 5_000, 60_000, accept.clone())
                .await
                .unwrap()
            {
                mine.push(j.id);
            }
            mine
        }));
    }
    let mut all = vec![];
    for t in tasks {
        all.extend(t.await.unwrap());
    }
    let n = all.len();
    all.sort();
    all.dedup();
    assert_eq!(
        (n, all.len()),
        (60, 60),
        "four independent clients received every job exactly once"
    );
    // ids made by different clients at the same millisecond never collide (60 inserts above succeeded with unique ids)
    assert_eq!(producer.counts().await.unwrap().running, 60);
}

/// The cancel flag travels through the database: one client asks, another (the one "running" the run) sees it.
#[tokio::test]
async fn a_cancel_requested_through_one_client_is_seen_by_another() {
    use ruxiq_agent::RunStore;
    let Some(url) = url() else { return };
    let schema = format!("cancel_{}", std::process::id());
    let a = PostgresStore::with_schema(&url, &schema).await.unwrap();
    let b = PostgresStore::with_schema(&url, &schema).await.unwrap();
    assert!(a.request_cancel("run_1").await.unwrap());
    assert!(b.take_cancel_request("run_1").await.unwrap());
    assert!(!a.take_cancel_request("run_1").await.unwrap());
}

/// Several processes starting together all run the migrations.
#[tokio::test]
async fn concurrent_migrations_are_safe() {
    let Some(url) = url() else { return };
    let schema = format!("mig_{}", std::process::id());
    let results = futures_join(
        (0..6)
            .map(|_| {
                let (u, s) = (url.clone(), schema.clone());
                tokio::spawn(async move { PostgresStore::with_schema(&u, &s).await.map(|_| ()) })
            })
            .collect(),
    )
    .await;
    assert!(results.iter().all(|r| r.is_ok()), "{results:?}");
}

async fn futures_join<T: Send + 'static>(handles: Vec<tokio::task::JoinHandle<T>>) -> Vec<T> {
    let mut out = vec![];
    for h in handles {
        out.push(h.await.unwrap());
    }
    out
}

#[tokio::test]
async fn schema_names_are_validated_and_cache_expiry_uses_the_database_clock() {
    use ruxiq_cache::Cache;
    let Some(url) = url() else { return };
    assert!(
        PostgresStore::with_schema(&url, "bad; DROP TABLE x")
            .await
            .is_err(),
        "schema names are letters, digits and underscores only"
    );
    let s = fresh(&url).await;
    s.put("k", serde_json::json!(1), Some(Duration::from_secs(1)))
        .await;
    assert!(s.get("k").await.is_some());
    tokio::time::sleep(Duration::from_millis(1300)).await;
    assert!(s.get("k").await.is_none());
    s.put("old", serde_json::json!(1), Some(Duration::from_millis(1)))
        .await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(s.purge_expired_cache().await.unwrap() >= 1);
}

fn counting_agent(
    store: Option<Arc<PostgresStore>>,
    slow: Option<Arc<AtomicUsize>>,
) -> Arc<ruxiq_agent::Agent> {
    use ruxiq_tools::{FnTool, NoArgs, ToolError};
    // answers "ok" however often it is asked (a stateless model), optionally after a slow tool call
    struct Always;
    #[async_trait::async_trait]
    impl ruxiq_models::llm::LLM for Always {
        fn provider(&self) -> &str {
            "t"
        }
        fn model(&self) -> &str {
            "t"
        }
        async fn run(
            &self,
            p: ruxiq_models::prompt::Prompt,
        ) -> Result<ruxiq_models::response::ChatResponse, ruxiq_models::error::ModelError> {
            let wants_tool = !p.tools.is_empty()
                && !p
                    .history
                    .iter()
                    .any(|m| m.role == ruxiq_models::prompt::Role::Tool);
            let calls = if wants_tool {
                vec![ruxiq_models::tool::ToolCall::new(
                    "c1",
                    "work",
                    serde_json::json!({}),
                )]
            } else {
                vec![]
            };
            Ok(
                ruxiq_models::response::ChatResponse::new(if wants_tool { "" } else { "ok" }, "t")
                    .with_usage(ruxiq_models::response::TokenUsage::new(1, 1))
                    .with_tool_calls(calls),
            )
        }
        async fn stream(
            &self,
            _: ruxiq_models::prompt::Prompt,
        ) -> Result<ruxiq_models::response::ChatStream, ruxiq_models::error::ModelError> {
            Err(ruxiq_models::error::ModelError::Unsupported("x".into()))
        }
        async fn run_json(
            &self,
            p: ruxiq_models::prompt::Prompt,
            _: serde_json::Value,
        ) -> Result<ruxiq_models::response::ChatResponse, ruxiq_models::error::ModelError> {
            self.run(p).await
        }
    }
    let counter = slow.clone();
    let tool = FnTool::new("work", "does the work", move |_: NoArgs| {
        let c = counter.clone();
        async move {
            if let Some(c) = &c {
                c.fetch_add(1, Ordering::SeqCst);
            }
            Ok::<_, ToolError>("worked")
        }
    });
    let mut b = ruxiq_agent::Agent::builder(Arc::new(Always)).tool(Arc::new(tool));
    if let Some(s) = store {
        b = b.run_store(s);
    }
    Arc::new(b.build().unwrap())
}

/// Two worker pools in two "pods" over one database: every job runs exactly once, and results are visible to both.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_worker_pools_over_one_database_run_every_job_once() {
    use ruxiq_worker::{JobStatus, NewJob, WorkerPool};
    let Some(url) = url() else { return };
    let schema = format!("pools_{}", std::process::id());
    let runs = Arc::new(AtomicUsize::new(0));
    let mk = |name: &'static str| {
        let (url, schema, runs) = (url.clone(), schema.clone(), runs.clone());
        async move {
            let store = Arc::new(PostgresStore::with_schema(&url, &schema).await.unwrap());
            WorkerPool::builder(store)
                .agent("a", counting_agent(None, Some(runs)))
                .workers(3)
                .poll_interval(Duration::from_millis(20))
                .lease(Duration::from_secs(5))
                .start()
                .map(|p| (name, p))
                .unwrap()
        }
    };
    let (_, pod1) = mk("pod1").await;
    let (_, pod2) = mk("pod2").await;
    let mut ids = vec![];
    for i in 0..40 {
        let pool = if i % 2 == 0 { &pod1 } else { &pod2 };
        ids.push(
            pool.enqueue(NewJob::new("a", format!("job {i}")))
                .await
                .unwrap()
                .id,
        );
    }
    for id in &ids {
        let job = pod1.wait(id, Duration::from_secs(60)).await.unwrap();
        assert_eq!(job.status, JobStatus::Completed, "{:?}", job.error);
    }
    assert_eq!(
        runs.load(Ordering::SeqCst),
        40,
        "each job's tool ran exactly once across both pods"
    );
    let counts = pod1.store().counts().await.unwrap();
    assert_eq!((counts.completed, counts.dead), (40, 0));
    pod1.shutdown(Duration::from_secs(2)).await;
    pod2.shutdown(Duration::from_secs(2)).await;
}

/// A run executing in one "instance" is cancelled by a request made through another, via the database.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_agent_run_is_cancelled_from_another_instance_through_the_database() {
    use ruxiq_agent::{RunOptions, RunStatus};
    let Some(url) = url() else { return };
    let schema = format!("agentcancel_{}", std::process::id());
    let a_store = Arc::new(PostgresStore::with_schema(&url, &schema).await.unwrap());
    let b_store = Arc::new(PostgresStore::with_schema(&url, &schema).await.unwrap());
    // a tool that takes long enough to cancel
    let started = Arc::new(AtomicUsize::new(0));
    let s2 = started.clone();
    let slow = ruxiq_tools::FnTool::new("work", "slow", move |_: ruxiq_tools::NoArgs| {
        let s = s2.clone();
        async move {
            s.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_secs(30)).await;
            Ok::<_, ruxiq_tools::ToolError>("finished")
        }
    });
    struct Always;
    #[async_trait::async_trait]
    impl ruxiq_models::llm::LLM for Always {
        fn provider(&self) -> &str {
            "t"
        }
        fn model(&self) -> &str {
            "t"
        }
        async fn run(
            &self,
            _: ruxiq_models::prompt::Prompt,
        ) -> Result<ruxiq_models::response::ChatResponse, ruxiq_models::error::ModelError> {
            Ok(ruxiq_models::response::ChatResponse::new("", "t")
                .with_usage(ruxiq_models::response::TokenUsage::new(1, 1))
                .with_tool_calls(vec![ruxiq_models::tool::ToolCall::new(
                    "c1",
                    "work",
                    serde_json::json!({}),
                )]))
        }
        async fn stream(
            &self,
            _: ruxiq_models::prompt::Prompt,
        ) -> Result<ruxiq_models::response::ChatStream, ruxiq_models::error::ModelError> {
            Err(ruxiq_models::error::ModelError::Unsupported("x".into()))
        }
        async fn run_json(
            &self,
            p: ruxiq_models::prompt::Prompt,
            _: serde_json::Value,
        ) -> Result<ruxiq_models::response::ChatResponse, ruxiq_models::error::ModelError> {
            self.run(p).await
        }
    }
    let agent_a = Arc::new(
        ruxiq_agent::Agent::builder(Arc::new(Always))
            .tool(Arc::new(slow))
            .run_store(a_store.clone())
            .build()
            .unwrap(),
    );
    let agent_b = ruxiq_agent::Agent::builder(Arc::new(Always))
        .run_store(b_store.clone())
        .build()
        .unwrap();

    let run = tokio::spawn({
        let a = agent_a.clone();
        async move { a.run_with("go", RunOptions::new()).await.unwrap() }
    });
    // instance B finds the run through the shared database and asks for it to be cancelled
    let run_id = loop {
        if let Some(id) = ruxiq_agent::RunStore::list(b_store.as_ref())
            .await
            .unwrap()
            .into_iter()
            .next()
        {
            break id;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    while started.load(Ordering::SeqCst) == 0 {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(agent_b.request_cancel(&run_id).await.unwrap());
    let report = tokio::time::timeout(Duration::from_secs(5), run)
        .await
        .expect("cancelled within seconds, not after the 30 s tool")
        .unwrap();
    assert_eq!(report.status, RunStatus::Cancelled);
}

#[tokio::test]
async fn passes_the_session_store_suite() {
    let Some(url) = url() else { return };
    ruxiq_testkit::conformance::session_store(|| fresh(&url)).await;
}

#[tokio::test]
async fn passes_the_artifact_store_suite() {
    let Some(url) = url() else { return };
    ruxiq_testkit::conformance::artifact_store(|| fresh(&url)).await;
}

#[tokio::test]
async fn sessions_hold_any_text_a_model_writes() {
    use ruxiq_session::{Commit, SessionEvent, SessionKey, SessionStore};
    let Some(url) = url() else { return };
    let s = fresh(&url).await;
    let k = SessionKey::new("app", "ada", "s1");
    SessionStore::create(&s, &k, Default::default())
        .await
        .unwrap();
    let odd = "nul \u{0} and emoji \u{1F600}";
    let v = SessionStore::commit(
        &s,
        &k,
        Commit::new(1)
            .set("last_answer", odd)
            .event(SessionEvent::message("agent", odd)),
    )
    .await
    .unwrap();
    let got = SessionStore::get(&s, &k, None).await.unwrap().unwrap();
    assert_eq!(
        (
            v,
            got.state["last_answer"].as_str(),
            got.events[0].text.as_str()
        ),
        (2, Some(odd), odd)
    );
}

#[cfg(feature = "a2a")]
#[tokio::test]
async fn passes_the_task_store_suite() {
    let Some(url) = url() else { return };
    ruxiq_testkit::conformance::task_store(|| fresh(&url)).await;
}

#[cfg(feature = "rag")]
mod rag {
    use super::*;

    #[tokio::test]
    async fn pgvector_passes_the_vector_store_suite() {
        let Some(url) = url() else { return };
        ruxiq_testkit::conformance::vector_store(|| async {
            fresh(&url).await.vectors("docs").await.expect("pgvector")
        })
        .await;
    }

    #[tokio::test]
    async fn pgvector_keeps_tenants_and_collections_apart() {
        use ruxiq_rag::VectorStore;
        use ruxiq_rag::model::{Chunk, EmbeddedChunk, Source, SourceKind, Span};
        let Some(url) = url() else { return };
        let db = fresh(&url).await;
        let item = |id: &str, dims: usize| EmbeddedChunk {
            chunk: Chunk {
                id: id.into(),
                doc_id: "d".into(),
                source: Source::new(SourceKind::Memory, "d"),
                text: id.into(),
                ordinal: 0,
                span: Span { start: 0, end: 0 },
                parent_id: None,
                metadata: Default::default(),
                content_hash: id.into(),
            },
            vector: (0..dims).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect(),
            embedding_model: "m".into(),
        };
        let acme = db.vectors("docs").await.unwrap().tenant("acme");
        let globex = db.vectors("docs").await.unwrap().tenant("globex");
        acme.upsert(vec![item("a", 3)]).await.unwrap();
        assert_eq!(
            globex.count().await.unwrap(),
            0,
            "another tenant sees nothing"
        );
        assert!(
            globex
                .search(&[1.0, 0.0, 0.0], 5, None)
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            globex.delete_document("d").await.unwrap(),
            0,
            "nor can it delete"
        );
        assert_eq!(acme.count().await.unwrap(), 1);
        // a second collection with its own dimensions; wide vectors use a half-precision index
        let wide = db.vectors("wide").await.unwrap();
        wide.upsert(vec![item("w", 3072)]).await.unwrap();
        let mut q = vec![0.0; 3072];
        q[0] = 1.0;
        assert_eq!(wide.search(&q, 1, None).await.unwrap()[0].chunk.id, "w");
        assert!(db.vectors("Bad-Name").await.is_err());
    }

    #[tokio::test]
    async fn full_text_passes_the_keyword_index_suite() {
        let Some(url) = url() else { return };
        ruxiq_testkit::conformance::keyword_index(|| async {
            fresh(&url).await.keywords("docs").unwrap()
        })
        .await;
        ruxiq_testkit::conformance::keyword_index(|| async {
            fresh(&url)
                .await
                .keywords("docs")
                .unwrap()
                .language("english")
                .tenant("acme")
        })
        .await;
    }

    #[tokio::test]
    async fn graph_chunks_pass_the_graph_store_suite() {
        let Some(url) = url() else { return };
        ruxiq_testkit::conformance::graph_store(|| async {
            fresh(&url).await.graph_chunks("docs").unwrap()
        })
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn passes_the_rate_limit_backend_suite() {
    let Some(url) = url() else { return };
    let db = fresh(&url).await;
    ruxiq_testkit::conformance::rate_limit_backend(|| {
        let db = db.clone();
        async move { db }
    })
    .await;
    assert!(db.purge_rate_limits(Duration::from_secs(0)).await.unwrap() > 0);
}
