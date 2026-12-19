//! Task stores: the built-in ones pass the conformance suite, and a shared store lets another server instance carry
//! on a task.

#[cfg(feature = "sqlite")]
use std::sync::Arc;
#[cfg(feature = "sqlite")]
use std::time::Duration;

use ruxiq_a2a::*;
#[cfg(feature = "sqlite")]
use ruxiq_agent::Agent;
#[cfg(feature = "sqlite")]
use ruxiq_testkit::{Reply, ScriptedLlm};
#[cfg(feature = "sqlite")]
use ruxiq_tools::{FnTool, NoArgs, Risk, ToolError};
#[cfg(feature = "sqlite")]
use serde_json::json;

#[tokio::test]
async fn in_memory_tasks_conform() {
    ruxiq_testkit::conformance::task_store(|| async { InMemoryTasks::new() }).await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn sqlite_tasks_conform() {
    ruxiq_testkit::conformance::task_store(|| async { SqliteTasks::in_memory().unwrap() }).await;
}

#[cfg(feature = "sqlite")]
async fn serve(server: impl FnOnce(String) -> A2aServer) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/a2a", listener.local_addr().unwrap());
    let app = axum::Router::new().nest("/a2a", server(base.clone()).router());
    tokio::spawn(async move { axum::serve(listener, app).await });
    base
}

#[cfg(feature = "sqlite")]
fn agent(replies: Vec<Reply>) -> Arc<Agent> {
    let wipe = Arc::new(
        FnTool::new("wipe", "Deletes", |_: NoArgs| async move {
            Ok::<_, ToolError>("wiped")
        })
        .risk(Risk::Dangerous),
    );
    Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(replies)))
            .tool(wipe)
            .build()
            .unwrap(),
    )
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn a_task_paused_on_one_instance_is_answered_on_another() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("tasks.db");
    let store_a: Arc<dyn TaskStore> = Arc::new(SqliteTasks::open(&db).unwrap());
    let store_b: Arc<dyn TaskStore> = Arc::new(SqliteTasks::open(&db).unwrap());
    let a = serve(|url| {
        A2aServer::new(
            agent(vec![Reply::call("wipe", json!({}))]),
            "helper",
            "",
            url,
        )
        .allow_anonymous(true)
        .task_store(store_a)
    })
    .await;
    let b = serve(|url| {
        A2aServer::new(agent(vec![Reply::text("all clean")]), "helper", "", url)
            .allow_anonymous(true)
            .task_store(store_b)
    })
    .await;
    let on_a = A2aClient::connect(&a).await.unwrap();
    let t = on_a
        .send_and_wait("clean up", &SendOptions::default(), Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(t.status.state, TaskState::InputRequired);

    let on_b = A2aClient::connect(&b).await.unwrap();
    let seen = on_b.get_task(&t.id).await.unwrap();
    assert_eq!(
        seen.status.state,
        TaskState::InputRequired,
        "the other instance sees the task"
    );
    let done = on_b
        .send_and_wait(
            "yes",
            &SendOptions::default().task(t.id.clone()),
            Duration::from_secs(5),
        )
        .await
        .unwrap();
    assert_eq!(
        (done.status.state, done.text()),
        (TaskState::Completed, "all clean".to_string())
    );

    // the answer was used up: answering again on the first instance finds the task finished
    let again = on_a
        .send_and_wait(
            "yes",
            &SendOptions::default().task(t.id.clone()),
            Duration::from_secs(5),
        )
        .await;
    assert!(again.is_err(), "{again:?}");
}
