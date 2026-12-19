use std::sync::Arc;

use ruxiq_agent::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, Risk, ToolError};
use serde_json::json;

fn wipe() -> Arc<FnTool<NoArgs, &'static str>> {
    Arc::new(
        FnTool::new("wipe", "Deletes things", |_: NoArgs| async move {
            Ok::<_, ToolError>("wiped")
        })
        .risk(Risk::Dangerous),
    )
}

fn agent(replies: Vec<Reply>, store: Arc<dyn RunStore>) -> Agent {
    Agent::builder(Arc::new(ScriptedLlm::new(replies)))
        .tool(wipe())
        .run_store(store)
        .build()
        .unwrap()
}

#[tokio::test]
async fn an_approval_can_be_answered_after_a_restart() {
    let dir = std::env::temp_dir().join(format!("ruxiq_runs_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let run_id = {
        let store = Arc::new(FileRunStore::open(&dir).await.unwrap());
        let a = agent(vec![Reply::call("wipe", json!({}))], store);
        let r = a.run("clean up").await.unwrap();
        assert_eq!(r.status, RunStatus::WaitingApproval);
        r.run_id
    };

    // a fresh process: new agent, new model, same directory
    let store = Arc::new(FileRunStore::open(&dir).await.unwrap());
    let a = agent(vec![Reply::text("all clean")], store.clone());
    let waiting = a.runs_awaiting_approval().await.unwrap();
    assert_eq!(waiting.len(), 1);
    assert_eq!(waiting[0].run_id, run_id);
    let call_id = waiting[0].awaiting_approval()[0].call.id.clone();
    let r = a
        .resume(
            waiting.into_iter().next().unwrap(),
            vec![(call_id, Decision::Approve)],
            RunOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(r.text(), Some("all clean"));

    // the finished state was saved too
    let saved = a.load_run(&run_id).await.unwrap().unwrap();
    assert_eq!(saved.status, RunStatus::Completed);
    assert!(a.runs_awaiting_approval().await.unwrap().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn every_step_is_checkpointed() {
    let store = Arc::new(InMemoryRunStore::new());
    let a = agent(
        vec![Reply::call("wipe", json!({})), Reply::text("ok")],
        store.clone(),
    );
    let opts = RunOptions::default();
    let mut st = a.start("go");
    a.step(&mut st, &opts).await.unwrap(); // manual steps are not checkpointed
    assert!(store.list().await.unwrap().is_empty());
    let r = a.run("go").await.unwrap();
    assert_eq!(store.list().await.unwrap(), vec![r.run_id]);
}

#[tokio::test]
async fn run_ids_cannot_escape_the_directory() {
    let dir = std::env::temp_dir().join(format!("ruxiq_runs_esc_{}", std::process::id()));
    let store = FileRunStore::open(&dir).await.unwrap();
    for bad in ["../x", "a/b", "", "a.b"] {
        assert!(store.load(bad).await.is_err(), "{bad}");
    }
    assert!(store.load("missing").await.unwrap().is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn without_a_store_loading_is_a_config_error() {
    let a = Agent::builder(Arc::new(ScriptedLlm::new(vec![])))
        .build()
        .unwrap();
    assert!(matches!(a.load_run("x").await, Err(AgentError::Config(_))));
}

#[tokio::test]
async fn run_stores_carry_cancel_requests_and_reading_one_clears_it() {
    use ruxiq_agent::{FileRunStore, InMemoryRunStore, RunStore};
    let dir = std::env::temp_dir().join(format!("cancel-{}", std::process::id()));
    let stores: Vec<Box<dyn RunStore>> = vec![
        Box::new(InMemoryRunStore::new()),
        Box::new(FileRunStore::open(&dir).await.unwrap()),
    ];
    for s in stores {
        assert!(
            !s.take_cancel_request("run_a").await.unwrap(),
            "nothing requested yet"
        );
        assert!(
            s.request_cancel("run_a").await.unwrap(),
            "these stores can carry a request"
        );
        assert!(s.take_cancel_request("run_a").await.unwrap());
        assert!(
            !s.take_cancel_request("run_a").await.unwrap(),
            "reading a request clears it"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
