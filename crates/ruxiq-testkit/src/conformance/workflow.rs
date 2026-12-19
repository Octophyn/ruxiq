//! A behaviour suite every [`StateStore`] must pass: `ruxiq_testkit::conformance::state_store(|| async { MyStore::fresh().await })`.
//! The factory must return an **empty** store each time it is called.

use std::collections::BTreeMap;
use std::future::Future;

use serde_json::json;

use ruxiq_workflow::{NodeStatus, StateStore, WorkflowState, WorkflowStatus};

fn state(id: &str) -> WorkflowState {
    WorkflowState {
        run_id: id.into(),
        workflow: "wf".into(),
        inputs: json!({"n": 3, "text": "héllo \"q\""}),
        status: WorkflowStatus::WaitingApproval,
        nodes: BTreeMap::new(),
        completion_order: vec!["a".into(), "b".into()],
        compensated: vec!["a".into()],
    }
}

/// Runs every scenario against fresh stores made by `fresh`.
pub async fn state_store<S, F, Fut>(fresh: F)
where
    S: StateStore,
    F: Fn() -> Fut,
    Fut: Future<Output = S>,
{
    let s = fresh().await;
    assert!(
        s.load("run_1").await.unwrap().is_none(),
        "[load] unknown run"
    );
    assert!(s.list().await.unwrap().is_empty(), "[list] empty store");
    let mut st = state("run_1");
    s.save(&st).await.unwrap();
    assert_eq!(
        s.load("run_1").await.unwrap().unwrap(),
        st,
        "[round trip] the state comes back exactly"
    );
    st.status = WorkflowStatus::Failed {
        node: "b".into(),
        error: "boom".into(),
    };
    st.completion_order.push("c".into());
    s.save(&st).await.unwrap();
    assert_eq!(
        s.load("run_1").await.unwrap().unwrap(),
        st,
        "[replace] saving again replaces the state"
    );
    s.save(&state("run_0")).await.unwrap();
    s.save(&state("run_2")).await.unwrap();
    let mut ids = s.list().await.unwrap();
    ids.sort();
    assert_eq!(
        ids,
        vec!["run_0", "run_1", "run_2"],
        "[list] every saved run"
    );
    let _ = NodeStatus::Pending;
}
