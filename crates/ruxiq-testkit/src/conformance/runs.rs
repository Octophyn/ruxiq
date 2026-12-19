//! A behaviour suite every [`RunStore`] must pass. Run it against your own implementation:
//!
//! ```ignore
//! #[tokio::test]
//! async fn my_store_is_a_run_store() {
//!     ruxiq_testkit::conformance::run_store(|| async { MyStore::connect_fresh().await }).await;
//! }
//! ```
//!
//! The factory must return an **empty** store each time it is called.

use std::future::Future;

use ruxiq_agent::{RunState, RunStatus, RunStore};

/// Runs every scenario against fresh stores made by `fresh`.
pub async fn run_store<S, F, Fut>(fresh: F)
where
    S: RunStore,
    F: Fn() -> Fut,
    Fut: Future<Output = S>,
{
    save_load_replace_delete(&fresh().await).await;
    listing(&fresh().await).await;
    cancel_requests(&fresh().await).await;
    state_survives_a_round_trip(&fresh().await).await;
}

async fn save_load_replace_delete(s: &impl RunStore) {
    assert!(
        s.load("run_a").await.unwrap().is_none(),
        "[load] unknown run"
    );
    let mut st = RunState::new("run_a");
    st.output = Some("first".into());
    s.save(&st).await.unwrap();
    assert_eq!(
        s.load("run_a").await.unwrap().unwrap().output.as_deref(),
        Some("first"),
        "[save/load]"
    );
    st.output = Some("second".into());
    st.status = RunStatus::Completed;
    s.save(&st).await.unwrap();
    let got = s.load("run_a").await.unwrap().unwrap();
    assert_eq!(
        (got.output.as_deref(), got.status),
        (Some("second"), RunStatus::Completed),
        "[replace] saving again replaces the run"
    );
    assert!(
        s.delete("run_a").await.unwrap(),
        "[delete] returns true when something was removed"
    );
    assert!(
        !s.delete("run_a").await.unwrap(),
        "[delete] and false when there was nothing"
    );
    assert!(s.load("run_a").await.unwrap().is_none(), "[delete] gone");
}

async fn listing(s: &impl RunStore) {
    for id in ["run_c", "run_a", "run_b"] {
        s.save(&RunState::new(id)).await.unwrap();
    }
    assert_eq!(
        s.list().await.unwrap(),
        vec!["run_a", "run_b", "run_c"],
        "[list] sorted ids"
    );
}

async fn cancel_requests(s: &impl RunStore) {
    if !s.request_cancel("run_x").await.unwrap() {
        // a store may decline to carry cancel requests; then taking one must never report one
        assert!(
            !s.take_cancel_request("run_x").await.unwrap(),
            "[cancel] a store that declines requests never reports one"
        );
        return;
    }
    assert!(
        s.take_cancel_request("run_x").await.unwrap(),
        "[cancel] a request can be taken"
    );
    assert!(
        !s.take_cancel_request("run_x").await.unwrap(),
        "[cancel] taking clears it"
    );
    assert!(
        !s.take_cancel_request("run_y").await.unwrap(),
        "[cancel] requests are per run"
    );
    s.request_cancel("run_x").await.unwrap();
    s.request_cancel("run_x").await.unwrap();
    assert!(
        s.take_cancel_request("run_x").await.unwrap(),
        "[cancel] repeated requests are one request"
    );
    assert!(!s.take_cancel_request("run_x").await.unwrap());
}

async fn state_survives_a_round_trip(s: &impl RunStore) {
    let mut st = RunState::new("run_rt");
    st.messages.push(ruxiq_models::prompt::Message::user(
        "héllo \"quoted\" \n newline ✓",
    ));
    st.usage.total_tokens = 42;
    st.cost = 1.5;
    st.owner = Some(ruxiq_agent::RunOwner {
        tenant: Some("acme".into()),
        subject: Some("alice".into()),
    });
    s.save(&st).await.unwrap();
    assert_eq!(
        s.load("run_rt").await.unwrap().unwrap(),
        st,
        "[round trip] the state comes back exactly, including the owner and unicode text"
    );
}
