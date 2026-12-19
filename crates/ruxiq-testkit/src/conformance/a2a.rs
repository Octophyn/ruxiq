//! A behaviour suite every A2A [`TaskStore`] must pass.
//!
//! ```ignore
//! #[tokio::test]
//! async fn my_store_is_a_task_store() {
//!     ruxiq_testkit::conformance::task_store(|| async { MyTasks::connect_fresh().await }).await;
//! }
//! ```

use std::future::Future;
use std::sync::Arc;

use ruxiq_a2a::{Message, Role, Task, TaskRecord, TaskState, TaskStatus, TaskStore};
use ruxiq_agent::{RunOwner, RunState};
use ruxiq_tools::Principal;

fn task(id: &str, ctx: &str) -> Task {
    Task {
        id: id.into(),
        context_id: ctx.into(),
        status: TaskStatus {
            state: TaskState::Working,
            message: None,
            timestamp: None,
        },
        artifacts: vec![],
        history: vec![Message::new(
            Role::User,
            "hello \u{0} \u{1F600}",
            format!("m-{id}"),
        )],
        kind: "task".into(),
    }
}

/// Runs every scenario against fresh stores made by `fresh`.
pub async fn task_store<S, F, Fut>(fresh: F)
where
    S: TaskStore + 'static,
    F: Fn() -> Fut,
    Fut: Future<Output = S>,
{
    tasks_round_trip(&fresh().await).await;
    contexts_are_taken_once(Arc::new(fresh().await)).await;
    pruning_keeps_the_newest(&fresh().await).await;
    pruning_spares_unfinished_work(&fresh().await).await;
}

async fn pruning_spares_unfinished_work(s: &impl TaskStore) {
    // an old task still waiting for its caller's approval, then a burst of finished ones
    let mut waiting = TaskRecord::new(task("old", "c-old"), None);
    waiting.task.status.state = TaskState::InputRequired;
    s.put_task(&waiting).await.unwrap();
    s.put_context("c-old", &RunState::new("r-old"))
        .await
        .unwrap();
    for i in 0..4 {
        let mut r = TaskRecord::new(task(&format!("done{i}"), &format!("d{i}")), None);
        r.task.status.state = TaskState::Completed;
        s.put_task(&r).await.unwrap();
    }
    s.put_task(&TaskRecord::new(task("new", "c-new"), None))
        .await
        .unwrap();
    assert_eq!(s.prune(3).await.unwrap(), 3);
    assert!(
        s.get_task("old").await.unwrap().is_some(),
        "[prune] finished tasks are dropped before older unfinished ones"
    );
    assert!(s.get_task("new").await.unwrap().is_some());
    assert!(
        s.get_task("done3").await.unwrap().is_some(),
        "[prune] the newest finished task fills the last place"
    );
    assert!(
        s.take_context("c-old").await.unwrap().is_some(),
        "[prune] the waiting task's conversation stays"
    );
}

async fn tasks_round_trip(s: &impl TaskStore) {
    assert!(
        s.get_task("t1").await.unwrap().is_none(),
        "[get] unknown task"
    );
    let owner = RunOwner::of(&Principal::anonymous().subject("ada").tenant("acme"));
    let mut rec = TaskRecord::new(task("t1", "c1"), owner.clone());
    s.put_task(&rec).await.unwrap();
    assert_eq!(
        s.get_task("t1").await.unwrap(),
        Some(rec.clone()),
        "[put/get] task and owner survive"
    );
    rec.task.status.state = TaskState::InputRequired;
    rec.task
        .history
        .push(Message::new(Role::Agent, "approve?", "m2".to_string()));
    s.put_task(&rec).await.unwrap();
    let got = s.get_task("t1").await.unwrap().unwrap();
    assert_eq!(
        (got.task.status.state, got.task.history.len()),
        (TaskState::InputRequired, 2),
        "[put] replaces"
    );
    s.put_task(&TaskRecord::new(task("t2", "c1"), None))
        .await
        .unwrap();
    assert!(
        s.get_task("t2").await.unwrap().unwrap().owner.is_none(),
        "[put] anonymous tasks have no owner"
    );
}

async fn contexts_are_taken_once<S: TaskStore + 'static>(s: Arc<S>) {
    assert!(
        s.take_context("c1").await.unwrap().is_none(),
        "[take] unknown context"
    );
    let mut st = RunState::new("run_1");
    st.output = Some("answer".into());
    s.put_context("c1", &st).await.unwrap();
    st.output = Some("newer".into());
    s.put_context("c1", &st).await.unwrap();
    let mut takers = vec![];
    for _ in 0..8 {
        let s = s.clone();
        takers.push(tokio::spawn(
            async move { s.take_context("c1").await.unwrap() },
        ));
    }
    let mut got = vec![];
    for t in takers {
        if let Some(st) = t.await.unwrap() {
            got.push(st);
        }
    }
    assert_eq!(
        got.len(),
        1,
        "[take] of racing takers exactly one gets the conversation"
    );
    assert_eq!(
        got[0].output.as_deref(),
        Some("newer"),
        "[put] replaces the conversation"
    );
    assert!(
        s.take_context("c1").await.unwrap().is_none(),
        "[take] removes it"
    );
}

async fn pruning_keeps_the_newest(s: &impl TaskStore) {
    for i in 0..5 {
        s.put_task(&TaskRecord::new(
            task(&format!("t{i}"), &format!("c{i}")),
            None,
        ))
        .await
        .unwrap();
        s.put_context(&format!("c{i}"), &RunState::new(format!("r{i}")))
            .await
            .unwrap();
    }
    // updating an old task does not make it newer
    let mut t0 = s.get_task("t0").await.unwrap().unwrap();
    t0.task.status.state = TaskState::Completed;
    s.put_task(&t0).await.unwrap();
    // a newer task in an old context keeps that context alive
    s.put_task(&TaskRecord::new(task("t5", "c1"), None))
        .await
        .unwrap();
    assert_eq!(
        s.prune(3).await.unwrap(),
        3,
        "[prune] drops the oldest beyond the limit"
    );
    for gone in ["t0", "t1", "t2"] {
        assert!(
            s.get_task(gone).await.unwrap().is_none(),
            "[prune] {gone} is gone"
        );
    }
    for kept in ["t3", "t4", "t5"] {
        assert!(
            s.get_task(kept).await.unwrap().is_some(),
            "[prune] {kept} is kept"
        );
    }
    assert!(
        s.take_context("c0").await.unwrap().is_none(),
        "[prune] an unused context goes too"
    );
    assert!(
        s.take_context("c2").await.unwrap().is_none(),
        "[prune] an unused context goes too"
    );
    assert!(
        s.take_context("c1").await.unwrap().is_some(),
        "[prune] a context a kept task uses stays"
    );
    assert_eq!(s.prune(3).await.unwrap(), 0, "[prune] nothing more to drop");
}
