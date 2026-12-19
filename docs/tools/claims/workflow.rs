//! Claims made by modules/workflow.md.
use std::sync::Arc;
use std::time::Duration;

use ruxiq_tools::RetryPolicy;
use ruxiq_workflow::*;
use serde_json::{Value, json};

fn t(id: &str, v: Value) -> Node {
    Node::task(id, move |_| { let v = v.clone(); async move { Ok(v) } })
}

#[tokio::test]
async fn definitions_are_validated() {
    assert!(Workflow::new("w").validate().is_err(), "empty");
    assert!(Workflow::new("w").node(t("a", json!(1))).node(t("a", json!(2))).validate().is_err(), "duplicate id");
    assert!(Workflow::new("w").node(t("a", json!(1)).after(["ghost"])).validate().is_err(), "unknown dependency");
    assert!(Workflow::new("w").node(t("a", json!(1)).after(["b"])).node(t("b", json!(1)).after(["a"])).validate().is_err(), "cycle");
    let run = Engine::new().run(&Workflow::new("w"), json!({})).await;
    assert!(matches!(run, Err(WorkflowError::Invalid(_))), "run validates first");
}

#[tokio::test]
async fn triggers_conditions_and_allowed_failures() {
    let wf = Workflow::new("w")
        .node(t("score", json!(92)))
        .node(t("fast", json!("fast")).after(["score"]).when(|c| c.get::<i64>("score").unwrap_or(0) >= 80))
        .node(t("slow", json!("slow")).after(["score"]).when(|c| c.get::<i64>("score").unwrap_or(0) < 80))
        .node(Node::task("decide", |c| async move { Ok(c.output("fast").or(c.output("slow")).cloned().unwrap_or_default()) }).after(["fast", "slow"]).trigger(TriggerRule::AnySuccess))
        .node(Node::task("boom", |_| async { Err("nope".to_string()) }).allow_failure())
        .node(t("after_boom_default", json!(1)).after(["boom"]))
        .node(t("after_boom_done", json!(2)).after(["boom"]).trigger(TriggerRule::AllDone));
    let s = Engine::new().run(&wf, json!({})).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::Completed, "an allowed failure does not fail the workflow");
    assert_eq!(s.output("decide"), Some(&json!("fast")));
    assert!(matches!(s.nodes["slow"].status, NodeStatus::Skipped { .. }));
    assert!(matches!(s.nodes["boom"].status, NodeStatus::Failed { .. }));
    assert!(matches!(s.nodes["after_boom_default"].status, NodeStatus::Skipped { .. }), "default trigger skips dependents of a failure");
    assert_eq!(s.output("after_boom_done"), Some(&json!(2)), "AllDone runs anyway");
}

#[tokio::test]
async fn map_and_loops_and_typed_access() {
    let wf = Workflow::new("w")
        .node(Node::map("sq", |c| Ok(c.input("n").and_then(|v| v.as_array().cloned()).unwrap_or_default()), |_c, item| async move { Ok(json!(item.as_i64().unwrap().pow(2))) }).concurrency(2))
        .node(Node::loop_until("count", 5, |_c, i, prev| async move {
            let v = prev.and_then(|p| p.as_i64()).unwrap_or(0) + 1;
            if i >= 2 { Ok(LoopStep::Done(json!(v))) } else { Ok(LoopStep::Continue(json!(v))) }
        }).after(["sq"]))
        .node(Node::loop_until("never", 2, |_c, _i, _p| async move { Ok(LoopStep::Continue(json!(0))) }).allow_failure());
    let s = Engine::new().run(&wf, json!({"n": [1, 2, 3]})).await.unwrap();
    assert_eq!(s.output("sq"), Some(&json!([1, 4, 9])), "results in item order");
    assert_eq!(s.output("count"), Some(&json!(3)));
    match &s.nodes["never"].status {
        NodeStatus::Failed { error } => assert!(error.contains("did not finish within 2 iterations"), "{error}"),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn retries_and_timeouts() {
    use std::sync::atomic::{AtomicU32, Ordering};
    let n = Arc::new(AtomicU32::new(0));
    let c = n.clone();
    let wf = Workflow::new("w")
        .node(Node::task("flaky", move |_| { let c = c.clone(); async move { if c.fetch_add(1, Ordering::SeqCst) < 2 { Err("transient".to_string()) } else { Ok(json!("ok")) } } })
            .retry(RetryPolicy::exponential(4, Duration::from_millis(1))))
        .node(Node::task("slow", |_| async { tokio::time::sleep(Duration::from_secs(5)).await; Ok(json!(1)) }).timeout(Duration::from_millis(30)).allow_failure());
    let s = Engine::new().run(&wf, json!({})).await.unwrap();
    assert_eq!(s.output("flaky"), Some(&json!("ok")));
    assert_eq!(n.load(Ordering::SeqCst), 3);
    assert!(matches!(s.nodes["slow"].status, NodeStatus::Failed { .. }));
}

#[tokio::test]
async fn saga_compensation_runs_newest_first() {
    let wf = Workflow::new("order").compensate_on_failure()
        .node(t("reserve", json!("r1")).compensate(|_c, _o| async { Ok(()) }))
        .node(t("charge", json!("c1")).after(["reserve"]).compensate(|_c, _o| async { Ok(()) }))
        .node(Node::task("ship", |_| async { Err("carrier down".to_string()) }).after(["charge"]));
    let s = Engine::new().run(&wf, json!({})).await.unwrap();
    assert!(matches!(s.status, WorkflowStatus::Failed { ref node, .. } if node == "ship"));
    assert_eq!(s.compensated, vec!["charge", "reserve"]);
    // a failing compensation is skipped from `compensated`, the rest still run
    let wf = Workflow::new("order").compensate_on_failure()
        .node(t("a", json!(1)).compensate(|_c, _o| async { Ok(()) }))
        .node(t("b", json!(1)).after(["a"]).compensate(|_c, _o| async { Err("cannot undo".to_string()) }))
        .node(Node::task("c", |_| async { Err("x".to_string()) }).after(["b"]));
    let s = Engine::new().run(&wf, json!({})).await.unwrap();
    assert_eq!(s.compensated, vec!["a"]);
}

#[tokio::test]
async fn approvals_persist_and_resume_and_rejection_fails_the_run() {
    let store = Arc::new(InMemoryStateStore::new());
    let engine = Engine::new().store(store.clone());
    let wf = Workflow::new("publish")
        .node(t("draft", json!("hello")))
        .node(Node::approval("sign_off", |c| format!("publish {}?", c.output("draft").unwrap())).after(["draft"]))
        .node(t("publish", json!("published")).after(["sign_off"]));
    let s = engine.run(&wf, json!({})).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::WaitingApproval);
    assert_eq!(s.waiting_approval(), vec![("sign_off", "publish \"hello\"?")]);
    let mut loaded = store.load(&s.run_id).await.unwrap().unwrap();
    engine.resolve_approval(&mut loaded, "sign_off", ApprovalDecision::Approve { note: Some("ok".into()) }).await.unwrap();
    let done = engine.resume(&wf, loaded, WorkflowControl::new()).await.unwrap();
    assert_eq!(done.status, WorkflowStatus::Completed);
    assert_eq!(done.output("sign_off"), Some(&json!({"approved": true, "note": "ok"})));

    let s = engine.run(&wf, json!({})).await.unwrap();
    let mut st = s;
    engine.resolve_approval(&mut st, "sign_off", ApprovalDecision::Reject { reason: "no".into() }).await.unwrap();
    let after = engine.resume(&wf, st, WorkflowControl::new()).await.unwrap();
    assert!(matches!(after.status, WorkflowStatus::Failed { .. }));
    assert!(matches!(after.nodes["sign_off"].status, NodeStatus::Failed { ref error } if error.starts_with("rejected: no")));
    assert_eq!(after.nodes["publish"].status, NodeStatus::Pending, "downstream never runs");
    // answering an approval that is not pending is an error
    let mut fresh = engine.run(&wf, json!({})).await.unwrap();
    assert!(engine.resolve_approval(&mut fresh, "draft", ApprovalDecision::Approve { note: None }).await.is_err());
}

#[tokio::test]
async fn rollback_retry_failed_and_pause() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let broken = Arc::new(AtomicBool::new(true));
    let b = broken.clone();
    let wf = Workflow::new("w")
        .node(t("a", json!(1)))
        .node(Node::task("b", move |_| { let b = b.clone(); async move { if b.load(Ordering::SeqCst) { Err("down".to_string()) } else { Ok(json!(2)) } } }).after(["a"]))
        .node(t("c", json!(3)).after(["b"]));
    let engine = Engine::new();
    let mut s = engine.run(&wf, json!({})).await.unwrap();
    assert!(matches!(s.status, WorkflowStatus::Failed { .. }));
    broken.store(false, Ordering::SeqCst);
    engine.retry_failed(&mut s);
    let s = engine.resume(&wf, s, WorkflowControl::new()).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::Completed);
    assert_eq!(s.output("c"), Some(&json!(3)));
    let mut again = s.clone();
    wf.rollback(&mut again, "b").unwrap();
    assert!(again.output("a").is_some() && again.output("b").is_none() && again.output("c").is_none(), "rollback keeps everything before the node");
    assert_eq!(wf.downstream_of("b").into_iter().collect::<Vec<_>>(), vec!["b", "c"]);
    assert!(wf.rollback(&mut again, "ghost").is_err());

    // pause: running nodes finish, none start, status Paused; resume carries on
    let wf2 = Workflow::new("p").node(Node::task("slow", |_| async { tokio::time::sleep(Duration::from_millis(100)).await; Ok(json!(1)) })).node(t("next", json!(2)).after(["slow"]));
    let control = WorkflowControl::new();
    let c2 = control.clone();
    let e = Engine::new();
    let run = tokio::spawn({ let wf2 = Workflow::new("p").node(Node::task("slow", |_| async { tokio::time::sleep(Duration::from_millis(100)).await; Ok(json!(1)) })).node(t("next", json!(2)).after(["slow"])); async move { Engine::new().run_with(&wf2, json!({}), c2).await.unwrap() } });
    tokio::time::sleep(Duration::from_millis(20)).await;
    control.pause();
    let paused = run.await.unwrap();
    assert_eq!(paused.status, WorkflowStatus::Paused);
    assert!(paused.output("slow").is_some() && paused.output("next").is_none());
    let resumed = e.resume(&wf2, paused, WorkflowControl::new()).await.unwrap();
    assert_eq!(resumed.status, WorkflowStatus::Completed);
}

#[tokio::test]
async fn file_state_store_round_trips() {
    let dir = std::env::temp_dir().join(format!("wf-{}", std::process::id()));
    let store = FileStateStore::open(&dir).await.unwrap();
    let engine = Engine::new();
    let wf = Workflow::new("w").node(t("a", json!(1)));
    let s = engine.run(&wf, json!({})).await.unwrap();
    store.save(&s).await.unwrap();
    assert_eq!(store.load(&s.run_id).await.unwrap().unwrap().output("a"), Some(&json!(1)));
    assert!(store.list().await.unwrap().contains(&s.run_id));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_rejected_approval_marked_allow_failure_lets_all_done_nodes_continue() {
    let engine = Engine::new();
    let wf = Workflow::new("p")
        .node(Node::approval("ok?", |_| "go?".into()).allow_failure())
        .node(t("cleanup", json!("done")).after(["ok?"]).trigger(TriggerRule::AllDone));
    let mut s = engine.run(&wf, json!({})).await.unwrap();
    engine.resolve_approval(&mut s, "ok?", ApprovalDecision::Reject { reason: "no".into() }).await.unwrap();
    let s = engine.resume(&wf, s, WorkflowControl::new()).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::Completed);
    assert_eq!(s.output("cleanup"), Some(&json!("done")));
}
