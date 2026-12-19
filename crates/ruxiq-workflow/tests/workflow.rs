use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ruxiq_agent::Agent;
use ruxiq_testkit::{Reply, ScriptedLlm, conformance};
use ruxiq_tools::{FnTool, NoArgs, RetryPolicy, ToolError, ToolRegistry};
use ruxiq_workflow::*;
use serde_json::{Value, json};

fn num(ctx: &Ctx, node: &str) -> i64 {
    ctx.get::<i64>(node).unwrap()
}

fn t(id: &str, v: i64) -> Node {
    Node::task(id, move |_| async move { Ok(json!(v)) })
}

#[tokio::test]
async fn a_dag_runs_in_dependency_order_and_passes_data() {
    let wf = Workflow::new("math")
        .node(t("a", 2))
        .node(t("b", 3))
        .node(
            Node::task(
                "sum",
                |c| async move { Ok(json!(num(&c, "a") + num(&c, "b"))) },
            )
            .after(["a", "b"]),
        )
        .node(
            Node::task("scaled", |c| async move {
                Ok(json!(
                    num(&c, "sum") * c.input("k").unwrap().as_i64().unwrap()
                ))
            })
            .after(["sum"]),
        );
    let s = Engine::new().run(&wf, json!({"k": 10})).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::Completed);
    assert_eq!(s.output("scaled"), Some(&json!(50)));
    let order = &s.completion_order;
    assert!(
        order.iter().position(|n| n == "sum").unwrap()
            > order.iter().position(|n| n == "a").unwrap()
    );
}

#[test]
fn bad_definitions_are_rejected() {
    let dup = Workflow::new("w").node(t("a", 1)).node(t("a", 2));
    assert!(dup.validate().unwrap_err().to_string().contains("twice"));
    let missing = Workflow::new("w").node(t("a", 1).after(["ghost"]));
    assert!(
        missing
            .validate()
            .unwrap_err()
            .to_string()
            .contains("unknown node `ghost`")
    );
    let cycle = Workflow::new("w")
        .node(t("a", 1).after(["b"]))
        .node(t("b", 1).after(["a"]));
    assert!(cycle.validate().unwrap_err().to_string().contains("cycle"));
    assert!(Workflow::new("w").validate().is_err());
}

#[tokio::test(start_paused = true)]
async fn independent_nodes_run_in_parallel_up_to_the_limit() {
    let live = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let mut wf = Workflow::new("par").max_parallel(3);
    for i in 0..6 {
        let (live, peak) = (live.clone(), peak.clone());
        wf = wf.node(Node::task(format!("n{i}"), move |_| {
            let (live, peak) = (live.clone(), peak.clone());
            async move {
                let now = live.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_secs(1)).await;
                live.fetch_sub(1, Ordering::SeqCst);
                Ok(json!(i))
            }
        }));
    }
    let start = tokio::time::Instant::now();
    let s = Engine::new().run(&wf, json!({})).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::Completed);
    assert_eq!(peak.load(Ordering::SeqCst), 3);
    assert_eq!(
        start.elapsed(),
        Duration::from_secs(2),
        "six one-second nodes, three at a time"
    );
}

#[tokio::test]
async fn conditions_skip_branches_and_any_success_rejoins() {
    let wf = Workflow::new("branch")
        .node(t("score", 80))
        .node(
            t("fast", 1)
                .after(["score"])
                .when(|c| num(c, "score") >= 90),
        )
        .node(
            t("careful", 2)
                .after(["score"])
                .when(|c| num(c, "score") < 90),
        )
        .node(t("after_fast", 3).after(["fast"]))
        .node(
            Node::task("join", |c| async move {
                Ok(json!(c.output("fast").or(c.output("careful")).cloned()))
            })
            .after(["fast", "careful"])
            .trigger(TriggerRule::AnySuccess),
        )
        .node(
            Node::task("always", |_| async { Ok(json!("done")) })
                .after(["after_fast", "join"])
                .trigger(TriggerRule::AllDone),
        );
    let s = Engine::new().run(&wf, json!({})).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::Completed);
    assert!(matches!(s.nodes["fast"].status, NodeStatus::Skipped { .. }));
    assert!(
        matches!(s.nodes["after_fast"].status, NodeStatus::Skipped { .. }),
        "skips propagate"
    );
    assert_eq!(s.output("join"), Some(&json!(2)));
    assert_eq!(s.output("always"), Some(&json!("done")));
}

#[tokio::test(start_paused = true)]
async fn retries_with_backoff_then_succeeds() {
    let tries = Arc::new(AtomicUsize::new(0));
    let c = tries.clone();
    let wf = Workflow::new("retry").node(
        Node::task("flaky", move |_| {
            let c = c.clone();
            async move {
                if c.fetch_add(1, Ordering::SeqCst) < 2 {
                    Err("transient".into())
                } else {
                    Ok(json!("ok"))
                }
            }
        })
        .retry(RetryPolicy::exponential(4, Duration::from_secs(1))),
    );
    let s = Engine::new().run(&wf, json!({})).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::Completed);
    assert_eq!(s.nodes["flaky"].attempts, 3);
}

#[tokio::test(start_paused = true)]
async fn timeouts_fail_the_node_and_the_run() {
    let wf = Workflow::new("slow")
        .node(
            Node::task("slow", |_| async {
                tokio::time::sleep(Duration::from_secs(60)).await;
                Ok(json!(1))
            })
            .timeout(Duration::from_secs(5)),
        )
        .node(t("later", 1).after(["slow"]));
    let s = Engine::new().run(&wf, json!({})).await.unwrap();
    assert!(
        matches!(&s.status, WorkflowStatus::Failed { node, error } if node == "slow" && error.contains("timed out")),
        "{:?}",
        s.status
    );
    assert_eq!(s.nodes["later"].status, NodeStatus::Pending);
}

#[tokio::test]
async fn allowed_failures_do_not_fail_the_run() {
    let wf = Workflow::new("tolerant")
        .node(Node::task("optional", |_| async { Err("nope".into()) }).allow_failure())
        .node(t("needs_it", 1).after(["optional"]))
        .node(
            Node::task("cleanup", |_| async { Ok(json!("tidy")) })
                .after(["optional"])
                .trigger(TriggerRule::AllDone),
        );
    let s = Engine::new().run(&wf, json!({})).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::Completed);
    assert!(matches!(
        s.nodes["needs_it"].status,
        NodeStatus::Skipped { .. }
    ));
    assert_eq!(s.output("cleanup"), Some(&json!("tidy")));
}

#[tokio::test]
async fn map_fans_out_and_gathers_in_order_and_loops_converge() {
    let wf = Workflow::new("data")
        .node(Node::task("items", |_| async { Ok(json!([1, 2, 3, 4])) }))
        .node(
            Node::map(
                "squares",
                |c| Ok(c.output("items").unwrap().as_array().unwrap().clone()),
                |_, item| async move {
                    tokio::time::sleep(Duration::from_millis(10 * (5 - item.as_u64().unwrap())))
                        .await; // later items finish first
                    Ok(json!(item.as_i64().unwrap().pow(2)))
                },
            )
            .concurrency(4)
            .after(["items"]),
        )
        .node(
            Node::task("total", |c| async move {
                Ok(json!(
                    c.get::<Vec<i64>>("squares").unwrap().iter().sum::<i64>()
                ))
            })
            .after(["squares"]),
        )
        .node(Node::loop_until(
            "double_until_100",
            10,
            |_, _, prev| async move {
                let v = prev.map_or(3, |p| p.as_i64().unwrap() * 2);
                Ok(if v > 100 {
                    LoopStep::Done(json!(v))
                } else {
                    LoopStep::Continue(json!(v))
                })
            },
        ));
    let s = Engine::new().run(&wf, json!({})).await.unwrap();
    assert_eq!(s.output("squares"), Some(&json!([1, 4, 9, 16])));
    assert_eq!(s.output("total"), Some(&json!(30)));
    assert_eq!(s.output("double_until_100"), Some(&json!(192)));

    let stuck = Workflow::new("never").node(Node::loop_until("l", 3, |_, _, _| async {
        Ok(LoopStep::Continue(json!(0)))
    }));
    let s = Engine::new().run(&stuck, json!({})).await.unwrap();
    assert!(
        matches!(&s.status, WorkflowStatus::Failed { error, .. } if error.contains("3 iterations"))
    );
}

#[tokio::test]
async fn failure_triggers_compensation_in_reverse_order() {
    let log = Arc::new(Mutex::new(vec![]));
    let step = |id: &'static str, log: Arc<Mutex<Vec<String>>>| {
        Node::task(id, move |_| async move { Ok(json!(id)) }).compensate(move |_, out| {
            let log = log.clone();
            async move {
                log.lock()
                    .unwrap()
                    .push(format!("undo {}", out.as_str().unwrap()));
                Ok(())
            }
        })
    };
    let wf = Workflow::new("saga")
        .compensate_on_failure()
        .node(step("reserve", log.clone()))
        .node(step("charge", log.clone()).after(["reserve"]))
        .node(Node::task("ship", |_| async { Err("carrier down".into()) }).after(["charge"]));
    let s = Engine::new().run(&wf, json!({})).await.unwrap();
    assert!(matches!(s.status, WorkflowStatus::Failed { .. }));
    assert_eq!(*log.lock().unwrap(), vec!["undo charge", "undo reserve"]);
    assert_eq!(s.compensated, vec!["charge", "reserve"]);
}

#[tokio::test]
async fn human_approval_pauses_then_resumes() {
    let wf = Workflow::new("review")
        .node(t("draft", 1))
        .node(
            Node::approval("sign_off", |c| {
                format!("approve draft {}?", num(c, "draft"))
            })
            .after(["draft"]),
        )
        .node(
            Node::task("publish", |c| async move {
                Ok(json!(format!(
                    "published: {}",
                    c.output("sign_off").unwrap()["note"]
                )))
            })
            .after(["sign_off"]),
        );
    let engine = Engine::new();
    let mut s = engine.run(&wf, json!({})).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::WaitingApproval);
    assert_eq!(s.waiting_approval(), vec![("sign_off", "approve draft 1?")]);
    assert_eq!(s.nodes["publish"].status, NodeStatus::Pending);

    engine
        .resolve_approval(
            &mut s,
            "sign_off",
            ApprovalDecision::Approve {
                note: Some("lgtm".into()),
            },
        )
        .await
        .unwrap();
    let s = engine.resume(&wf, s, WorkflowControl::new()).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::Completed);
    assert_eq!(s.output("publish"), Some(&json!("published: \"lgtm\"")));

    // a rejection fails the run
    let mut s = engine.run(&wf, json!({})).await.unwrap();
    engine
        .resolve_approval(
            &mut s,
            "sign_off",
            ApprovalDecision::Reject {
                reason: "too long".into(),
            },
        )
        .await
        .unwrap();
    let s = engine.resume(&wf, s, WorkflowControl::new()).await.unwrap();
    assert!(
        matches!(&s.status, WorkflowStatus::Failed { error, .. } if error.contains("too long"))
    );
    assert!(
        engine
            .resolve_approval(
                &mut s.clone(),
                "draft",
                ApprovalDecision::Approve { note: None }
            )
            .await
            .is_err()
    );
}

#[tokio::test]
async fn pause_and_resume_do_not_redo_finished_work() {
    let runs = Arc::new(AtomicUsize::new(0));
    let (r1, r2) = (runs.clone(), runs.clone());
    let control = WorkflowControl::new();
    let c = control.clone();
    let wf = Workflow::new("p")
        .node(Node::task("one", move |_| {
            let (r, c) = (r1.clone(), c.clone());
            async move {
                r.fetch_add(1, Ordering::SeqCst);
                c.pause(); // pause while the first node is running
                Ok(json!(1))
            }
        }))
        .node(
            Node::task("two", move |_| {
                let r = r2.clone();
                async move {
                    r.fetch_add(10, Ordering::SeqCst);
                    Ok(json!(2))
                }
            })
            .after(["one"]),
        );
    let engine = Engine::new();
    let s = engine
        .run_with(&wf, json!({}), control.clone())
        .await
        .unwrap();
    assert_eq!(s.status, WorkflowStatus::Paused);
    assert_eq!(s.nodes["one"].status, NodeStatus::Succeeded);
    assert_eq!(s.nodes["two"].status, NodeStatus::Pending);
    let s = engine.resume(&wf, s, WorkflowControl::new()).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::Completed);
    assert_eq!(runs.load(Ordering::SeqCst), 11, "node one ran exactly once");
}

#[tokio::test(start_paused = true)]
async fn cancel_abandons_running_nodes_and_they_rerun_on_resume() {
    let control = WorkflowControl::new();
    let wf = Workflow::new("c").node(Node::task("long", |_| async {
        tokio::time::sleep(Duration::from_secs(3600)).await;
        Ok(json!("late"))
    }));
    let engine = Engine::new();
    let ctl = control.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(1)).await;
        ctl.cancel();
    });
    let s = engine.run_with(&wf, json!({}), control).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::Cancelled);
    assert_eq!(s.nodes["long"].status, NodeStatus::Pending);
}

#[tokio::test]
async fn rollback_reruns_a_node_and_everything_after_it() {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = calls.clone();
    let wf = Workflow::new("rb")
        .node(t("a", 1))
        .node(
            Node::task("b", move |_| {
                let c = c.clone();
                async move { Ok(json!(c.fetch_add(1, Ordering::SeqCst) as i64)) }
            })
            .after(["a"]),
        )
        .node(Node::task("c", |c| async move { Ok(json!(num(&c, "b") + 100)) }).after(["b"]))
        .node(t("unrelated", 9));
    let engine = Engine::new();
    let mut s = engine.run(&wf, json!({})).await.unwrap();
    assert_eq!(s.output("c"), Some(&json!(100)));
    wf.rollback(&mut s, "b").unwrap();
    assert_eq!(s.status, WorkflowStatus::Paused);
    assert!(s.output("b").is_none() && s.output("c").is_none());
    assert_eq!(s.output("a"), Some(&json!(1)));
    assert_eq!(s.output("unrelated"), Some(&json!(9)));
    let s = engine.resume(&wf, s, WorkflowControl::new()).await.unwrap();
    assert_eq!(s.output("c"), Some(&json!(101)));
    assert!(wf.rollback(&mut s.clone(), "ghost").is_err());
}

#[tokio::test]
async fn failed_nodes_can_be_retried_after_the_cause_is_fixed() {
    let healthy = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let h = healthy.clone();
    let wf = Workflow::new("fix").node(Node::task("api", move |_| {
        let h = h.clone();
        async move {
            if h.load(Ordering::SeqCst) {
                Ok(json!("data"))
            } else {
                Err("503".into())
            }
        }
    }));
    let engine = Engine::new();
    let mut s = engine.run(&wf, json!({})).await.unwrap();
    assert!(matches!(s.status, WorkflowStatus::Failed { .. }));
    healthy.store(true, Ordering::SeqCst);
    engine.retry_failed(&mut s);
    let s = engine.resume(&wf, s, WorkflowControl::new()).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::Completed);
}

#[tokio::test]
async fn runs_survive_a_restart_through_the_file_store() {
    let dir = std::env::temp_dir().join(format!("ruxiq_wf_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let build = || {
        Workflow::new("durable")
            .node(t("a", 1))
            .node(Node::approval("ok?", |_| "go on?".into()).after(["a"]))
            .node(Node::task("z", |c| async move { Ok(json!(num(&c, "a") + 1)) }).after(["ok?"]))
    };
    let run_id = {
        let store = Arc::new(FileStateStore::open(&dir).await.unwrap());
        let s = Engine::new()
            .store(store)
            .run(&build(), json!({}))
            .await
            .unwrap();
        assert_eq!(s.status, WorkflowStatus::WaitingApproval);
        s.run_id
    };
    let store = Arc::new(FileStateStore::open(&dir).await.unwrap());
    assert_eq!(store.list().await.unwrap(), vec![run_id.clone()]);
    let mut s = store.load(&run_id).await.unwrap().unwrap();
    let engine = Engine::new().store(store.clone());
    engine
        .resolve_approval(&mut s, "ok?", ApprovalDecision::Approve { note: None })
        .await
        .unwrap();
    let s = engine
        .resume(&build(), s, WorkflowControl::new())
        .await
        .unwrap();
    assert_eq!(s.output("z"), Some(&json!(2)));
    assert_eq!(
        store.load(&run_id).await.unwrap().unwrap().status,
        WorkflowStatus::Completed
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn agents_tools_and_subworkflows_are_nodes() {
    let registry = ToolRegistry::new();
    registry
        .register(Arc::new(FnTool::new(
            "config",
            "Returns config",
            |_: NoArgs| async move { Ok::<_, ToolError>(json!({"region": "eu"})) },
        )))
        .unwrap();
    let agent = Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text(
            "summary: eu is ready",
        )])))
        .build()
        .unwrap(),
    );
    let inner = Arc::new(
        Workflow::new("inner").node(Node::task("double", |c| async move {
            Ok(json!(c.input("n").unwrap().as_i64().unwrap() * 2))
        })),
    );

    let wf = Workflow::new("mixed")
        .node(Node::tool("cfg", registry, "config", |_| json!({})))
        .node(
            Node::agent("summarise", agent, |c| {
                format!("Summarise region {}", c.output("cfg").unwrap()["region"])
            })
            .after(["cfg"]),
        )
        .node(Node::subworkflow("sub", inner, |_| json!({"n": 21})).after(["cfg"]));
    let s = Engine::new().run(&wf, json!({})).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::Completed, "{:?}", s.status);
    assert_eq!(s.output("cfg"), Some(&json!({"region": "eu"})));
    assert_eq!(
        s.output("summarise").unwrap()["text"],
        "summary: eu is ready"
    );
    assert_eq!(s.output("sub"), Some(&json!({"double": 42})));
}

#[tokio::test]
async fn events_report_progress() {
    let events = Arc::new(Mutex::new(vec![]));
    let e = events.clone();
    let wf = Workflow::new("ev")
        .node(t("a", 1))
        .node(t("b", 2).after(["a"]));
    Engine::new()
        .observer(move |ev| {
            e.lock().unwrap().push(
                format!("{ev:?}")
                    .split_whitespace()
                    .next()
                    .unwrap()
                    .to_string(),
            )
        })
        .run(&wf, Value::Null)
        .await
        .unwrap();
    let ev = events.lock().unwrap().clone();
    assert_eq!(ev.first().map(String::as_str), Some("NodeStarted"));
    assert_eq!(ev.last().map(String::as_str), Some("Finished"));
    assert_eq!(ev.iter().filter(|e| *e == "NodeFinished").count(), 2);
}

#[tokio::test]
async fn the_in_memory_and_file_stores_pass_the_state_store_suite() {
    conformance::state_store(|| async { InMemoryStateStore::new() }).await;
    let n = std::sync::atomic::AtomicUsize::new(0);
    let base = std::env::temp_dir().join(format!("wf-conf-{}", std::process::id()));
    conformance::state_store(|| {
        let dir = base.join(n.fetch_add(1, Ordering::SeqCst).to_string());
        async move { FileStateStore::open(dir).await.unwrap() }
    })
    .await;
    let _ = std::fs::remove_dir_all(&base);
}

struct BrokenStore;

#[async_trait::async_trait]
impl StateStore for BrokenStore {
    async fn save(&self, _: &WorkflowState) -> Result<()> {
        Err(WorkflowError::Store("disk full".into()))
    }
    async fn load(&self, _: &str) -> Result<Option<WorkflowState>> {
        Ok(None)
    }
    async fn list(&self) -> Result<Vec<String>> {
        Ok(vec![])
    }
}

#[tokio::test]
async fn a_run_whose_progress_cannot_be_saved_stops_instead_of_working_unrecorded() {
    let after = Arc::new(AtomicUsize::new(0));
    let ran = after.clone();
    let wf = Workflow::new("pay").node(t("charge", 1)).node(
        Node::task("ship", move |_| {
            let ran = ran.clone();
            async move {
                ran.fetch_add(1, Ordering::SeqCst);
                Ok(json!(true))
            }
        })
        .after(["charge"]),
    );
    let s = Engine::new()
        .store(Arc::new(BrokenStore))
        .run(&wf, json!({}))
        .await
        .unwrap();
    let WorkflowStatus::Failed { error, .. } = &s.status else {
        panic!("expected a failed run, got {:?}", s.status)
    };
    assert!(error.contains("could not be saved"), "{error}");
    assert_eq!(
        after.load(Ordering::SeqCst),
        0,
        "nothing new starts after a failed save"
    );
}

#[tokio::test]
async fn resuming_with_a_definition_that_dropped_unfinished_work_is_refused() {
    let full = Workflow::new("invoice")
        .node(t("a", 1))
        .node(Node::approval("ok?", |_| "go on?".into()).after(["a"]))
        .node(t("pay", 2).after(["ok?"]));
    let engine = Engine::new();
    let s = engine.run(&full, json!({})).await.unwrap();
    assert_eq!(s.status, WorkflowStatus::WaitingApproval);

    let trimmed = Workflow::new("invoice").node(t("a", 1));
    let err = engine
        .resume(&trimmed, s.clone(), WorkflowControl::new())
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("ok?") && err.to_string().contains("pay"),
        "{err}"
    );

    // finished nodes that are no longer defined are fine
    let mut done = s;
    done.nodes.retain(|id, _| id == "a");
    done.status = WorkflowStatus::Paused;
    let s = engine
        .resume(&trimmed, done, WorkflowControl::new())
        .await
        .unwrap();
    assert_eq!(s.status, WorkflowStatus::Completed);
}
