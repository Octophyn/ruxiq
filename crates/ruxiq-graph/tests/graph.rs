//! The engine: steps, reducers, routing, threads, interrupts, time travel, subgraphs and streaming.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures_util::StreamExt;
use ruxiq_graph::*;
use ruxiq_tools::{CancelToken, Principal, RetryPolicy};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, GraphState)]
struct Log {
    topic: String,
    #[reducer(append)]
    log: Vec<String>,
    #[reducer(add)]
    n: i64,
}

fn entry(s: &str) -> LogUpdate {
    Log::update().log(vec![s.to_string()])
}

/// A graph whose nodes just log their name.
fn named(name: &str, nodes: &[&'static str]) -> StateGraph<Log> {
    nodes.iter().fold(StateGraph::new(name), |g, &n| {
        g.node(n, move |_, _| async move { Ok(entry(n)) })
    })
}

fn memory() -> Arc<InMemoryCheckpoints> {
    Arc::new(InMemoryCheckpoints::new())
}

// ------------------------------------------------------------------ state

fn longest(current: &mut String, new: String) {
    if new.len() > current.len() {
        *current = new;
    }
}

fn count_len(total: &mut usize, item: String) {
    *total += item.len();
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, GraphState)]
#[serde(rename_all = "camelCase")]
struct Every {
    /// Replaced.
    plain_one: Option<u32>,
    #[reducer(append)]
    list: Vec<u32>,
    #[reducer(merge)]
    map: BTreeMap<String, u32>,
    #[reducer(merge)]
    set: BTreeSet<u32>,
    #[reducer(add)]
    sum: f64,
    #[reducer(with = longest)]
    longest: String,
    #[reducer(with = count_len, update = String)]
    chars: usize,
    #[serde(rename = "kind")]
    r#type: String,
}

#[test]
fn every_reducer_combines_updates_its_own_way() {
    let mut s = Every::default();
    s.apply(
        Every::update()
            .plain_one(1)
            .list([1])
            .map([("a".to_string(), 1), ("b".to_string(), 1)])
            .set([1, 2])
            .sum(1.5)
            .longest("long")
            .chars("abc".to_string())
            .r#type("x"),
    )
    .unwrap();
    let before = s.clone();
    s.apply(Every::update()).unwrap();
    assert_eq!(s, before, "an empty update changes nothing");
    s.apply(
        Every::update()
            .plain_one(None)
            .list([2, 3])
            .map([("b".to_string(), 2)])
            .set([2, 3])
            .sum(1.0)
            .longest("no")
            .chars("de".to_string()),
    )
    .unwrap();
    assert_eq!(s.plain_one, None, "a value can be cleared");
    assert_eq!(s.list, [1, 2, 3]);
    assert_eq!(s.map, BTreeMap::from([("a".into(), 1), ("b".into(), 2)]));
    assert_eq!(s.set, BTreeSet::from([1, 2, 3]));
    assert_eq!(s.sum, 2.5);
    assert_eq!(s.longest, "long");
    assert_eq!(s.chars, 5);
    s.apply(Every::update().overwrite_list([9]).overwrite_chars(1usize))
        .unwrap();
    assert_eq!((s.list.as_slice(), s.chars), (&[9][..], 1));
    let mut other = Every::default();
    other.apply(s.clone().into_update()).unwrap();
    assert_eq!(other, s);
}

#[test]
fn updates_have_a_json_form_that_matches_the_state() {
    let u: EveryUpdate = serde_json::from_value(json!({
        "plainOne": null, "list": [1], "map": {"$overwrite": {"z": 1}}, "kind": "k"
    }))
    .unwrap();
    assert_eq!(u.plain_one, Some(None), "null is a value, not an omission");
    assert_eq!(u.list, Some(Change::Reduce(vec![1])));
    assert!(matches!(u.map, Some(Change::Overwrite(_))));
    assert_eq!(u.r#type.as_deref(), Some("k"));
    let back = serde_json::to_value(&u).unwrap();
    assert_eq!(
        back,
        json!({"plainOne": null, "list": [1], "map": {"$overwrite": {"z": 1}}, "kind": "k"})
    );
    assert!(
        serde_json::from_value::<EveryUpdate>(json!({"lsit": [1]})).is_err(),
        "a typo is an error"
    );
    assert_eq!(
        format!("{:?}", Every::update().sum(1.0)),
        "EveryUpdate{\"sum\":1.0}"
    );
}

// ------------------------------------------------------------------ building

#[test]
fn compile_reports_every_problem_at_once() {
    let g = named("g", &["a", "a"])
        .add_node(END, FnNode::new(|_: Log, _| async { Ok(()) }))
        .edge("a", "nowhere")
        .edge("ghost", "a")
        .join(["a", "gone"], "a")
        .join(Vec::<String>::new(), "a")
        .route_to("a", ["missing"], |_: &Log| END)
        .options("who", NodeOptions::new())
        .interrupt_before(["never"]);
    let Err(GraphError::Invalid(e)) = g.compile() else {
        panic!("compiled")
    };
    for part in [
        "two nodes `a`",
        "`__end__` cannot be used",
        "`nowhere`",
        "`ghost`",
        "`gone`",
        "waits for no node",
        "`missing`",
        "`who`",
        "`never`",
        "START",
    ] {
        assert!(e.contains(part), "{part} is missing in: {e}");
    }
}

#[test]
fn the_drawing_shows_edges_routes_and_commands() {
    let g = named("g", &["a", "b \"x\"", "c"])
        .edge(START, "a")
        .route_to("a", ["b \"x\"", END], |_: &Log| END)
        .options("b \"x\"", NodeOptions::new().leads_to(["c"]))
        .compile()
        .unwrap();
    assert_eq!(
        g.mermaid(),
        "flowchart TD\n    n0([start])\n    n1([end])\n    n2[\"a\"]\n    n3[\"b #quot;x#quot;\"]\n    n4[\"c\"]\n    n0 --> n2\n    n2 -.-> n3\n    n2 -.-> n1\n    n3 -.-> n4\n    n4 --> n1\n"
    );
}

// ------------------------------------------------------------------ flow

#[tokio::test]
async fn a_sequence_runs_in_order() {
    let g = named("g", &["a", "b"])
        .edge(START, "a")
        .edge("a", "b")
        .edge("b", END)
        .compile()
        .unwrap();
    let run = g.invoke(Log::update().topic("t")).await.unwrap();
    assert!(run.is_completed());
    assert_eq!(run.state.log, ["a", "b"]);
    assert_eq!((run.steps, run.checkpoint_id), (2, None));
}

#[tokio::test]
async fn branches_run_together_and_a_join_waits_for_all() {
    // a -> (b, c -> c2) -> d: the branches differ in length
    let g = named("g", &["a", "b", "c", "c2", "d"])
        .edge(START, "a")
        .edge("a", "b")
        .edge("a", "c")
        .edge("c", "c2")
        .join(["b", "c2"], "d")
        .compile()
        .unwrap();
    let run = g.invoke(Log::update()).await.unwrap();
    assert_eq!(
        run.state.log,
        ["a", "b", "c", "c2", "d"],
        "d runs once, last"
    );
    // without a join d runs for each arrival
    let g = named("g", &["a", "b", "c", "c2", "d"])
        .edge(START, "a")
        .edge("a", "b")
        .edge("a", "c")
        .edge("c", "c2")
        .edge("b", "d")
        .edge("c2", "d")
        .compile()
        .unwrap();
    let run = g.invoke(Log::update()).await.unwrap();
    assert_eq!(run.state.log, ["a", "b", "c", "d", "c2", "d"]);
}

#[tokio::test]
async fn parallel_nodes_really_run_at_the_same_time_and_merge_in_a_fixed_order() {
    let barrier = Arc::new(tokio::sync::Barrier::new(3));
    let mut g = StateGraph::<Log>::new("g");
    for (i, n) in ["a", "b", "c"].into_iter().enumerate() {
        let b = barrier.clone();
        g = g
            .node(n, move |_, _| {
                let b = b.clone();
                async move {
                    b.wait().await;
                    tokio::time::sleep(Duration::from_millis(30 - 10 * i as u64)).await;
                    Ok(entry(n))
                }
            })
            .edge(START, n);
    }
    let run = tokio::time::timeout(
        Duration::from_secs(5),
        g.compile().unwrap().invoke(Log::update()),
    )
    .await
    .expect("the nodes wait for each other")
    .unwrap();
    assert_eq!(run.state.log, ["a", "b", "c"], "whoever finishes first");
}

#[tokio::test]
async fn concurrency_is_bounded() {
    let (now, most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let (n, m) = (now.clone(), most.clone());
    let g = StateGraph::<Log>::new("g")
        .node("work", move |_, _| {
            let (n, m) = (n.clone(), m.clone());
            async move {
                m.fetch_max(n.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(5)).await;
                n.fetch_sub(1, Ordering::SeqCst);
                Ok(Log::update().n(1))
            }
        })
        .route(START, |_| Next::send_each("work", 0..20))
        .max_concurrency(3)
        .compile()
        .unwrap();
    assert_eq!(g.invoke(Log::update()).await.unwrap().state.n, 20);
    assert_eq!(most.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn two_nodes_replacing_one_field_is_an_error_not_a_race() {
    let set = |v: &'static str| move |_: Log, _: NodeCtx| async move { Ok(Log::update().topic(v)) };
    let g = StateGraph::new("g")
        .node("a", set("1"))
        .node("b", set("2"))
        .edge(START, "a")
        .edge(START, "b")
        .compile()
        .unwrap();
    let e = g.invoke(Log::update()).await.unwrap_err();
    assert!(
        matches!(&e, GraphError::Conflict { field, nodes } if field == "topic" && nodes == &["a", "b"])
    );
    assert!(e.to_string().contains("a and b both set `topic`"));
}

#[tokio::test]
async fn cycles_run_until_the_route_ends_them() {
    let g = named("g", &["work"])
        .node("count", |_, _| async { Ok(Log::update().n(1)) })
        .edge(START, "work")
        .edge("work", "count")
        .route("count", |s: &Log| if s.n < 3 { "work" } else { END })
        .compile()
        .unwrap();
    let run = g.invoke(Log::update()).await.unwrap();
    assert_eq!((run.state.n, run.state.log.len(), run.steps), (3, 3, 6));
}

#[tokio::test]
async fn an_endless_cycle_stops_at_the_limit_and_can_be_continued() {
    let g = StateGraph::<Log>::new("g")
        .node("again", |_, _| async { Ok(Log::update().n(1)) })
        .edge(START, "again")
        .edge("again", "again")
        .recursion_limit(4)
        .checkpoints(memory())
        .compile()
        .unwrap();
    let cfg = RunConfig::thread("t");
    let e = g.invoke_with(Log::update(), cfg.clone()).await.unwrap_err();
    assert!(matches!(e, GraphError::RecursionLimit(4)));
    let s = g.state(&cfg).await.unwrap().unwrap();
    assert_eq!((s.state.n, s.next), (4, vec!["again".to_string()]));
    let e = g
        .continue_run(cfg.clone().recursion_limit(2))
        .await
        .unwrap_err();
    assert!(matches!(e, GraphError::RecursionLimit(2)));
    assert_eq!(g.state(&cfg).await.unwrap().unwrap().state.n, 6);
}

#[tokio::test]
async fn map_reduce_runs_a_node_once_per_item() {
    #[derive(Deserialize)]
    struct Job {
        word: String,
    }
    let g = named("g", &["sum up"])
        .node("len", |_, ctx: NodeCtx| async move {
            let job: Job = ctx.item()?;
            Ok(Log::update().n(job.word.len() as i64).log(vec![job.word]))
        })
        .route(START, |s: &Log| {
            Next::send_each("len", s.topic.split(' ').map(|w| json!({"word": w})))
        })
        .edge("len", "sum up")
        .compile()
        .unwrap();
    let run = g
        .invoke(Log::update().topic("one two three"))
        .await
        .unwrap();
    assert_eq!(run.state.n, 11);
    assert_eq!(
        run.state.log,
        ["one", "two", "three", "sum up"],
        "in order, and what follows runs once"
    );
}

#[tokio::test]
async fn commands_update_and_choose_the_next_node() {
    let g = named("g", &["b", "c", "also"])
        .node("a", |_, _| async {
            Ok(Command::update(entry("a")).goto(Next::to("c")))
        })
        .edge(START, "a")
        .edge("a", "also")
        .compile()
        .unwrap();
    let run = g.invoke(Log::update()).await.unwrap();
    assert_eq!(run.state.log, ["a", "also", "c"], "besides the edges");
}

#[tokio::test]
async fn a_target_that_does_not_exist_is_reported() {
    let g = named("g", &["a"])
        .edge(START, "a")
        .route("a", |_: &Log| "typo")
        .compile()
        .unwrap();
    let e = g.invoke(Log::update()).await.unwrap_err();
    assert_eq!(e.to_string(), "`a` leads to `typo`, which is not a node");
    let g = named("g", &["a", "b"])
        .edge(START, "a")
        .route_to("a", [END], |_: &Log| "b")
        .compile()
        .unwrap();
    let e = g.invoke(Log::update()).await.unwrap_err().to_string();
    assert!(e.contains("not one of the targets declared"), "{e}");
}

// ------------------------------------------------------------------ failures

#[tokio::test]
async fn failures_name_the_node_and_panics_are_contained() {
    let g = named("g", &[])
        .node("bad", |s: Log, _| async move {
            if s.topic == "panic" {
                panic!("oh no");
            }
            let n: u32 = s.topic.parse()?;
            Ok(Log::update().n(n as i64))
        })
        .edge(START, "bad")
        .compile()
        .unwrap();
    let e = g.invoke(Log::update().topic("x")).await.unwrap_err();
    assert_eq!(
        e.to_string(),
        "node `bad` failed: invalid digit found in string"
    );
    let e = g.invoke(Log::update().topic("panic")).await.unwrap_err();
    assert_eq!(e.to_string(), "node `bad` failed: it panicked: oh no");
    assert_eq!(g.invoke(Log::update().topic("7")).await.unwrap().state.n, 7);
}

#[tokio::test(start_paused = true)]
async fn nodes_are_retried_and_timed_out_as_configured() {
    let tries = Arc::new(AtomicUsize::new(0));
    let once = Arc::new(AtomicUsize::new(0));
    let (t, o) = (tries.clone(), once.clone());
    let build = |opts: NodeOptions| {
        let (t, o) = (t.clone(), o.clone());
        StateGraph::<Log>::new("g")
            .node("flaky", move |_, ctx: NodeCtx| {
                let (t, o) = (t.clone(), o.clone());
                async move {
                    let id: usize = ctx
                        .once("charge", async { Ok(o.fetch_add(1, Ordering::SeqCst)) })
                        .await?;
                    match t.fetch_add(1, Ordering::SeqCst) {
                        0 => Err("first".into()),
                        1 => {
                            tokio::time::sleep(Duration::from_secs(60)).await;
                            Ok(Log::update())
                        }
                        _ => Ok(Log::update().n(10 + id as i64)),
                    }
                }
            })
            .options("flaky", opts)
            .edge(START, "flaky")
            .compile()
            .unwrap()
    };
    let opts = NodeOptions::new()
        .timeout(Duration::from_secs(5))
        .retry(RetryPolicy::exponential(3, Duration::from_secs(1)));
    let run = build(opts.clone()).invoke(Log::update()).await.unwrap();
    assert_eq!(run.state.n, 10);
    assert_eq!(tries.load(Ordering::SeqCst), 3, "failed, timed out, worked");
    assert_eq!(once.load(Ordering::SeqCst), 1, "`once` was not repeated");
    tries.store(0, Ordering::SeqCst);
    let picky = opts.retry_if(|e| e.to_string() != "first");
    let e = build(picky).invoke(Log::update()).await.unwrap_err();
    assert!(e.to_string().contains("first"));
    assert_eq!(tries.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn continuing_after_a_failure_repeats_only_what_failed() {
    let broken = Arc::new(AtomicUsize::new(1));
    let good_runs = Arc::new(AtomicUsize::new(0));
    let (b, r) = (broken.clone(), good_runs.clone());
    let g = named("g", &["end"])
        .node("good", move |_, _| {
            r.fetch_add(1, Ordering::SeqCst);
            async { Ok(entry("good")) }
        })
        .node("bad", move |_, _| {
            let b = b.clone();
            async move {
                tokio::time::sleep(Duration::from_millis(50)).await;
                if b.load(Ordering::SeqCst) == 1 {
                    return Err("down".into());
                }
                Ok(entry("bad"))
            }
        })
        .edge(START, "good")
        .edge(START, "bad")
        .join(["good", "bad"], "end")
        .checkpoints(memory())
        .compile()
        .unwrap();
    let cfg = RunConfig::thread("t");
    assert!(g.invoke_with(Log::update(), cfg.clone()).await.is_err());
    let s = g.state(&cfg).await.unwrap().unwrap();
    assert_eq!(s.next, ["bad"]);
    assert_eq!(s.errors["bad"], "down");
    broken.store(0, Ordering::SeqCst);
    let run = g.continue_run(cfg.clone()).await.unwrap();
    assert_eq!(run.state.log, ["good", "bad", "end"]);
    assert_eq!(good_runs.load(Ordering::SeqCst), 1);
    assert!(g.state(&cfg).await.unwrap().unwrap().errors.is_empty());
}

#[tokio::test]
async fn a_cancelled_run_stops_at_once_and_can_be_continued() {
    let slow = Arc::new(AtomicUsize::new(1));
    let s = slow.clone();
    let g = named("g", &["a"])
        .node("slow", move |_, _| {
            let s = s.clone();
            async move {
                if s.load(Ordering::SeqCst) == 1 {
                    tokio::time::sleep(Duration::from_secs(3600)).await;
                }
                Ok(entry("slow"))
            }
        })
        .edge(START, "a")
        .edge("a", "slow")
        .checkpoints(memory())
        .compile()
        .unwrap();
    let token = CancelToken::new();
    let cfg = RunConfig::thread("t").cancel(token.clone());
    let task = tokio::spawn({
        let g = g.clone();
        async move { g.invoke_with(Log::update(), cfg).await }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    token.cancel();
    let run = tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(run.status, GraphStatus::Cancelled);
    assert_eq!(
        (run.state.log, run.next),
        (vec!["a".to_string()], vec!["slow".to_string()])
    );
    slow.store(0, Ordering::SeqCst);
    let run = g.continue_run(RunConfig::thread("t")).await.unwrap();
    assert_eq!(run.state.log, ["a", "slow"]);
}

// ------------------------------------------------------------------ threads

#[tokio::test]
async fn a_thread_remembers_and_belongs_to_its_owner() {
    let g = named("g", &["a"])
        .edge(START, "a")
        .checkpoints(memory())
        .compile()
        .unwrap();
    let alice = Principal::anonymous().tenant("acme").subject("alice");
    let bob = Principal::anonymous().tenant("acme").subject("bob");
    let a = RunConfig::thread("t").principal(alice.clone());
    let b = RunConfig::thread("t").principal(bob.clone());
    g.invoke_with(entry("hi"), a.clone()).await.unwrap();
    let run = g.invoke_with(entry("again"), a.clone()).await.unwrap();
    assert_eq!(run.state.log, ["hi", "a", "again", "a"]);
    assert!(
        g.state(&b).await.unwrap().is_none(),
        "bob has no thread `t`"
    );
    let run = g.invoke_with(entry("bob"), b.clone()).await.unwrap();
    assert_eq!(run.state.log, ["bob", "a"]);
    assert_eq!(g.threads(&alice, None, 10).await.unwrap(), ["t"]);
    assert!(g.delete_thread(&b).await.unwrap());
    assert!(g.state(&a).await.unwrap().is_some());
    assert!(g.threads(&bob, None, 10).await.unwrap().is_empty());
}

#[tokio::test]
async fn threads_need_a_store_and_checkpoints_need_a_thread() {
    let g = named("g", &["a"]).edge(START, "a").compile().unwrap();
    let e = g
        .invoke_with(Log::update(), RunConfig::thread("t"))
        .await
        .unwrap_err();
    assert!(matches!(e, GraphError::NoStore(_)), "{e}");
    let g = g.with_checkpoints(memory());
    let e = g
        .invoke_with(Log::update(), RunConfig::new().checkpoint("x"))
        .await
        .unwrap_err();
    assert!(e.to_string().contains("needs a thread"));
    let e = g.continue_run(RunConfig::thread("new")).await.unwrap_err();
    assert!(e.to_string().contains("nothing to continue"));
    let e = g
        .continue_run(RunConfig::thread("new").checkpoint("x"))
        .await
        .unwrap_err();
    assert!(e.to_string().contains("no checkpoint `x`"));
}

#[tokio::test]
async fn history_replay_and_branching() {
    let runs = Arc::new(AtomicUsize::new(0));
    let r = runs.clone();
    let g = named("g", &["a"])
        .node("b", move |s: Log, _| {
            let n = r.fetch_add(1, Ordering::SeqCst);
            async move { Ok(entry(&format!("b{n} {}", s.topic))) }
        })
        .edge(START, "a")
        .edge("a", "b")
        .checkpoints(memory())
        .compile()
        .unwrap();
    let cfg = RunConfig::thread("t").metadata("by", "test");
    let first = g
        .invoke_with(Log::update().topic("x"), cfg.clone())
        .await
        .unwrap();
    let h = g.history(&cfg, None, 10).await.unwrap();
    assert_eq!(
        h.iter()
            .map(|s| (s.seq, s.step, s.source))
            .collect::<Vec<_>>(),
        [
            (2, 2, Source::Step),
            (1, 1, Source::Step),
            (0, 0, Source::Input)
        ]
    );
    assert_eq!(h[0].parent_id.as_deref(), Some(h[1].checkpoint_id.as_str()));
    assert_eq!(h[0].metadata["by"], "test");
    assert_eq!(h[1].next, ["b"]);
    assert_eq!(g.history(&cfg, Some(1), 10).await.unwrap().len(), 1);

    // replay: b runs again, a does not
    let past = cfg.clone().checkpoint(&h[1].checkpoint_id);
    let again = g.continue_run(past.clone()).await.unwrap();
    assert_eq!(first.state.log, ["a", "b0 x"]);
    assert_eq!(again.state.log, ["a", "b1 x"]);

    // branch: change the past, then go on from there
    let edit = g
        .update_state(&past, Log::update().topic("y"), None)
        .await
        .unwrap();
    assert_eq!(edit.parent_id.as_deref(), Some(h[1].checkpoint_id.as_str()));
    assert_eq!(
        (edit.source, edit.next.as_slice()),
        (Source::Update, &["b".to_string()][..])
    );
    let branch = g.continue_run(cfg.clone()).await.unwrap();
    assert_eq!(branch.state.log, ["a", "b2 y"]);
    // nothing was lost
    let old = cfg.clone().checkpoint(first.checkpoint_id.unwrap());
    assert_eq!(g.state(&old).await.unwrap().unwrap().state, first.state);

    // a new message on an old checkpoint forgets what came after
    let run = g.invoke_with(Log::update().topic("z"), old).await.unwrap();
    assert_eq!(run.state.log, ["a", "b0 x", "a", "b3 z"]);
}

#[tokio::test]
async fn state_edits_can_stand_in_for_a_node() {
    let g = named("g", &["a", "b", "c"])
        .edge(START, "a")
        .edge("a", "b")
        .edge("b", "c")
        .checkpoints(memory())
        .compile()
        .unwrap();
    let cfg = RunConfig::thread("t");
    let s = g
        .update_state(&cfg, entry("by hand"), Some("a"))
        .await
        .unwrap();
    assert_eq!(s.next, ["b"], "a new thread, as if `a` had run");
    let run = g.continue_run(cfg.clone()).await.unwrap();
    assert_eq!(run.state.log, ["by hand", "b", "c"]);
    let e = g.update_state(&cfg, entry("x"), Some("ghost")).await;
    assert!(e.unwrap_err().to_string().contains("no node `ghost`"));
}

#[tokio::test]
async fn a_forked_thread_goes_its_own_way() {
    let g = named("g", &["a", "b"])
        .edge(START, "a")
        .edge("a", "b")
        .interrupt_before(["b"])
        .checkpoints(memory())
        .compile()
        .unwrap();
    let cfg = RunConfig::thread("t");
    g.invoke_with(Log::update(), cfg.clone()).await.unwrap();
    let f = g.fork_thread(&cfg, "copy").await.unwrap();
    assert_eq!(
        (f.source, f.seq, f.next.as_slice()),
        (Source::Fork, 0, &["b".to_string()][..])
    );
    let run = g.continue_run(RunConfig::thread("copy")).await.unwrap();
    assert_eq!(run.state.log, ["a", "b"]);
    assert_eq!(g.state(&cfg).await.unwrap().unwrap().state.log, ["a"]);
    assert!(
        g.fork_thread(&cfg, "copy").await.is_err(),
        "never overwrites"
    );
}

#[tokio::test]
async fn two_runs_of_one_thread_cannot_overwrite_each_other() {
    let g = StateGraph::<Log>::new("g")
        .node("a", |_, _| async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            Ok(entry("a"))
        })
        .edge(START, "a")
        .checkpoints(memory())
        .compile()
        .unwrap();
    let cfg = RunConfig::thread("t");
    let (x, y) = tokio::join!(
        g.invoke_with(entry("x"), cfg.clone()),
        g.invoke_with(entry("y"), cfg.clone())
    );
    assert!(x.is_ok() != y.is_ok(), "one wins");
    assert!(matches!(x.and(y), Err(GraphError::Concurrent)));
    // the second started from the first one's input, so the first could not save its next step
    let log = g.state(&cfg).await.unwrap().unwrap().state.log;
    assert_eq!(log, ["x", "y", "a"], "one consistent history");
}

// ------------------------------------------------------------------ interrupts

fn asking(store: Arc<dyn CheckpointStore>, effects: Arc<AtomicUsize>) -> Graph<Log> {
    named("g", &["done"])
        .node("ask", move |_, ctx: NodeCtx| {
            let effects = effects.clone();
            async move {
                ctx.once("prepare", async {
                    effects.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
                .await?;
                let name: String = ctx.interrupt("name?")?;
                let age: u32 = ctx.interrupt(json!({"ask": "age?", "of": name}))?;
                Ok(entry(&format!("{name} is {age}")))
            }
        })
        .edge(START, "ask")
        .edge("ask", "done")
        .checkpoints(store)
        .compile()
        .unwrap()
}

#[tokio::test]
async fn interrupts_wait_for_answers_even_in_another_process() {
    let (store, effects) = (memory(), Arc::new(AtomicUsize::new(0)));
    let cfg = RunConfig::thread("t");
    let run = asking(store.clone(), effects.clone())
        .invoke_with(Log::update(), cfg.clone())
        .await
        .unwrap();
    assert_eq!(run.status, GraphStatus::Interrupted);
    assert_eq!(run.interrupts[0].payload, "name?");
    assert_eq!(run.next, ["ask"]);
    // another instance of the program picks it up
    let g = asking(store, effects.clone());
    let s = g.state(&cfg).await.unwrap().unwrap();
    assert_eq!(s.interrupts, run.interrupts);
    let run = g.resume("Ada", cfg.clone()).await.unwrap();
    assert_eq!(
        run.interrupts[0].payload,
        json!({"ask": "age?", "of": "Ada"})
    );
    let run = g.resume("old", cfg.clone()).await.unwrap();
    assert_eq!(run.status, GraphStatus::Interrupted, "asked again");
    assert!(run.interrupts[0].rejected.as_ref().unwrap().contains("u32"));
    let run = g.resume(36, cfg.clone()).await.unwrap();
    assert_eq!(run.state.log, ["Ada is 36", "done"]);
    assert_eq!(effects.load(Ordering::SeqCst), 1);
    let e = g.resume(1, cfg).await.unwrap_err().to_string();
    assert!(e.contains("no interrupt is open"), "{e}");
}

#[tokio::test]
async fn an_old_interrupt_can_be_answered_differently() {
    let g = asking(memory(), Arc::default());
    let cfg = RunConfig::thread("t");
    let asked = g.invoke_with(Log::update(), cfg.clone()).await.unwrap();
    g.resume("Ada", cfg.clone()).await.unwrap();
    g.resume(36, cfg.clone()).await.unwrap();
    let past = cfg.clone().checkpoint(asked.checkpoint_id.unwrap());
    g.resume("Bob", past).await.unwrap();
    let run = g.resume(7, cfg).await.unwrap();
    assert_eq!(run.state.log, ["Bob is 7", "done"]);
}

#[tokio::test]
async fn several_interrupts_are_answered_by_id_in_any_order() {
    let runs = Arc::new(AtomicUsize::new(0));
    let r = runs.clone();
    let g = named("g", &["free"])
        .node("ask", move |_, ctx: NodeCtx| {
            r.fetch_add(1, Ordering::SeqCst);
            async move {
                let who: String = ctx.item()?;
                let a: i64 = ctx.interrupt(who.clone())?;
                Ok(Log::update().n(a).log(vec![who]))
            }
        })
        .route(START, |_| Next::send_each("ask", ["x", "y"]).and("free"))
        .checkpoints(memory())
        .compile()
        .unwrap();
    let cfg = RunConfig::thread("t");
    let run = g.invoke_with(Log::update(), cfg.clone()).await.unwrap();
    assert_eq!(run.interrupts.len(), 2);
    let e = g.resume(1, cfg.clone()).await.unwrap_err().to_string();
    assert!(e.contains("2 interrupts are open") && e.contains(&run.interrupts[0].id));
    let (x, y) = (run.interrupts[0].id.clone(), run.interrupts[1].id.clone());
    let run = g.resume_many([(y, json!(20))], cfg.clone()).await.unwrap();
    assert_eq!(run.interrupts.len(), 1);
    assert_eq!(run.interrupts[0].id, x);
    assert_eq!(runs.load(Ordering::SeqCst), 3, "x was not bothered again");
    let run = g.resume(1, cfg.clone()).await.unwrap();
    assert!(run.is_completed());
    assert_eq!(
        (run.state.n, run.state.log),
        (21, vec!["x".into(), "y".into(), "free".into()])
    );
    assert!(g.resume_many([("zz".into(), json!(1))], cfg).await.is_err());
}

#[tokio::test]
async fn interrupting_without_a_store_is_an_error() {
    let g = StateGraph::<Log>::new("g")
        .node("ask", |_, ctx: NodeCtx| async move {
            ctx.interrupt::<Value>("?")?;
            Ok(())
        })
        .edge(START, "ask")
        .compile()
        .unwrap();
    assert!(matches!(
        g.invoke(Log::update()).await,
        Err(GraphError::NoStore(_))
    ));
}

#[tokio::test]
async fn static_interrupts_pause_before_and_after_nodes() {
    let g = named("g", &["a", "b", "c"])
        .edge(START, "a")
        .edge("a", "b")
        .edge("b", "c")
        .interrupt_before(["b"])
        .interrupt_after(["b"])
        .checkpoints(memory())
        .compile()
        .unwrap();
    let cfg = RunConfig::thread("t");
    let run = g.invoke_with(Log::update(), cfg.clone()).await.unwrap();
    assert_eq!(
        (run.status, run.next.as_slice()),
        (GraphStatus::Interrupted, &["b".to_string()][..])
    );
    g.update_state(&cfg, entry("looked at"), None)
        .await
        .unwrap();
    let run = g.continue_run(cfg.clone()).await.unwrap();
    assert_eq!(
        (run.status, run.next.as_slice()),
        (GraphStatus::Interrupted, &["c".to_string()][..])
    );
    let run = g.continue_run(cfg.clone()).await.unwrap();
    assert_eq!(run.state.log, ["a", "looked at", "b", "c"]);
    assert!(
        g.continue_run(cfg).await.unwrap().is_completed(),
        "nothing left"
    );
    // per run
    let run = g
        .invoke_with(Log::update(), RunConfig::thread("u").interrupt_after(["a"]))
        .await
        .unwrap();
    assert_eq!(run.state.log, ["a"]);
}

// ------------------------------------------------------------------ subgraphs

fn inner(attempts: Arc<AtomicUsize>) -> StateGraph<Log> {
    named("inner", &["i1", "i3"])
        .node("i2", move |_, ctx: NodeCtx| {
            attempts.fetch_add(1, Ordering::SeqCst);
            async move {
                let a: String = ctx.interrupt("inside?")?;
                let b: String = ctx.interrupt("still inside?")?;
                Ok(entry(&(a + &b)))
            }
        })
        .edge(START, "i1")
        .edge("i1", "i2")
        .edge("i2", "i3")
}

#[tokio::test]
async fn interrupts_inside_nested_subgraphs_are_answered_from_outside() {
    let store = memory();
    let build = || {
        let deep = inner(Arc::default()).compile().unwrap();
        let middle = named("middle", &["m"])
            .add_node("deep", Subgraph::shared(deep))
            .edge(START, "m")
            .edge("m", "deep")
            .compile()
            .unwrap();
        named("outer", &["o"])
            .add_node(
                "sub",
                Subgraph::new(
                    middle,
                    |s: &Log, _| Ok(Log::update().topic(s.topic.clone())),
                    |_, c: Log| Ok(Log::update().log(c.log)),
                ),
            )
            .edge(START, "sub")
            .edge("sub", "o")
            .checkpoints(store.clone())
            .compile()
            .unwrap()
    };
    let cfg = RunConfig::thread("t");
    let run = build()
        .invoke_with(Log::update(), cfg.clone())
        .await
        .unwrap();
    assert_eq!(
        (run.status, run.interrupts[0].payload.clone()),
        (GraphStatus::Interrupted, json!("inside?"))
    );
    assert_eq!(run.next, ["sub"]);
    let run = build().resume("x", cfg.clone()).await.unwrap();
    assert_eq!(run.interrupts[0].payload, "still inside?");
    let run = build().resume("y", cfg.clone()).await.unwrap();
    assert_eq!(
        run.state.log,
        ["m", "i1", "xy", "i3", "o"],
        "nothing ran twice"
    );
}

#[tokio::test]
async fn a_static_interrupt_in_a_subgraph_is_resumed_from_outside() {
    let sub = named("inner", &["i1", "i2", "i3"])
        .edge(START, "i1")
        .edge("i1", "i2")
        .edge("i2", "i3")
        .interrupt_before(["i2", "i3"])
        .compile()
        .unwrap();
    let g = named("outer", &["o"])
        .add_node("sub", Subgraph::shared(sub))
        .edge(START, "sub")
        .edge("sub", "o")
        .checkpoints(memory())
        .compile()
        .unwrap();
    let cfg = RunConfig::thread("t");
    let run = g.invoke_with(entry("in"), cfg.clone()).await.unwrap();
    assert_eq!(
        run.interrupts[0].payload,
        json!({"kind": "pause", "next": ["i2"]})
    );
    let run = g.resume(Value::Null, cfg.clone()).await.unwrap();
    assert_eq!(
        run.interrupts[0].payload,
        json!({"kind": "pause", "next": ["i3"]})
    );
    let run = g.resume(Value::Null, cfg).await.unwrap();
    assert_eq!(run.state.log, ["in", "i1", "i2", "i3", "o"]);
}

#[tokio::test]
async fn a_failed_subgraph_carries_on_where_it_was() {
    let (first, broken) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(1)));
    let (f, b) = (first.clone(), broken.clone());
    let sub = StateGraph::<Log>::new("inner")
        .node("i1", move |_, _| {
            f.fetch_add(1, Ordering::SeqCst);
            async { Ok(entry("i1")) }
        })
        .node("i2", move |_, _| {
            let broken = b.load(Ordering::SeqCst) == 1;
            async move {
                if broken {
                    Err("down".into())
                } else {
                    Ok(entry("i2"))
                }
            }
        })
        .edge(START, "i1")
        .edge("i1", "i2")
        .compile()
        .unwrap();
    let g = StateGraph::<Log>::new("outer")
        .add_node("sub", Subgraph::shared(sub))
        .edge(START, "sub")
        .checkpoints(memory())
        .compile()
        .unwrap();
    let cfg = RunConfig::thread("t");
    let e = g.invoke_with(Log::update(), cfg.clone()).await.unwrap_err();
    assert_eq!(e.to_string(), "node `sub` failed: node `i2` failed: down");
    broken.store(0, Ordering::SeqCst);
    let run = g.continue_run(cfg.clone()).await.unwrap();
    assert_eq!(run.state.log, ["i1", "i2"]);
    assert_eq!(first.load(Ordering::SeqCst), 1);
    // reached again, it starts afresh
    let run = g.invoke_with(Log::update(), cfg).await.unwrap();
    assert_eq!(run.state.log, ["i1", "i2", "i1", "i2"]);
}

// ------------------------------------------------------------------ streaming

#[tokio::test]
async fn each_stream_mode_carries_its_own_events() {
    let sub = StateGraph::<Log>::new("inner")
        .node("talk", |_, ctx: NodeCtx| async move {
            ctx.emit_text("hel");
            ctx.emit_text("lo");
            ctx.emit(json!({"progress": 1}));
            Ok(entry("talk"))
        })
        .edge(START, "talk")
        .compile()
        .unwrap();
    let g = named("g", &["a"])
        .add_node("sub", Subgraph::shared(sub))
        .edge(START, "a")
        .edge("a", "sub")
        .compile()
        .unwrap();
    let collect = |modes: Vec<StreamMode>| {
        let g = g.clone();
        async move {
            let mut s = g.stream(Log::update(), RunConfig::new().modes(modes));
            let mut all = vec![];
            while let Some(e) = s.next().await {
                all.push(serde_json::to_value(e).unwrap());
            }
            assert!(s.finish().await.unwrap().is_completed());
            all
        }
    };
    let e = collect(vec![StreamMode::Messages]).await;
    assert_eq!(
        e[0],
        json!({"path": ["sub"], "step": 1, "event": "message", "node": "talk", "delta": "hel"})
    );
    assert_eq!(e.len(), 2);
    let e = collect(vec![StreamMode::Custom]).await;
    assert_eq!(e[0]["data"], json!({"progress": 1}));
    assert_eq!(e.len(), 1);
    let e = collect(vec![]).await;
    assert_eq!(
        e[0],
        json!({"step": 1, "event": "update", "node": "a", "update": {"log": ["a"]}})
    );
    assert_eq!(e.len(), 3, "updates by default: a, talk in sub, sub");
    let e = collect(vec![StreamMode::Values]).await;
    let outer: Vec<_> = e.iter().filter(|e| e["path"].is_null()).collect();
    assert_eq!(outer.len(), 3, "the input and two steps");
    assert_eq!(outer[2]["state"]["log"], json!(["a", "talk"]));
    let e = collect(vec![StreamMode::Debug]).await;
    for name in ["task_started", "task_finished", "checkpoint"] {
        assert!(e.iter().any(|e| e["event"] == name), "{name}");
    }
}

#[tokio::test]
async fn interrupts_are_streamed_in_every_mode() {
    let g = asking(memory(), Arc::default());
    let mut s = g.stream(
        Log::update(),
        RunConfig::thread("t").modes([StreamMode::Custom]),
    );
    let e = s.next().await.unwrap();
    assert!(
        matches!(e.data, EventData::Interrupted { ref interrupts } if interrupts[0].payload == "name?")
    );
    assert!(s.next().await.is_none());
    assert_eq!(s.finish().await.unwrap().status, GraphStatus::Interrupted);
}

// ------------------------------------------------------------------ state known at run time

#[tokio::test]
async fn a_json_state_works_like_a_typed_one() {
    let start = JsonState::new()
        .field("log", Reducer::Append)
        .value("log", json!([]));
    let g = StateGraph::starting_with("g", start)
        .node("a", |s: JsonState, _| async move {
            Ok(JsonUpdate::default().set("log", json!([s.get("topic")])))
        })
        .edge(START, "a")
        .checkpoints(memory())
        .compile()
        .unwrap();
    let cfg = RunConfig::thread("t");
    let say = |t: &str| JsonUpdate::default().set("topic", t);
    g.invoke_with(say("x"), cfg.clone()).await.unwrap();
    let run = g.invoke_with(say("y"), cfg).await.unwrap();
    assert_eq!(
        run.state.get("log"),
        &json!(["x", "y"]),
        "reducers survive the store"
    );
}

// ------------------------------------------------------------------ serving

fn slow_graph() -> Graph<Log> {
    StateGraph::<Log>::new("g")
        .node("quick", |_, _| async { Ok(entry("quick")) })
        .node("slow", |s: Log, _| async move {
            let ms = if s.topic == "slow" { 300 } else { 1 };
            tokio::time::sleep(Duration::from_millis(ms)).await;
            Ok(entry(&format!("done {}", s.topic)))
        })
        .edge(START, "quick")
        .edge("quick", "slow")
        .checkpoints(memory())
        .compile()
        .unwrap()
}

async fn double(policy: DoubleText) -> (Result<GraphRun<Value>>, Result<GraphRun<Value>>, Value) {
    let t = Threads::new().graph(slow_graph());
    let cfg = || RunConfig::thread("t");
    let input = |topic: &str| GraphInput::Update(json!({"topic": topic, "log": [topic]}));
    t.run("g", input("zero"), cfg(), DoubleText::Reject)
        .await
        .unwrap();
    let first = {
        let (t, i) = (t.clone(), input("slow"));
        tokio::spawn(async move { t.run("g", i, cfg(), DoubleText::Reject).await })
    };
    tokio::time::sleep(Duration::from_millis(100)).await;
    let second = t.run("g", input("two"), cfg(), policy).await;
    let first = first.await.unwrap();
    let state = t
        .get("g")
        .unwrap()
        .state(&cfg())
        .await
        .unwrap()
        .unwrap()
        .state;
    (first, second, state["log"].clone())
}

#[tokio::test]
async fn double_texting_follows_the_policy() {
    let zero = ["zero", "quick", "done zero"];
    let with = |more: &[&str]| json!([&zero[..], more].concat());

    let (first, second, log) = double(DoubleText::Reject).await;
    assert!(first.unwrap().is_completed());
    assert!(matches!(second, Err(GraphError::Busy)));
    assert_eq!(log, with(&["slow", "quick", "done slow"]));

    let (first, second, log) = double(DoubleText::Enqueue).await;
    assert!(first.unwrap().is_completed() && second.unwrap().is_completed());
    assert_eq!(
        log,
        with(&["slow", "quick", "done slow", "two", "quick", "done two"])
    );

    let (first, second, log) = double(DoubleText::Interrupt).await;
    assert_eq!(first.unwrap().status, GraphStatus::Cancelled);
    assert!(second.unwrap().is_completed());
    assert_eq!(log, with(&["slow", "quick", "two", "quick", "done two"]));

    let (first, second, log) = double(DoubleText::Rollback).await;
    assert_eq!(first.unwrap().status, GraphStatus::Cancelled);
    assert!(second.unwrap().is_completed());
    assert_eq!(log, with(&["two", "quick", "done two"]));
}

#[tokio::test]
async fn served_threads_can_be_cancelled_and_are_released() {
    let t = Threads::new().graph(slow_graph());
    let cfg = RunConfig::thread("t");
    assert!(!t.cancel("g", &cfg).unwrap(), "nothing runs");
    let run = {
        let (t, cfg) = (t.clone(), cfg.clone());
        tokio::spawn(async move {
            t.run(
                "g",
                GraphInput::Update(json!({"topic": "slow"})),
                cfg,
                DoubleText::Reject,
            )
            .await
        })
    };
    tokio::time::sleep(Duration::from_millis(100)).await;
    let other = cfg.clone().principal(Principal::anonymous().subject("eve"));
    assert!(
        !t.cancel("g", &other).unwrap(),
        "another caller's `t` is another thread"
    );
    assert!(matches!(
        t.delete_thread("g", &cfg).await,
        Err(GraphError::Busy)
    ));
    assert!(t.cancel("g", &cfg).unwrap());
    assert_eq!(run.await.unwrap().unwrap().status, GraphStatus::Cancelled);
    assert!(t.delete_thread("g", &cfg).await.unwrap(), "free again");
    let bad = GraphInput::Update(json!({"topci": "x"}));
    let e = t.run("g", bad, cfg, DoubleText::Reject).await.unwrap_err();
    assert!(e.to_string().contains("topci"), "{e}");
}
