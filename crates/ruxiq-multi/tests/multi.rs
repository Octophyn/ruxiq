use std::sync::Arc;
use std::time::Duration;

use ruxiq_agent::{Agent, RunControl, RunOptions, RunStatus};
use ruxiq_multi::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{Principal, Tool, ToolContext, ToolError, ToolRegistry};
use serde_json::json;

fn scripted(replies: Vec<Reply>) -> (Arc<ScriptedLlm>, Arc<Agent>) {
    let llm = Arc::new(ScriptedLlm::new(replies));
    (llm.clone(), Arc::new(Agent::builder(llm).build().unwrap()))
}

fn named(name: &str, replies: Vec<Reply>) -> (Arc<ScriptedLlm>, Arc<Agent>) {
    let llm = Arc::new(ScriptedLlm::new(replies));
    (
        llm.clone(),
        Arc::new(Agent::builder(llm).name(name).build().unwrap()),
    )
}

#[tokio::test]
async fn a_supervisor_delegates_to_workers_and_combines_their_answers() {
    let (_, researcher) = scripted(vec![Reply::text("Rust 1.0 shipped in 2015.")]);
    let (rllm, writer) = scripted(vec![Reply::text("Rust reached 1.0 in 2015.")]);
    let sup_llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("researcher", json!({"task": "When did Rust 1.0 ship?"})),
        Reply::call(
            "writer",
            json!({"task": "Write one sentence: Rust 1.0 shipped in 2015."}),
        ),
        Reply::text("Final: Rust reached 1.0 in 2015."),
    ]));
    let sup = supervise(
        Agent::builder(sup_llm.clone()),
        &[
            Worker::new("researcher", "Finds facts", researcher),
            Worker::new("writer", "Writes prose", writer),
        ],
    )
    .build()
    .unwrap();
    let r = sup.run("Tell me when Rust 1.0 came out").await.unwrap();
    assert_eq!(r.text(), Some("Final: Rust reached 1.0 in 2015."));
    assert_eq!(r.state.tool_calls, 2);
    // the worker saw only the task it was given, not the supervisor's conversation
    assert_eq!(rllm.prompts()[0].history.len(), 1);
    assert!(
        rllm.prompts()[0].history[0]
            .content
            .contains("Rust 1.0 shipped in 2015")
    );
}

#[tokio::test]
async fn delegation_is_depth_limited() {
    let (leaf_llm, leaf) = scripted(vec![Reply::text("never asked")]);
    let inner_llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("deeper", json!({"task": "go deeper"})),
        Reply::text("I could not delegate, so I did it myself."),
    ]));
    let inner = Arc::new(
        Agent::builder(inner_llm.clone())
            .tool(Arc::new(
                AgentTool::new("deeper", "A deeper agent", leaf).max_depth(1),
            ))
            .build()
            .unwrap(),
    );
    let outer_llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("inner", json!({"task": "go"})),
        Reply::text("done"),
    ]));
    let outer = Agent::builder(outer_llm)
        .tool(Arc::new(
            AgentTool::new("inner", "An inner agent", inner).max_depth(1),
        ))
        .build()
        .unwrap();

    let r = outer.run("start").await.unwrap();
    assert!(r.is_completed());
    // the inner agent was allowed (depth 0), its own delegation was refused (depth 1) with an explanation
    let prompts = inner_llm.prompts();
    let told = prompts[1]
        .history
        .iter()
        .find(|m| m.tool_call_id.is_some())
        .unwrap()
        .content
        .clone();
    assert!(told.contains("levels deep"), "{told}");
    assert_eq!(leaf_llm.calls(), 0, "the refused agent never ran");
}

#[tokio::test]
async fn the_worker_inherits_the_callers_identity_and_cancellation() {
    let seen = Arc::new(std::sync::Mutex::new(None));
    let s = seen.clone();
    let registry = ToolRegistry::new();
    registry
        .register(Arc::new(ruxiq_tools::FnTool::with_context(
            "whoami",
            "Reports the caller",
            move |ctx: ToolContext, _: ruxiq_tools::NoArgs| {
                let s = s.clone();
                async move {
                    *s.lock().unwrap() = Some((
                        ctx.principal.subject.clone(),
                        ctx.metadata.get("agent_depth").cloned(),
                    ));
                    Ok::<_, ToolError>("done")
                }
            },
        )))
        .unwrap();
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("whoami", json!({})),
        Reply::text("ok"),
    ]));
    let worker = Arc::new(Agent::builder(llm).registry(registry).build().unwrap());
    let tool = AgentTool::new("worker", "Does work", worker);
    let ctx = ToolContext::default().with_principal(Principal::superuser().subject("alice"));
    let out = tool.call(&ctx, json!({"task": "go"})).await.unwrap();
    assert_eq!(out.to_model_text(), "ok");
    assert_eq!(
        *seen.lock().unwrap(),
        Some((Some("alice".to_string()), Some(json!(1))))
    );

    // cancelling the caller stops the worker
    let (_, slow) = scripted(vec![]);
    let cancelled_ctx = ToolContext::default();
    cancelled_ctx.cancel.cancel();
    let err = AgentTool::new("w", "d", slow)
        .call(&cancelled_ctx, json!({"task": "x"}))
        .await
        .unwrap_err();
    assert!(matches!(err, ToolError::Cancelled), "{err:?}");
    assert!(
        AgentTool::new("w", "d", scripted(vec![]).1)
            .call(&ToolContext::default(), json!({}))
            .await
            .is_err()
    );
}

#[tokio::test]
async fn a_pipeline_passes_each_output_forward_and_stops_on_failure() {
    let (_, draft) = scripted(vec![Reply::text("rough draft")]);
    let (edit_llm, edit) = scripted(vec![Reply::text("polished draft")]);
    let r = pipeline(&[draft, edit], "write a blurb", RunOptions::default())
        .await
        .unwrap();
    assert_eq!(r.outputs, vec!["rough draft", "polished draft"]);
    let seen = &edit_llm.prompts()[0].history[0].content;
    assert!(
        seen.contains("write a blurb") && seen.contains("rough draft"),
        "{seen}"
    );

    let (_, ok) = scripted(vec![Reply::text("a")]);
    let (_, broken) = scripted(vec![]);
    let (_, never) = scripted(vec![Reply::text("c")]);
    let err = pipeline(&[ok, broken, never.clone()], "t", RunOptions::default())
        .await
        .unwrap_err();
    assert!(matches!(err, MultiError::Unfinished { .. }), "{err}");
    assert!(pipeline(&[], "t", RunOptions::default()).await.is_err());
}

#[tokio::test]
async fn mixture_and_council_combine_parallel_answers_and_tolerate_failures() {
    let (_, a) = named("a", vec![Reply::text("answer A")]);
    let (_, b) = named("b", vec![Reply::text("answer B")]);
    let (_, down) = named("down", vec![]);
    let (agg_llm, aggregator) = scripted(vec![Reply::text("merged")]);
    let r = mixture_of_agents(
        &[a.clone(), b.clone(), down.clone()],
        &aggregator,
        "question?",
        2,
        RunOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(r.output, "merged");
    assert_eq!(r.answers.len(), 2);
    assert_eq!(r.failures.len(), 1);
    assert_eq!(r.failures[0].0, "down");
    let prompt = &agg_llm.prompts()[0].history[0].content;
    assert!(
        prompt.contains("answer A") && prompt.contains("answer B") && prompt.contains("question?")
    );

    // too few answers
    let (_, chair) = scripted(vec![Reply::text("x")]);
    assert!(matches!(
        mixture_of_agents(&[a, down], &chair, "q", 2, RunOptions::default()).await,
        Err(MultiError::NoAnswers)
    ));

    let (_, m1) = named("m1", vec![Reply::text("yes")]);
    let (_, m2) = named("m2", vec![Reply::text("yes")]);
    let (chair_llm, chair) = scripted(vec![Reply::text("Decision: yes")]);
    let r = council(&[m1, m2], &chair, "ship it?", 1, RunOptions::default())
        .await
        .unwrap();
    assert_eq!(r.output, "Decision: yes");
    assert!(
        chair_llm.prompts()[0].history[0]
            .content
            .contains("majority")
            || chair_llm.prompts()[0].history[0]
                .content
                .contains("most members")
    );
}

#[tokio::test]
async fn debaters_answer_each_other_and_a_judge_rules() {
    let (pro_llm, pro) = named(
        "pro",
        vec![
            Reply::text("tabs are accessible"),
            Reply::text("accessibility wins"),
        ],
    );
    let (con_llm, con) = named(
        "con",
        vec![
            Reply::text("spaces are consistent"),
            Reply::text("consistency wins"),
        ],
    );
    let (judge_llm, judge) = scripted(vec![Reply::text("Tabs win.")]);
    let r = debate(
        &[pro, con],
        &judge,
        "tabs vs spaces",
        2,
        RunOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(r.transcript.len(), 4);
    assert_eq!(
        r.transcript[0],
        ("pro".to_string(), "tabs are accessible".to_string())
    );
    assert_eq!(r.ruling, "Tabs win.");
    // the second speaker sees the first speaker's argument; the first sees the whole earlier exchange in round 2
    assert!(
        con_llm.prompts()[0].history[0]
            .content
            .contains("tabs are accessible")
    );
    assert!(
        pro_llm.prompts()[1].history[0]
            .content
            .contains("spaces are consistent")
    );
    assert!(
        judge_llm.prompts()[0].history[0]
            .content
            .contains("consistency wins")
    );
    assert!(
        debate(&[], &judge, "t", 1, RunOptions::default())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn a_swarm_hands_the_request_to_the_right_specialist() {
    let triage = Agent::builder(Arc::new(ScriptedLlm::new(vec![
        Reply::call(
            "transfer_to_billing",
            json!({"context": "customer wants a refund for order 7"}),
        ),
        Reply::text("(ignored: the model kept talking after transferring)"),
    ])))
    .system_prompt("You triage requests.");
    let billing_llm = Arc::new(ScriptedLlm::new(vec![Reply::text(
        "Refund for order 7 issued.",
    )]));
    let billing = Agent::builder(billing_llm.clone());
    let swarm = Swarm::new(vec![
        Member::new("triage", "Routes requests", triage),
        Member::new("billing", "Handles refunds and invoices", billing),
    ])
    .unwrap();
    let r = swarm
        .run("Refund my order 7", RunOptions::default())
        .await
        .unwrap();
    assert_eq!(r.path, vec!["triage", "billing"]);
    assert_eq!(r.report.text(), Some("Refund for order 7 issued."));
    let handed = &billing_llm.prompts()[0].history[0].content;
    assert!(
        handed.contains("Refund my order 7")
            && handed.contains("Handed over by triage")
            && handed.contains("order 7"),
        "{handed}"
    );
}

#[tokio::test]
async fn swarms_stop_ping_pong() {
    let a = Agent::builder(Arc::new(ScriptedLlm::new(
        (0..10)
            .map(|_| Reply::call("transfer_to_b", json!({"context": "x"})))
            .collect(),
    )));
    let b = Agent::builder(Arc::new(ScriptedLlm::new(
        (0..10)
            .map(|_| Reply::call("transfer_to_a", json!({"context": "y"})))
            .collect(),
    )));
    let swarm = Swarm::new(vec![Member::new("a", "A", a), Member::new("b", "B", b)])
        .unwrap()
        .max_handoffs(3);
    let err = swarm.run("go", RunOptions::default()).await.unwrap_err();
    assert!(err.to_string().contains("hand-offs"), "{err}");
    assert!(Swarm::new(vec![]).is_err());
}

#[tokio::test]
async fn agents_share_state_through_the_blackboard_and_the_bus() {
    let (bus, board) = (EventBus::new(), Blackboard::new());
    let tools = collaboration_tools("planner", bus.clone(), board.clone());
    let reg = ToolRegistry::new();
    reg.register_all(tools).unwrap();
    let ctx = ToolContext::default();

    reg.execute(
        "board_write",
        json!({"key": "plan", "value": ["a", "b"]}),
        &ctx,
    )
    .await
    .unwrap();
    let got = reg
        .execute("board_read", json!({"key": "plan"}), &ctx)
        .await
        .unwrap();
    assert!(
        got.text.contains("\"version\":1") && got.text.contains("planner"),
        "{}",
        got.text
    );
    // a stale write is refused instead of overwriting
    board
        .set("plan", json!("changed by someone else"), "other", None)
        .unwrap();
    let err = reg
        .execute(
            "board_write",
            json!({"key": "plan", "value": 1, "expected_version": 1}),
            &ctx,
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("changed"), "{err}");
    assert!(
        reg.execute("board_read", json!({"key": "nothing"}), &ctx)
            .await
            .is_err()
    );
    assert_eq!(
        reg.execute("board_keys", json!({}), &ctx)
            .await
            .unwrap()
            .text,
        "[\"plan\"]"
    );

    reg.execute(
        "send_message",
        json!({"topic": "updates", "message": {"done": 1}}),
        &ctx,
    )
    .await
    .unwrap();
    reg.execute(
        "send_message",
        json!({"topic": "updates", "message": {"done": 2}}),
        &ctx,
    )
    .await
    .unwrap();
    let all: Vec<Message> = serde_json::from_str(
        &reg.execute("read_messages", json!({"topic": "updates"}), &ctx)
            .await
            .unwrap()
            .text,
    )
    .unwrap();
    assert_eq!(all.len(), 2);
    let newer: Vec<Message> = serde_json::from_str(
        &reg.execute(
            "read_messages",
            json!({"topic": "updates", "after_seq": all[0].seq}),
            &ctx,
        )
        .await
        .unwrap()
        .text,
    )
    .unwrap();
    assert_eq!(newer.len(), 1);
    assert_eq!(newer[0].payload, json!({"done": 2}));
    assert_eq!(newer[0].from, "planner");
}

#[tokio::test]
async fn subscribers_get_messages_live_and_direct_messages_are_addressed() {
    let bus = EventBus::new().history(2);
    let mut rx = bus.subscribe("news");
    bus.publish("news", "a", json!(1));
    assert_eq!(rx.recv().await.unwrap().payload, json!(1));
    for i in 2..=4 {
        bus.publish("news", "a", json!(i));
    }
    assert_eq!(
        bus.read("news", 0, 10).len(),
        2,
        "history keeps the last two"
    );
    bus.send_to("alice", "bob", json!("hi bob"));
    assert_eq!(bus.read("to:bob", 0, 10)[0].payload, json!("hi bob"));
    assert!(bus.read("to:alice", 0, 10).is_empty());
}

#[tokio::test]
async fn the_registry_finds_agents_by_capability_and_exposes_them_as_tools() {
    let reg = AgentRegistry::new();
    let (_, a) = scripted(vec![Reply::text("sql result")]);
    let (_, b) = scripted(vec![]);
    reg.register("dba", "Answers database questions", ["sql", "postgres"], a);
    reg.register("writer", "Writes docs", ["docs"], b);
    assert_eq!(reg.with_capability("SQL").len(), 1);
    assert_eq!(reg.with_capability("SQL")[0].name, "dba");
    assert_eq!(reg.cards().len(), 2);
    let tool = reg.as_tool("dba").unwrap();
    assert_eq!(
        tool.call(&ToolContext::default(), json!({"task": "q"}))
            .await
            .unwrap()
            .to_model_text(),
        "sql result"
    );
    assert!(reg.as_tool("ghost").is_none());
    assert!(reg.remove("writer") && reg.get("writer").is_none());
}

#[tokio::test(start_paused = true)]
async fn run_control_still_stops_supervised_work() {
    let (_, worker) = scripted(vec![Reply::text("w")]);
    let sup_llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("w", json!({"task": "t"})),
        Reply::text("done"),
    ]));
    let sup = supervise(
        Agent::builder(sup_llm),
        &[Worker::new("w", "worker", worker)],
    )
    .build()
    .unwrap();
    let control = RunControl::new();
    control.cancel();
    let r = sup
        .run_with("go", RunOptions::new().control(control))
        .await
        .unwrap();
    assert_eq!(r.status, RunStatus::Cancelled);
    let _ = Duration::ZERO;
}

#[tokio::test]
async fn a_delegates_spending_counts_against_the_callers_budget_and_links_back() {
    // the worker spends 5 000 tokens per answer
    let worker_llm = Arc::new(ScriptedLlm::new(vec![
        Reply::text("researched").with_usage(4_000, 1_000),
        Reply::text("researched again").with_usage(4_000, 1_000),
    ]));
    let worker = Arc::new(
        Agent::builder(worker_llm.clone())
            .name("researcher")
            .build()
            .unwrap(),
    );
    // the supervisor would keep delegating; its own calls are cheap, its budget is 6 000 tokens
    let boss_llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("research", json!({"task": "first"})).with_usage(100, 10),
        Reply::call("research", json!({"task": "second"})).with_usage(100, 10),
        Reply::call("research", json!({"task": "third"})).with_usage(100, 10),
        Reply::text("done").with_usage(100, 10),
    ]));
    let boss = Agent::builder(boss_llm.clone())
        .tool(Arc::new(AgentTool::new("research", "Researches.", worker)))
        .max_total_tokens(6_000)
        .build()
        .unwrap();
    let r = boss.run("write the article").await.unwrap();
    assert_eq!(
        r.usage.total_tokens,
        3 * 110 - 110 + 2 * 5_000,
        "both delegations are counted: {:?}",
        r.usage
    );
    assert!(
        matches!(
            r.status,
            RunStatus::LimitReached {
                limit: ruxiq_agent::Limit::Tokens
            }
        ),
        "{:?}",
        r.status
    );
    assert_eq!(
        boss_llm.calls(),
        2,
        "no third model call once the delegated spending used the budget"
    );
    assert_eq!(worker_llm.calls(), 2);

    // the delegated run knows who asked: its tools see `parent_run_id`
    struct WhoAsked(
        std::sync::Mutex<Option<serde_json::Value>>,
        ruxiq_tools::ToolSpec,
    );
    #[async_trait::async_trait]
    impl Tool for WhoAsked {
        fn spec(&self) -> &ruxiq_tools::ToolSpec {
            &self.1
        }
        async fn call(
            &self,
            ctx: &ToolContext,
            _: serde_json::Value,
        ) -> std::result::Result<ruxiq_tools::ToolOutput, ToolError> {
            *self.0.lock().unwrap() = ctx.metadata.get("parent_run_id").cloned();
            Ok(ruxiq_tools::ToolOutput::text("noted"))
        }
    }
    let who = Arc::new(WhoAsked(
        std::sync::Mutex::new(None),
        ruxiq_tools::ToolSpec::new("who_asked", "Notes the caller.", json!({"type": "object"})),
    ));
    let inner = Arc::new(
        Agent::builder(Arc::new(ScriptedLlm::new(vec![
            Reply::call("who_asked", json!({})),
            Reply::text("ok"),
        ])))
        .tool(who.clone())
        .build()
        .unwrap(),
    );
    let outer = Agent::builder(Arc::new(ScriptedLlm::new(vec![
        Reply::call("delegate", json!({"task": "go"})),
        Reply::text("done"),
    ])))
    .tool(Arc::new(AgentTool::new("delegate", "Delegates.", inner)))
    .build()
    .unwrap();
    let r = outer.run("go").await.unwrap();
    assert_eq!(*who.0.lock().unwrap(), Some(json!(r.run_id)));
}

#[tokio::test]
async fn panels_report_who_ran_and_what_it_cost_failed_members_included() {
    let member = |name: &str, replies: Vec<Reply>| {
        Arc::new(
            Agent::builder(Arc::new(ScriptedLlm::new(replies)))
                .name(name)
                .configure(|c| c.model_retries = 0)
                .build()
                .unwrap(),
        )
    };
    let members = vec![
        member("ana", vec![Reply::text("yes").with_usage(100, 10)]),
        member("ben", vec![Reply::text("yes").with_usage(100, 10)]),
        // spends tokens, then its model gives out
        member(
            "cy",
            vec![Reply::call("missing_tool", json!({})).with_usage(500, 50)],
        ),
    ];
    let chair = member(
        "chair",
        vec![Reply::text("Majority: yes; cy failed.").with_usage(200, 20)],
    );
    let r = council(&members, &chair, "Ship it?", 2, RunOptions::default())
        .await
        .unwrap();
    assert_eq!(r.answers.len(), 2);
    assert_eq!(r.failures.len(), 1);
    assert_eq!(
        r.usage.total_tokens,
        110 + 110 + 550 + 220,
        "the failed member's spending is counted"
    );
    let mut who: Vec<_> = r.runs.iter().map(|(n, _)| n.as_str()).collect();
    who.sort();
    assert_eq!(who, ["ana", "ben", "chair", "cy"]);
    assert!(r.runs.iter().all(|(_, id)| !id.is_empty()));

    let stages = vec![
        member("writer", vec![Reply::text("draft").with_usage(10, 1)]),
        member("editor", vec![Reply::text("final").with_usage(20, 2)]),
    ];
    let p = pipeline(&stages, "write", RunOptions::default())
        .await
        .unwrap();
    assert_eq!(p.usage.total_tokens, 33);
    assert_eq!(
        p.runs.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
        ["writer", "editor"]
    );
}

#[tokio::test]
async fn a_stale_version_never_matches_after_a_key_is_removed_and_written_again() {
    let board = Blackboard::new();
    let v1 = board.set("plan", json!("draft"), "planner", None).unwrap();
    assert_eq!(v1, 1);
    // the editor read version 1 and goes quiet; meanwhile the plan is deleted and rewritten
    assert!(board.remove("plan"));
    let fresh = board
        .set("plan", json!("new plan"), "planner", Some(0))
        .unwrap();
    assert_ne!(fresh, v1);
    // the editor's stale write is refused instead of clobbering the new plan
    let err = board
        .set("plan", json!("edited draft"), "editor", Some(v1))
        .unwrap_err();
    assert_eq!(err.found, fresh);
    assert_eq!(board.get("plan").unwrap().value, json!("new plan"));

    // concurrent guarded writers: exactly one wins per version
    let board = Blackboard::new();
    let base = board.set("count", json!(0), "seed", None).unwrap();
    let wins: usize = futures_util::future::join_all((0..16).map(|i| {
        let b = board.clone();
        async move {
            b.set("count", json!(i), &format!("w{i}"), Some(base))
                .is_ok() as usize
        }
    }))
    .await
    .into_iter()
    .sum();
    assert_eq!(wins, 1);
}

#[tokio::test]
async fn a_member_stops_as_soon_as_it_hands_over() {
    let desk_llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("transfer_to_billing", json!({"context": "refund"})),
        Reply::text("this reply must never be requested"),
    ]));
    let swarm = Swarm::new(vec![
        Member::new("desk", "Front desk", Agent::builder(desk_llm.clone())),
        Member::new(
            "billing",
            "Billing",
            Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("Refunded.")]))),
        ),
    ])
    .unwrap();
    let r = swarm
        .run("refund please", RunOptions::default())
        .await
        .unwrap();
    assert_eq!(r.report.text(), Some("Refunded."));
    assert_eq!(desk_llm.calls(), 1, "no model call after the handoff");
}
