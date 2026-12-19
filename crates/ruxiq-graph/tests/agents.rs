//! Agents, models and tools as nodes, and the prebuilt graphs.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures_util::StreamExt;
use ruxiq_agent::{Agent, ApprovalPolicy};
use ruxiq_graph::prebuilt::{ChatState, Supervisor, Swarm, react_agent};
use ruxiq_graph::*;
use ruxiq_models::prompt::Role;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, Principal, Risk, ToolContext, ToolRegistry};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Deserialize, JsonSchema)]
struct Args {
    x: i64,
}

/// `double` is safe, `delete` needs approval; `calls` counts both.
fn tools(calls: &Arc<AtomicUsize>) -> ToolRegistry {
    let r = ToolRegistry::new();
    let (a, b) = (calls.clone(), calls.clone());
    r.register(Arc::new(FnTool::new(
        "double",
        "Doubles x",
        move |i: Args| {
            a.fetch_add(1, Ordering::SeqCst);
            async move { Ok(i.x * 2) }
        },
    )))
    .unwrap();
    r.register(Arc::new(
        FnTool::with_context("delete", "Deletes x", move |c: ToolContext, i: Args| {
            b.fetch_add(1, Ordering::SeqCst);
            let who = c.principal.subject.unwrap_or_default();
            async move { Ok(format!("{who} deleted {}", i.x)) }
        })
        .risk(Risk::Dangerous),
    ))
    .unwrap();
    r
}

fn agent(llm: &Arc<ScriptedLlm>, name: &str) -> Arc<Agent> {
    Arc::new(Agent::builder(llm.clone()).name(name).build().unwrap())
}

fn memory() -> Arc<InMemoryCheckpoints> {
    Arc::new(InMemoryCheckpoints::new())
}

fn llm(replies: Vec<Reply>) -> Arc<ScriptedLlm> {
    Arc::new(ScriptedLlm::new(replies))
}

// ------------------------------------------------------------------ react

#[tokio::test]
async fn the_react_graph_calls_tools_until_it_has_an_answer() {
    let calls = Arc::new(AtomicUsize::new(0));
    let model = llm(vec![
        Reply::calls(vec![
            ("double", json!({"x": 2})),
            ("double", json!({"x": "no"})),
            ("ghost", json!({})),
        ]),
        Reply::call("double", json!({"x": 4})),
        Reply::text("It is 8."),
        Reply::text("You are welcome."),
    ]);
    let g = react_agent::<ChatState>(
        "helper",
        ModelNode::new(model.clone()).system_prompt("Be brief."),
        ToolsNode::new(tools(&calls)),
    )
    .checkpoints(memory())
    .compile()
    .unwrap();
    let cfg = RunConfig::thread("t");
    let run = g
        .invoke_with(ChatState::say("2 * 2 * 2?"), cfg.clone())
        .await
        .unwrap();
    assert_eq!(run.state.answer(), Some("It is 8."));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(run.steps, 5);
    let m = &run.state.messages;
    assert_eq!(m[2].content, "4");
    assert!(
        m[3].content.contains("Error") && m[4].content.contains("Error"),
        "failures go to the model"
    );
    let ids: Vec<_> = m
        .iter()
        .flat_map(|m| &m.tool_calls)
        .map(|c| c.id.clone())
        .collect();
    assert_eq!(
        ids,
        ["call_0", "call_1", "call_2", "call_3"],
        "each call has its own id"
    );
    assert_eq!(m[6].tool_call_id.as_deref(), Some("call_3"));

    g.invoke_with(ChatState::say("thanks"), cfg).await.unwrap();
    let p = model.prompts();
    assert_eq!(p[0].tools.len(), 2);
    assert_eq!(p[0].prompt_config.system_prompt, "Be brief.");
    assert_eq!(p[3].messages().len(), 9, "the thread remembers");
}

#[tokio::test]
async fn dangerous_tools_wait_for_approval_and_run_once() {
    for (answer, expected, ran) in [
        (json!(true), "bob deleted 1", 2),
        (
            json!({"decision": "deny", "reason": "keep it"}),
            "Error: this call was refused: keep it",
            1,
        ),
        (
            json!([{"call_id": "call_1", "decision": "approve_with", "arguments": {"x": 5}}]),
            "bob deleted 5",
            2,
        ),
    ] {
        let calls = Arc::new(AtomicUsize::new(0));
        let model = llm(vec![
            Reply::calls(vec![
                ("double", json!({"x": 1})),
                ("delete", json!({"x": 1})),
            ]),
            Reply::text("done"),
        ]);
        let g = react_agent::<ChatState>("g", ModelNode::new(model), ToolsNode::new(tools(&calls)))
            .checkpoints(memory())
            .compile()
            .unwrap();
        let cfg = RunConfig::thread("t").principal(Principal::anonymous().subject("bob"));
        let run = g
            .invoke_with(ChatState::say("go"), cfg.clone())
            .await
            .unwrap();
        let ask = &run.interrupts[0].payload;
        assert_eq!(
            (&ask["kind"], &ask["requests"][0]["tool"]),
            (&json!("approval"), &json!("delete"))
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "nothing runs before the answer"
        );
        let run = g.resume("maybe", cfg.clone()).await.unwrap();
        assert!(
            run.interrupts[0].rejected.is_some(),
            "an unclear answer approves nothing"
        );
        let run = g.resume(answer, cfg).await.unwrap();
        assert_eq!(run.state.messages[3].content, expected);
        assert_eq!(calls.load(Ordering::SeqCst), ran);
        assert_eq!(run.state.answer(), Some("done"));
    }
}

#[tokio::test]
async fn model_tokens_are_streamed() {
    let model = llm(vec![Reply::text("one two three").with_reasoning("hm hm")]);
    let g = react_agent::<ChatState>(
        "g",
        ModelNode::new(model),
        ToolsNode::new(ToolRegistry::new()).approval_policy(ApprovalPolicy::allow_all()),
    )
    .compile()
    .unwrap();
    let mut s = g.stream(
        ChatState::say("count"),
        RunConfig::new().modes([StreamMode::Messages]),
    );
    let (mut text, mut thought) = (vec![], String::new());
    while let Some(e) = s.next().await {
        match e.data {
            EventData::Message { node, delta } => {
                assert_eq!(node, "model");
                text.push(delta);
            }
            EventData::Reasoning { delta, .. } => thought += &delta,
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(
        (text.len(), text.concat().as_str(), thought.as_str()),
        (3, "one two three", "hm hm")
    );
    let run = s.finish().await.unwrap();
    assert_eq!(
        run.state.answer(),
        Some("one two three"),
        "streamed and whole replies are the same"
    );
}

// ------------------------------------------------------------------ agent nodes

#[derive(Debug, Clone, Default, Serialize, Deserialize, GraphState)]
struct Doc {
    topic: String,
    draft: String,
    #[graph(messages)]
    #[reducer(append)]
    messages: Vec<Message>,
}

#[tokio::test]
async fn agents_read_from_and_write_to_the_state() {
    let model = llm(vec![Reply::text("All about Rust")]);
    let streaming = Agent::builder(model.clone())
        .name("writer")
        .stream(true)
        .build()
        .unwrap();
    let g = StateGraph::<Doc>::new("g")
        .add_node(
            "write",
            AgentNode::new(
                Arc::new(streaming),
                |s: &Doc, _| Ok(format!("Write about {}", s.topic)),
                |_, r| Ok(Doc::update().draft(r.output.unwrap_or_default())),
            ),
        )
        .edge(START, "write")
        .compile()
        .unwrap();
    let mut s = g.stream(
        Doc::update().topic("Rust"),
        RunConfig::new().modes([StreamMode::Messages, StreamMode::Debug]),
    );
    let mut text = vec![];
    let mut agent_events = 0;
    while let Some(e) = s.next().await {
        match e.data {
            EventData::Message { delta, .. } => text.push(delta),
            EventData::Agent { .. } => agent_events += 1,
            _ => {}
        }
    }
    assert_eq!(text, ["All ", "about ", "Rust"]);
    assert!(agent_events > 3);
    assert_eq!(s.finish().await.unwrap().state.draft, "All about Rust");
    assert_eq!(model.prompts()[0].messages()[0].content, "Write about Rust");
}

#[tokio::test]
async fn chat_agents_take_turns_on_one_conversation() {
    let (a, b) = (
        llm(vec![Reply::text("a draft"), Reply::text("draft 2")]),
        llm(vec![Reply::text("looks good"), Reply::text("better")]),
    );
    let g = StateGraph::<Doc>::new("g")
        .add_node("writer", AgentNode::chat(agent(&a, "writer")))
        .add_node("editor", AgentNode::chat(agent(&b, "editor")))
        .edge(START, "writer")
        .edge("writer", "editor")
        .checkpoints(memory())
        .compile()
        .unwrap();
    let cfg = RunConfig::thread("t");
    for text in ["write", "again"] {
        g.invoke_with(
            Doc::update().messages(vec![Message::user(text)]),
            cfg.clone(),
        )
        .await
        .unwrap();
    }
    let s = g.state(&cfg).await.unwrap().unwrap().state;
    let all: Vec<_> = s
        .messages
        .iter()
        .map(|m| (m.role, m.content.as_str()))
        .collect();
    use Role::{Assistant as A, User as U};
    assert_eq!(
        all,
        [
            (U, "write"),
            (A, "a draft"),
            (A, "looks good"),
            (U, "again"),
            (A, "draft 2"),
            (A, "better")
        ]
    );
    let last = b.prompts()[1].messages();
    assert_eq!(
        (last.len(), last[4].role),
        (5, U),
        "an agent answers the one before it"
    );
}

#[tokio::test]
async fn an_agents_approval_requests_interrupt_the_graph() {
    let calls = Arc::new(AtomicUsize::new(0));
    let model = llm(vec![
        Reply::call("delete", json!({"x": 1})),
        Reply::call("delete", json!({"x": 2})),
        Reply::text("both gone"),
    ]);
    let store = memory();
    let build = || {
        let a = Agent::builder(model.clone())
            .registry(tools(&calls))
            .name("janitor")
            .build()
            .unwrap();
        StateGraph::<Doc>::new("g")
            .add_node("clean", AgentNode::chat(Arc::new(a)))
            .edge(START, "clean")
            .checkpoints(store.clone())
            .compile()
            .unwrap()
    };
    let cfg = RunConfig::thread("t").principal(Principal::anonymous().subject("eve"));
    let run = build()
        .invoke_with(
            Doc::update().messages(vec![Message::user("clean up")]),
            cfg.clone(),
        )
        .await
        .unwrap();
    assert_eq!(run.interrupts[0].payload["agent"], "janitor");
    assert_eq!(
        run.interrupts[0].payload["requests"][0]["arguments"],
        json!({"x": 1})
    );
    let run = build()
        .resume(json!({"nonsense": 1}), cfg.clone())
        .await
        .unwrap();
    assert!(run.interrupts[0].rejected.is_some());
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let run = build().resume(true, cfg.clone()).await.unwrap();
    assert_eq!(
        run.interrupts[0].payload["requests"][0]["arguments"],
        json!({"x": 2}),
        "a second approval in the same turn"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let run = build().resume(false, cfg).await.unwrap();
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "the denied call did not run"
    );
    assert_eq!(model.calls(), 3, "no model call was repeated");
    let contents: Vec<_> = run
        .state
        .messages
        .iter()
        .map(|m| m.content.as_str())
        .collect();
    assert_eq!(contents[0], "clean up");
    assert_eq!(contents[2], "eve deleted 1");
    assert_eq!(contents.last(), Some(&"both gone"));
    assert_eq!(contents.len(), 6);
}

#[tokio::test]
async fn a_failing_agent_fails_its_node() {
    let g = StateGraph::<Doc>::new("g")
        .add_node("a", AgentNode::chat(agent(&llm(vec![]), "a")))
        .edge(START, "a")
        .compile()
        .unwrap();
    let e = g
        .invoke(Doc::update().messages(vec![Message::user("x")]))
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("`a`") && e.contains("ran out of replies"), "{e}");
    let e = g.invoke(Doc::update()).await.unwrap_err().to_string();
    assert!(e.contains("conversation is empty"), "{e}");
}

#[tokio::test]
async fn one_tool_can_be_a_node() {
    let calls = Arc::new(AtomicUsize::new(0));
    let g = StateGraph::<Doc>::new("g")
        .add_node(
            "double",
            ToolNode::new(
                tools(&calls),
                "double",
                |s: &Doc, _| Ok(json!({"x": s.topic.parse::<i64>()?})),
                |_, v| Ok(Doc::update().draft(v.to_string())),
            ),
        )
        .edge(START, "double")
        .compile()
        .unwrap();
    assert_eq!(
        g.invoke(Doc::update().topic("21"))
            .await
            .unwrap()
            .state
            .draft,
        "42"
    );
    assert!(g.invoke(Doc::update().topic("x")).await.is_err());
}

// ------------------------------------------------------------------ teams

#[tokio::test]
async fn a_supervisor_delegates_at_the_same_time_and_answers_itself() {
    let boss = llm(vec![
        Reply::calls(vec![
            ("transfer_to_math", json!({"context": "add 1 and 1"})),
            ("transfer_to_poet", json!({"context": "a line on sums"})),
        ]),
        Reply::text("2, and a poem."),
    ]);
    let (math, poet) = (llm(vec![Reply::text("2")]), llm(vec![Reply::text("O sum")]));
    let g = Supervisor::new(
        "team",
        Agent::builder(boss.clone()).system_prompt("You lead."),
    )
    .worker("math", "does sums", agent(&math, "math"))
    .worker("poet", "writes poems", agent(&poet, "poet"))
    .graph()
    .unwrap()
    .checkpoints(memory())
    .compile()
    .unwrap();
    let run = g
        .invoke_with(ChatState::say("sum and poem"), RunConfig::thread("t"))
        .await
        .unwrap();
    assert_eq!(run.state.answer(), Some("2, and a poem."));
    assert_eq!(run.steps, 3, "both workers in one step");
    assert_eq!(
        math.prompts()[0].messages().len(),
        1,
        "a worker sees its task only"
    );
    assert_eq!(math.prompts()[0].messages()[0].content, "add 1 and 1");
    assert_eq!(boss.calls(), 2, "the supervisor stops when it hands over");
    let p = boss.prompts()[1].messages();
    let tail: Vec<_> = p[p.len() - 2..]
        .iter()
        .map(|m| m.content.as_str())
        .collect();
    assert_eq!(tail, ["[math] 2", "[poet] O sum"]);
    assert!(g.mermaid().contains("-.->"));
}

#[tokio::test]
async fn swarm_members_hand_over_and_keep_the_conversation() {
    let front = llm(vec![Reply::call(
        "transfer_to_billing",
        json!({"context": "wants a refund"}),
    )]);
    let billing = llm(vec![Reply::text("Refunded."), Reply::text("Any time.")]);
    let g = Swarm::new("desk")
        .member("front", "greets", Agent::builder(front.clone()))
        .member(
            "billing",
            "handles refunds",
            Agent::builder(billing.clone()),
        )
        .graph()
        .unwrap()
        .checkpoints(memory())
        .compile()
        .unwrap();
    let cfg = RunConfig::thread("t");
    let run = g
        .invoke_with(ChatState::say("money back"), cfg.clone())
        .await
        .unwrap();
    assert_eq!(run.state.answer(), Some("Refunded."));
    assert_eq!(run.state.active.as_deref(), Some("billing"));
    let seen = &billing.prompts()[0].messages()[0].content;
    assert!(
        seen.contains("money back") && seen.contains("Handed over by front: wants a refund"),
        "{seen}"
    );
    let run = g.invoke_with(ChatState::say("thanks"), cfg).await.unwrap();
    assert_eq!(run.state.answer(), Some("Any time."));
    assert_eq!(front.calls(), 1, "billing kept the conversation");
    assert_eq!(run.state.messages.len(), 4);
}

#[tokio::test]
async fn teams_are_checked_when_built() {
    let b = || Agent::builder(llm(vec![]));
    assert!(Supervisor::new("t", b()).graph().is_err());
    assert!(Swarm::new("t").graph().is_err());
    let Err(e) = Supervisor::new("t", b())
        .worker("has space", "x", agent(&llm(vec![]), "x"))
        .graph()
    else {
        panic!("built")
    };
    assert!(e.to_string().contains("has space"));
    assert!(
        Supervisor::new("t", b())
            .worker("w", "x", agent(&llm(vec![]), "w"))
            .worker("w", "x", agent(&llm(vec![]), "w"))
            .graph()
            .is_err(),
        "two workers with one name"
    );
}

#[cfg(feature = "memory")]
#[tokio::test]
async fn nodes_reach_long_term_memory_as_the_caller() {
    use ruxiq_memory::{InMemoryStore, MemoryManager, NewMemory, RecallQuery, Scope};
    let manager = Arc::new(MemoryManager::new(Arc::new(InMemoryStore::default())));
    let g = StateGraph::<Doc>::new("g")
        .node("learn", |s: Doc, ctx: NodeCtx| async move {
            let (m, who) = (ctx.memory().ok_or("no memory")?, ctx.memory_caller());
            let known = m.recall(&who, RecallQuery::new("favourite colour")).await?;
            if known.is_empty() {
                let user = ctx
                    .principal()
                    .and_then(|p| p.subject.clone())
                    .ok_or("who?")?;
                m.remember(&who, NewMemory::new(Scope::User(user), s.topic))
                    .await?;
            }
            let text = known.first().map(|k| k.memory.text.clone());
            Ok(Doc::update().draft(text.unwrap_or_default()))
        })
        .edge(START, "learn")
        .memory(manager)
        .checkpoints(memory())
        .compile()
        .unwrap();
    let cfg = |t: &str, u: &str| {
        RunConfig::thread(t).principal(Principal::anonymous().tenant("acme").subject(u))
    };
    let topic = || Doc::update().topic("favourite colour is green");
    g.invoke_with(topic(), cfg("1", "ann")).await.unwrap();
    let run = g.invoke_with(topic(), cfg("2", "ann")).await.unwrap();
    assert!(
        run.state.draft.contains("green"),
        "another thread of the same user"
    );
    let run = g.invoke_with(topic(), cfg("1", "bob")).await.unwrap();
    assert_eq!(run.state.draft, "", "not another user");
}
