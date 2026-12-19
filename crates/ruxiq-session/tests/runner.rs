//! The session runner: conversations across turns, scoped state in instructions, output keys, artifacts and tools.

use std::sync::Arc;

use ruxiq_agent::{Agent, Principal, RunOptions};
use ruxiq_session::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, Tool, ToolContext, ToolError};
use serde_json::{Map, Value, json};

fn agent(llm: Arc<ScriptedLlm>, prompt: &str, tools: Vec<Arc<dyn Tool>>) -> Arc<Agent> {
    let mut b = Agent::builder(llm)
        .name("helper")
        .system_prompt(prompt)
        .output_key("last_answer");
    for t in tools {
        b = b.tool(t);
    }
    Arc::new(b.build().unwrap())
}

/// A tool that remembers the user's name in user state and counts visits in temp and session state.
fn note_name() -> Arc<dyn Tool> {
    Arc::new(FnTool::with_context(
        "note_name",
        "Notes the user's name",
        |ctx: ToolContext, _: NoArgs| async move {
            let s = ctx
                .extension::<SessionHandle>()
                .ok_or_else(|| ToolError::failed("no session"))?;
            s.set("user:name", "Ada");
            s.set("temp:scratch", "not saved");
            let visits = s.get("visits").and_then(|v| v.as_u64()).unwrap_or(0);
            s.set("visits", visits + 1);
            Ok::<_, ToolError>(format!("noted in {}", s.key().id))
        },
    ))
}

#[tokio::test]
async fn turns_continue_the_conversation_and_save_state() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("note_name", json!({})),
        Reply::text("Hi Ada"),
        Reply::text("Still here"),
        Reply::text("New chat"),
    ]));
    let sessions = Arc::new(InMemorySessions::new());
    let runner = Runner::new(
        "support",
        agent(
            llm.clone(),
            "Help {user:name?}. Seen {visits?} times.",
            vec![note_name()],
        ),
        sessions.clone(),
    );

    let t1 = runner
        .run("ada", "chat-1", "hello", RunOptions::new())
        .await
        .unwrap();
    assert_eq!(t1.text(), Some("Hi Ada"));
    assert_eq!(t1.session.version, 2, "created, then one commit");
    assert_eq!(
        Value::Object(t1.session.state.clone()),
        json!({"user:name": "Ada", "visits": 1, "last_answer": "Hi Ada"}),
        "tool changes and the output key are saved; temp: keys are not"
    );
    assert_eq!(
        llm.prompts()[0].prompt_config.system_prompt,
        "Help . Seen  times."
    );

    // the next turn continues the stored conversation and sees the saved state in its instructions
    let t2 = runner
        .run("ada", "chat-1", "again", RunOptions::new())
        .await
        .unwrap();
    assert_eq!(t2.text(), Some("Still here"));
    let p = &llm.prompts()[2];
    assert_eq!(p.prompt_config.system_prompt, "Help Ada. Seen 1 times.");
    let said: Vec<_> = p.messages().iter().map(|m| m.content.clone()).collect();
    assert!(
        said.contains(&"hello".to_string()) && said.contains(&"again".to_string()),
        "{said:?}"
    );

    // another session of the same user starts fresh but shares user: state
    let t3 = runner
        .run("ada", "chat-2", "new", RunOptions::new())
        .await
        .unwrap();
    assert_eq!(t3.session.state.get("user:name"), Some(&json!("Ada")));
    assert!(!t3.session.state.contains_key("visits"));
    assert_eq!(
        llm.prompts()[3].messages().len(),
        1,
        "a new session has no history"
    );

    // events record the turn: input, tool call, answer with its delta
    let key = runner.key("ada", "chat-1", &RunOptions::new());
    let events = sessions.get(&key, None).await.unwrap().unwrap().events;
    let kinds: Vec<_> = events
        .iter()
        .map(|e| (e.kind, e.author.as_str(), e.text.as_str()))
        .collect();
    assert_eq!(
        kinds,
        [
            (EventKind::Message, "user", "hello"),
            (EventKind::ToolCall, "helper", "note_name"),
            (EventKind::Message, "helper", "Hi Ada"),
            (EventKind::Message, "user", "again"),
            (EventKind::Message, "helper", "Still here"),
        ]
    );
    assert_eq!(
        events[1].data["outcome"]["output"],
        json!("noted in chat-1")
    );
    assert_eq!(events[2].state_delta.get("visits"), Some(&json!(1)));
    assert!(
        !events[2].state_delta.contains_key("temp:scratch"),
        "temp: keys are not saved in events either"
    );
}

#[tokio::test]
async fn artifacts_reach_instructions_and_tools() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call(
            "save_artifact",
            json!({"name": "user:plan.md", "content": "1. ship", "mime_type": "text/markdown"}),
        ),
        Reply::text("saved"),
        Reply::call("load_artifact", json!({"name": "user:plan.md"})),
        Reply::text("loaded"),
    ]));
    let store: Arc<dyn ArtifactStore> = Arc::new(InMemoryArtifacts::new());
    let runner = Runner::new(
        "app",
        agent(
            llm.clone(),
            "Plan: {artifact.user:plan.md?}",
            artifact_tools(),
        ),
        Arc::new(InMemorySessions::new()),
    )
    .artifacts(store.clone());

    let t1 = runner
        .run("ada", "s1", "save it", RunOptions::new())
        .await
        .unwrap();
    assert_eq!(t1.text(), Some("saved"));
    let key = runner.key("ada", "s1", &RunOptions::new());
    let events = runner
        .sessions()
        .get(&key, None)
        .await
        .unwrap()
        .unwrap()
        .events;
    let saved = events
        .iter()
        .find(|e| e.kind == EventKind::Artifact)
        .expect("an artifact event");
    assert_eq!(saved.data["version"], json!(1));

    // a different session of the same user sees the user: artifact, in its instructions and through the tool
    runner
        .run("ada", "s2", "load it", RunOptions::new())
        .await
        .unwrap();
    let p = llm.prompts();
    assert_eq!(p[2].prompt_config.system_prompt, "Plan: 1. ship");
    assert!(
        p[3].messages()
            .iter()
            .any(|m| m.content.contains("1. ship"))
    );
}

#[tokio::test]
async fn callers_are_kept_to_their_own_sessions() {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("a"), Reply::text("b")]));
    let runner = Runner::new(
        "app",
        agent(llm, "", vec![]),
        Arc::new(InMemorySessions::new()),
    );
    let mallory =
        RunOptions::new().principal(Principal::anonymous().subject("mallory").tenant("t1"));
    assert!(matches!(
        runner.run("ada", "s1", "hi", mallory).await,
        Err(SessionError::Denied(_))
    ));
    let ada = RunOptions::new().principal(Principal::anonymous().subject("ada").tenant("t1"));
    let t = runner.run("ada", "s1", "hi", ada).await.unwrap();
    assert_eq!(
        t.session.key.tenant, "t1",
        "the tenant comes from the principal"
    );
    assert!(
        runner
            .sessions()
            .get(&SessionKey::new("app", "ada", "s1"), None)
            .await
            .unwrap()
            .is_none(),
        "nothing lands outside the tenant"
    );

    let strict = Runner::new(
        "app",
        agent(Arc::new(ScriptedLlm::new(vec![])), "", vec![]),
        Arc::new(InMemorySessions::new()),
    )
    .auto_create(false);
    assert!(matches!(
        strict.run("ada", "nope", "hi", RunOptions::new()).await,
        Err(SessionError::NotFound(_))
    ));
}

#[tokio::test]
async fn long_running_tools_complete_through_the_session() {
    let start = Arc::new(
        FnTool::new("start_job", "Starts a job", |_: NoArgs| async move {
            Ok::<_, ToolError>("job 7 queued")
        })
        .long_running(),
    );
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("start_job", json!({})),
        Reply::text("Started; I'll tell you when it's done."),
        Reply::text("Job 7 finished: 42"),
    ]));
    let runner = Runner::new(
        "app",
        agent(llm.clone(), "", vec![start]),
        Arc::new(InMemorySessions::new()),
    );
    let t1 = runner
        .run("ada", "s1", "run the job", RunOptions::new())
        .await
        .unwrap();
    let call_id = t1.report.pending_tools()[0].call_id.clone();
    let t2 = runner
        .complete_tool("ada", "s1", &call_id, "42", RunOptions::new())
        .await
        .unwrap();
    assert_eq!(t2.text(), Some("Job 7 finished: 42"));
    assert!(t2.report.pending_tools().is_empty());
    assert_eq!(
        t2.session.state.get("last_answer"),
        Some(&json!("Job 7 finished: 42"))
    );
}

#[tokio::test]
async fn concurrent_turns_in_one_session_are_serialised() {
    let llm = Arc::new(ScriptedLlm::new(
        (0..8).map(|i| Reply::text(format!("r{i}"))).collect(),
    ));
    let runner = Arc::new(Runner::new(
        "app",
        agent(llm, "", vec![]),
        Arc::new(InMemorySessions::new()),
    ));
    let mut tasks = vec![];
    for i in 0..8 {
        let r = runner.clone();
        tasks.push(tokio::spawn(async move {
            r.run("ada", "s1", format!("q{i}"), RunOptions::new())
                .await
                .unwrap()
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }
    let s = runner
        .sessions()
        .get(&runner.key("ada", "s1", &RunOptions::new()), None)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(s.version, 9);
    assert_eq!(s.events.len(), 16, "every turn's input and answer");
    assert_eq!(
        s.run.unwrap().messages.len(),
        16,
        "one conversation holding every turn"
    );
}

#[tokio::test]
async fn sessions_can_be_driven_without_a_runner() {
    let s = InMemorySessions::new();
    let k = SessionKey::new("app", "ada", "s1");
    s.create(&k, Map::new()).await.unwrap();
    let h = SessionHandle::new(k.clone(), Map::new(), None);
    h.set("a", 1);
    assert!(
        h.save_artifact("x", &Artifact::text("x")).await.is_err(),
        "no artifact store"
    );
    s.commit(
        &k,
        Commit::new(1).event(SessionEvent::message("user", "hi")),
    )
    .await
    .unwrap();
    let mut c = Commit::new(2);
    c.state_delta = h.delta();
    s.commit(&k, c).await.unwrap();
    assert_eq!(
        s.get(&k, None).await.unwrap().unwrap().state.get("a"),
        Some(&json!(1))
    );
}
