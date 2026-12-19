use std::sync::Arc;

use futures_util::StreamExt;
use ruxiq_agent::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, Risk, Tool, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize, JsonSchema)]
struct Add {
    a: i64,
    b: i64,
}

fn add() -> Arc<dyn Tool> {
    Arc::new(FnTool::new("add", "Adds numbers", |i: Add| async move {
        Ok::<_, ToolError>(i.a + i.b)
    }))
}

fn danger() -> Arc<dyn Tool> {
    Arc::new(
        FnTool::new(
            "wipe",
            "Deletes things",
            |_: ruxiq_tools::NoArgs| async move { Ok::<_, ToolError>("wiped") },
        )
        .risk(Risk::Dangerous),
    )
}

fn failing() -> Arc<dyn Tool> {
    Arc::new(FnTool::new(
        "boom",
        "Always fails",
        |_: ruxiq_tools::NoArgs| async move { Err::<String, _>(ToolError::failed("nope")) },
    ))
}

fn agent(llm: ScriptedLlm, tools: Vec<Arc<dyn Tool>>) -> (Agent, Arc<ScriptedLlm>) {
    let llm = Arc::new(llm);
    let mut b = Agent::builder(llm.clone());
    for t in tools {
        b = b.tool(t);
    }
    (b.build().unwrap(), llm)
}

#[tokio::test]
async fn answers_directly() {
    let (a, _) = agent(ScriptedLlm::new(vec![Reply::text("hi")]), vec![]);
    let r = a.run("hello").await.unwrap();
    assert!(r.is_completed());
    assert_eq!(r.text(), Some("hi"));
}

#[tokio::test]
async fn tool_loop_runs_tool_and_answers() {
    let (a, llm) = agent(
        ScriptedLlm::new(vec![
            Reply::call("add", json!({"a":2,"b":3})),
            Reply::text("5"),
        ]),
        vec![add()],
    );
    let r = a.run("2+3?").await.unwrap();
    assert_eq!(r.text(), Some("5"));
    assert_eq!(r.steps, 2);
    assert_eq!(r.state.tool_calls, 1);
    assert_eq!(llm.calls(), 2);
}

#[tokio::test]
async fn invalid_arguments_are_fed_back() {
    let (a, _) = agent(
        ScriptedLlm::new(vec![
            Reply::call("add", json!({"a":"x"})),
            Reply::call("add", json!({"a":1,"b":1})),
            Reply::text("2"),
        ]),
        vec![add()],
    );
    let r = a.run("go").await.unwrap();
    assert!(r.is_completed());
    assert!(matches!(
        r.state.steps[0].calls[0].outcome,
        CallOutcome::Error { .. }
    ));
}

#[tokio::test]
async fn repeated_failures_fail_the_run() {
    let replies = (0..5)
        .map(|i| Reply::call("boom", json!({"n": i})))
        .collect();
    let (a, _) = agent(ScriptedLlm::new(replies), vec![failing()]);
    let r = a.run("go").await.unwrap();
    assert!(
        matches!(r.status, RunStatus::Failed { .. }),
        "{:?}",
        r.status
    );
}

#[tokio::test]
async fn identical_calls_are_refused() {
    let replies = vec![
        Reply::call("add", json!({"a":1,"b":1})),
        Reply::call("add", json!({"a":1,"b":1})),
        Reply::call("add", json!({"a":1,"b":1})),
        Reply::text("done"),
    ];
    let (a, _) = agent(ScriptedLlm::new(replies), vec![add()]);
    let r = a.run("go").await.unwrap();
    assert!(r.is_completed());
    assert!(matches!(
        r.state.steps[2].calls[0].outcome,
        CallOutcome::Skipped { .. }
    ));
}

#[tokio::test]
async fn step_limit_stops_the_run() {
    let replies = (0..10)
        .map(|i| Reply::call("add", json!({"a":i,"b":1})))
        .collect();
    let llm = Arc::new(ScriptedLlm::new(replies));
    let a = Agent::builder(llm)
        .tool(add())
        .max_steps(3)
        .build()
        .unwrap();
    let r = a.run("go").await.unwrap();
    assert!(
        matches!(r.status, RunStatus::LimitReached { .. }),
        "{:?}",
        r.status
    );
}

#[tokio::test]
async fn dangerous_call_waits_for_approval_then_resumes() {
    let (a, _) = agent(
        ScriptedLlm::new(vec![Reply::call("wipe", json!({})), Reply::text("ok")]),
        vec![danger()],
    );
    let r = a.run("go").await.unwrap();
    assert_eq!(r.status, RunStatus::WaitingApproval);
    assert_eq!(r.pending_approvals.len(), 1);
    let id = r.pending_approvals[0].call_id.clone();
    // the state survives serialization
    let state: RunState = serde_json::from_str(&serde_json::to_string(&r.state).unwrap()).unwrap();
    let r = a
        .resume(state, vec![(id, Decision::Approve)], RunOptions::default())
        .await
        .unwrap();
    assert!(r.is_completed());
    assert!(matches!(
        r.state.steps[0].calls[0].outcome,
        CallOutcome::Ok { .. }
    ));
}

#[tokio::test]
async fn denied_call_is_reported_to_the_model() {
    let (a, _) = agent(
        ScriptedLlm::new(vec![Reply::call("wipe", json!({})), Reply::text("ok")]),
        vec![danger()],
    );
    let r = a.run("go").await.unwrap();
    let id = r.pending_approvals[0].call_id.clone();
    let r = a
        .resume(
            r.state,
            vec![(
                id,
                Decision::Deny {
                    reason: "no".into(),
                },
            )],
            RunOptions::default(),
        )
        .await
        .unwrap();
    assert!(r.is_completed());
    assert!(matches!(
        r.state.steps[0].calls[0].outcome,
        CallOutcome::Denied { .. }
    ));
}

#[tokio::test]
async fn inline_approver_decides() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("wipe", json!({})),
        Reply::text("ok"),
    ]));
    let a = Agent::builder(llm)
        .tool(danger())
        .approver(Arc::new(AutoApprove))
        .build()
        .unwrap();
    let r = a.run("go").await.unwrap();
    assert!(r.is_completed());
}

#[tokio::test]
async fn cancelled_before_start() {
    let (a, _) = agent(ScriptedLlm::new(vec![Reply::text("x")]), vec![]);
    let control = RunControl::new();
    control.cancel();
    let r = a
        .run_with("go", RunOptions::new().control(control))
        .await
        .unwrap();
    assert_eq!(r.status, RunStatus::Cancelled);
}

#[tokio::test]
async fn pause_then_continue() {
    let (a, _) = agent(ScriptedLlm::new(vec![Reply::text("x")]), vec![]);
    let control = RunControl::new();
    control.pause();
    let r = a
        .run_with("go", RunOptions::new().control(control))
        .await
        .unwrap();
    assert_eq!(r.status, RunStatus::Paused);
    let r = a
        .continue_run(r.state, RunOptions::default())
        .await
        .unwrap();
    assert!(r.is_completed());
}

#[tokio::test]
async fn reply_keeps_history() {
    let (a, llm) = agent(
        ScriptedLlm::new(vec![Reply::text("one"), Reply::text("two")]),
        vec![],
    );
    let r = a.run("a").await.unwrap();
    let r = a.reply(r.state, "b", RunOptions::default()).await.unwrap();
    assert_eq!(r.text(), Some("two"));
    assert!(llm.prompts()[1].history.len() >= 3);
}

#[tokio::test]
async fn model_failure_fails_the_run() {
    let (a, _) = agent(ScriptedLlm::new(vec![]).then_fail("down"), vec![]);
    let r = a.run("go").await.unwrap();
    assert!(matches!(r.status, RunStatus::Failed { .. }));
}

#[tokio::test]
async fn streaming_emits_events() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("add", json!({"a":1,"b":2})),
        Reply::text("three items"),
    ]));
    let a = Arc::new(
        Agent::builder(llm)
            .tool(add())
            .stream(true)
            .build()
            .unwrap(),
    );
    let mut s = a.stream("go", RunOptions::default());
    let mut kinds = vec![];
    while let Some(e) = s.next().await {
        kinds.push(serde_json::to_value(&e).unwrap().to_string());
    }
    let r = s.finish().await.unwrap();
    assert!(r.is_completed());
    assert!(
        kinds
            .iter()
            .any(|k| k.contains("text_delta") || k.contains("TextDelta")),
        "{kinds:?}"
    );
    assert!(
        kinds
            .iter()
            .any(|k| k.to_lowercase().contains("run_finished") || k.contains("RunFinished"))
    );
}

#[tokio::test]
async fn step_by_step_and_rollback() {
    let (a, _) = agent(
        ScriptedLlm::new(vec![
            Reply::call("add", json!({"a":1,"b":2})),
            Reply::text("3"),
        ]),
        vec![add()],
    );
    let mut st = a.start("go");
    let opts = RunOptions::default();
    assert_eq!(a.step(&mut st, &opts).await.unwrap(), StepOutcome::Continue);
    assert_eq!(st.steps.len(), 1);
    assert_eq!(a.step(&mut st, &opts).await.unwrap(), StepOutcome::Stopped);
    assert!(st.status == RunStatus::Completed);
    let forked = st.fork_at(1, "fork");
    assert_eq!(forked.unwrap().steps.len(), 1);
}

#[tokio::test]
async fn timeline_state_at_and_replay() {
    let (a, _) = agent(
        ScriptedLlm::new(vec![
            Reply::call("add", json!({"a":1,"b":2})),
            Reply::text("3"),
            Reply::text("three"),
        ]),
        vec![add()],
    );
    let r = a.run("go").await.unwrap();
    let t = r.state.timeline();
    assert_eq!(t.len(), 2);
    assert_eq!(t[0].calls, vec![("add".to_string(), "ok".to_string())]);

    // look at the past without changing anything
    let past = r.state.state_at(1).unwrap();
    assert_eq!(past.steps.len(), 1);
    assert_eq!(past.run_id, r.state.run_id);
    assert_eq!(r.state.steps.len(), 2);

    // run the last step again, on a new run id, and get a different answer from the model
    let again = a
        .replay_from(&r.state, 1, RunOptions::default())
        .await
        .unwrap();
    assert_eq!(again.text(), Some("three"));
    assert_ne!(again.run_id, r.run_id);
    assert_eq!(r.state.output.as_deref(), Some("3"));
}

const PNG: &[u8] = &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0];

#[tokio::test]
async fn attachments_reach_the_model_with_the_input() {
    let (a, llm) = agent(ScriptedLlm::new(vec![Reply::text("a cat")]), vec![]);
    let opts =
        RunOptions::default().attach(ruxiq_models::prompt::Attachment::image(PNG, "image/png"));
    let r = a.run_with("what is this?", opts).await.unwrap();
    assert!(r.is_completed());
    let prompt = &llm.prompts()[0];
    let last = prompt.messages().pop().unwrap();
    assert_eq!(last.content, "what is this?");
    assert_eq!(last.attachments.len(), 1);
    assert_eq!(last.attachments[0].mime_type, "image/png");
}

#[tokio::test]
async fn attachments_that_break_the_policy_are_refused_before_the_model() {
    let (a, llm) = agent(ScriptedLlm::new(vec![Reply::text("never")]), vec![]);
    // claims to be a PNG but is not one
    let fake = ruxiq_models::prompt::Attachment::image(b"not an image".to_vec(), "image/png");
    let r = a
        .run_with("look", RunOptions::default().attach(fake))
        .await
        .unwrap();
    assert!(!r.is_completed());
    assert!(matches!(&r.status, RunStatus::Failed { reason } if reason.contains("attachment")));
    assert_eq!(llm.calls(), 0);

    let url = ruxiq_models::prompt::Attachment::image_url("https://example.com/cat.png");
    let r = a
        .run_with("look", RunOptions::default().attach(url))
        .await
        .unwrap();
    assert!(
        !r.is_completed(),
        "URLs are refused unless the policy allows them"
    );
    assert_eq!(llm.calls(), 0);
}

#[tokio::test]
async fn reasoning_is_sent_back_with_the_tool_call_turn() {
    let (a, llm) = agent(
        ScriptedLlm::new(vec![
            Reply::call("add", json!({"a":2,"b":3})).with_reasoning("I should add"),
            Reply::text("5"),
        ]),
        vec![add()],
    );
    let r = a.run("2+3?").await.unwrap();
    assert_eq!(r.text(), Some("5"));
    let second = &llm.prompts()[1];
    let turn = second
        .messages()
        .into_iter()
        .find(|m| !m.tool_calls.is_empty())
        .unwrap();
    assert_eq!(turn.reasoning.len(), 1);
    assert_eq!(turn.reasoning[0].text, "I should add");
    assert_eq!(
        turn.reasoning[0].signature.as_deref(),
        Some("scripted-signature")
    );
}

#[tokio::test]
async fn streaming_emits_reasoning_deltas_and_keeps_the_reasoning() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("add", json!({"a":1,"b":2})).with_reasoning("thinking hard"),
        Reply::text("3"),
    ]));
    let a = Arc::new(
        Agent::builder(llm.clone())
            .tool(add())
            .stream(true)
            .thinking(ruxiq_models::prompt::Thinking::Low)
            .build()
            .unwrap(),
    );
    let mut s = a.stream("go", RunOptions::default());
    let mut reasoning = String::new();
    while let Some(e) = s.next().await {
        if let AgentEvent::ReasoningDelta { delta, .. } = e {
            reasoning.push_str(&delta);
        }
    }
    assert!(s.finish().await.unwrap().is_completed());
    assert_eq!(reasoning, "thinking hard");
    let prompts = llm.prompts();
    assert_eq!(
        prompts[0].prompt_config.thinking,
        Some(ruxiq_models::prompt::Thinking::Low)
    );
    let turn = prompts[1]
        .messages()
        .into_iter()
        .find(|m| !m.tool_calls.is_empty())
        .unwrap();
    assert_eq!(
        turn.reasoning.len(),
        1,
        "streamed reasoning is kept for the next turn"
    );
}

#[tokio::test]
async fn configure_changes_single_settings_and_config_replaces_everything() {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("a"), Reply::text("b")]));
    let agent = Agent::builder(llm.clone())
        .system_prompt("Be brief.")
        .max_steps(3)
        .configure(|c| {
            c.model_retries = 0;
            c.model_timeout = Some(std::time::Duration::from_secs(5));
        })
        .build()
        .unwrap();
    assert_eq!(
        agent.config().max_steps,
        3,
        "configure keeps what was set before"
    );
    assert_eq!(agent.config().model_retries, 0);
    agent.run("x").await.unwrap();
    assert_eq!(llm.prompts()[0].prompt_config.system_prompt, "Be brief.");

    // `config` is the documented "replace everything" escape hatch
    let agent = Agent::builder(llm)
        .system_prompt("Be brief.")
        .config(ruxiq_agent::AgentConfig::default())
        .build()
        .unwrap();
    assert_eq!(agent.config().system_prompt, "");
}

/// A provider that ignores the prompt's timeout and retry settings: hangs on the first call, then answers.
struct Stubborn {
    calls: std::sync::atomic::AtomicUsize,
    first: std::time::Duration,
}

#[async_trait::async_trait]
impl ruxiq_models::llm::LLM for Stubborn {
    fn provider(&self) -> &str {
        "stubborn"
    }
    fn model(&self) -> &str {
        "s"
    }
    async fn run(
        &self,
        _p: ruxiq_models::prompt::Prompt,
    ) -> std::result::Result<ruxiq_models::response::ChatResponse, ruxiq_models::error::ModelError>
    {
        if self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
            tokio::time::sleep(self.first).await;
        }
        Ok(ruxiq_models::response::ChatResponse::new("answer", "s"))
    }
    async fn stream(
        &self,
        p: ruxiq_models::prompt::Prompt,
    ) -> std::result::Result<ruxiq_models::response::ChatStream, ruxiq_models::error::ModelError>
    {
        let r = self.run(p).await?;
        Ok(Box::pin(futures_util::stream::iter(vec![Ok(
            ruxiq_models::response::StreamChunk::done(None).with_text(r.text),
        )])))
    }
    async fn run_json(
        &self,
        p: ruxiq_models::prompt::Prompt,
        _s: serde_json::Value,
    ) -> std::result::Result<ruxiq_models::response::ChatResponse, ruxiq_models::error::ModelError>
    {
        self.run(p).await
    }
}

#[tokio::test]
async fn the_agent_enforces_model_timeout_and_retries_for_any_provider() {
    for stream in [false, true] {
        let llm = Arc::new(Stubborn {
            calls: Default::default(),
            first: std::time::Duration::from_secs(30),
        });
        let agent = Agent::builder(llm.clone())
            .stream(stream)
            .configure(|c| {
                c.model_timeout = Some(std::time::Duration::from_millis(100));
                c.model_retries = 1;
            })
            .build()
            .unwrap();
        let started = std::time::Instant::now();
        let r = agent.run("x").await.unwrap();
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "{:?}",
            started.elapsed()
        );
        assert_eq!(
            r.text(),
            Some("answer"),
            "the retry after the timeout answered"
        );
        assert_eq!(llm.calls.load(std::sync::atomic::Ordering::SeqCst), 2);

        // with no retries the timeout fails the run, resumably
        let llm = Arc::new(Stubborn {
            calls: Default::default(),
            first: std::time::Duration::from_secs(30),
        });
        let agent = Agent::builder(llm)
            .stream(stream)
            .configure(|c| {
                c.model_timeout = Some(std::time::Duration::from_millis(100));
                c.model_retries = 0;
            })
            .build()
            .unwrap();
        let r = agent.run("x").await.unwrap();
        match &r.status {
            RunStatus::Failed { reason } => assert!(reason.contains("timed out"), "{reason}"),
            other => panic!("{other:?}"),
        }
        assert_eq!(
            agent
                .continue_run(r.state, RunOptions::new())
                .await
                .unwrap()
                .text(),
            Some("answer")
        );
    }
}

#[tokio::test]
async fn an_input_too_big_for_the_context_window_fails_with_the_numbers() {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("never sent")]));
    let agent = Agent::builder(llm.clone())
        .context_tokens(300)
        .build()
        .unwrap();
    let r = agent.run("word ".repeat(5_000)).await.unwrap();
    match &r.status {
        RunStatus::Failed { reason } => {
            assert!(
                reason.contains("does not fit the context window"),
                "{reason}"
            )
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(llm.calls(), 0, "nothing was sent to the model");
    // older turns are still dropped to make room, as before
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("a"), Reply::text("b")]));
    let agent = Agent::builder(llm.clone())
        .context_tokens(1_500)
        .configure(|c| c.reserve_tokens = 0)
        .build()
        .unwrap();
    let first = agent.run("word ".repeat(800)).await.unwrap(); // about 1,000 tokens
    assert_eq!(first.text(), Some("a"));
    let second = agent
        .reply(first.state, "more ".repeat(480), RunOptions::new()) // about 600: both do not fit
        .await
        .unwrap();
    assert_eq!(second.text(), Some("b"));
    assert_eq!(
        llm.prompts()[1].messages().len(),
        1,
        "the first turn was dropped"
    );
}

#[tokio::test]
async fn tools_adds_a_whole_toolset() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("add", json!({"a": 1, "b": 2})),
        Reply::text("3"),
    ]));
    let agent = Agent::builder(llm)
        .tool(failing())
        .tools(vec![add(), danger()])
        .build()
        .unwrap();
    let mut names: Vec<_> = agent.tools().list().into_iter().map(|s| s.name).collect();
    names.sort();
    assert_eq!(names, ["add", "boom", "wipe"]);
    assert_eq!(agent.run("add").await.unwrap().text(), Some("3"));
}
