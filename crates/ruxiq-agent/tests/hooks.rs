//! Hooks, instruction placeholders, extensions and long-running tools.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use ruxiq_agent::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, Tool, ToolContext, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
struct Echo {
    text: String,
}

fn echo() -> Arc<dyn Tool> {
    Arc::new(FnTool::new("echo", "Echoes", |e: Echo| async move {
        Ok::<_, ToolError>(e.text)
    }))
}

fn build(replies: Vec<Reply>, hooks: Vec<Arc<dyn Hook>>) -> (Agent, Arc<ScriptedLlm>) {
    let llm = Arc::new(ScriptedLlm::new(replies));
    let mut b = Agent::builder(llm.clone()).tool(echo());
    for h in hooks {
        b = b.hook(h);
    }
    (b.build().unwrap(), llm)
}

/// Writes down every point it sees, in order.
#[derive(Default)]
struct Recorder(Mutex<Vec<String>>);

impl Recorder {
    fn log(&self, s: impl Into<String>) {
        self.0.lock().unwrap().push(s.into());
    }
    fn seen(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
}

#[async_trait]
impl Hook for Recorder {
    async fn before_agent(&self, input: &mut String, ctx: &HookContext<'_>) -> HookAction<String> {
        assert!(ctx.step.is_none() && !ctx.run_id.is_empty());
        self.log(format!("before_agent {input}"));
        HookAction::Continue
    }
    async fn after_agent(&self, output: &str, _: &HookContext<'_>) -> HookAction<String> {
        self.log(format!("after_agent {output}"));
        HookAction::Continue
    }
    async fn before_model(
        &self,
        r: &mut ModelRequest,
        ctx: &HookContext<'_>,
    ) -> HookAction<ModelResponse> {
        self.log(format!(
            "before_model {} {}",
            ctx.step.unwrap(),
            r.messages.len()
        ));
        HookAction::Continue
    }
    async fn after_model(
        &self,
        r: &ModelResponse,
        _: &HookContext<'_>,
    ) -> HookAction<ModelResponse> {
        self.log(format!("after_model {}", r.tool_calls.len()));
        HookAction::Continue
    }
    async fn before_tool(
        &self,
        tool: &str,
        args: &mut Value,
        _: &HookContext<'_>,
    ) -> HookAction<String> {
        self.log(format!("before_tool {tool} {args}"));
        HookAction::Continue
    }
    async fn after_tool(
        &self,
        tool: &str,
        _: &Value,
        outcome: &CallOutcome,
        _: &HookContext<'_>,
    ) -> HookAction<String> {
        self.log(format!("after_tool {tool} {outcome:?}"));
        HookAction::Continue
    }
}

#[tokio::test]
async fn hooks_see_every_point_in_order() {
    let rec = Arc::new(Recorder::default());
    let (a, _) = build(
        vec![
            Reply::call("echo", json!({"text": "x"})),
            Reply::text("done"),
        ],
        vec![rec.clone()],
    );
    let r = a.run("go").await.unwrap();
    assert_eq!(r.text(), Some("done"));
    assert_eq!(
        rec.seen(),
        [
            "before_agent go",
            "before_model 0 1",
            "after_model 1",
            "before_tool echo {\"text\":\"x\"}",
            "after_tool echo Ok { output: \"x\" }",
            "before_model 1 3",
            "after_model 0",
            "after_agent done",
        ]
    );
}

#[tokio::test]
async fn hooks_can_edit_replace_and_skip() {
    let edit = FnHook::new()
        .before_agent(|input, _| {
            input.push_str(" please");
            HookAction::Continue
        })
        .before_tool(|_, args, _| {
            args["text"] = json!("edited");
            HookAction::Continue
        })
        .after_tool(|_, _, outcome, _| match outcome {
            CallOutcome::Ok { output } => HookAction::Replace(output.to_uppercase()),
            _ => HookAction::Continue,
        })
        .after_agent(|out, _| HookAction::Replace(format!("[{out}]")));
    let (a, llm) = build(
        vec![
            Reply::call("echo", json!({"text": "x"})),
            Reply::text("done"),
        ],
        vec![Arc::new(edit)],
    );
    let r = a.run("go").await.unwrap();
    assert_eq!(r.text(), Some("[done]"));
    let p = llm.prompts();
    assert_eq!(p[0].messages()[0].content, "go please");
    assert_eq!(
        p[1].messages()[2].content,
        "EDITED",
        "the tool ran with edited arguments"
    );

    // a cached reply: the model is never asked; later hooks are not asked either
    let never = Arc::new(Recorder::default());
    let cache =
        FnHook::new().before_model(|_, _| HookAction::Replace(ModelResponse::text("cached")));
    let (a, llm) = build(vec![], vec![Arc::new(cache), never.clone()]);
    let r = a.run("q").await.unwrap();
    assert_eq!((r.text(), llm.calls()), (Some("cached"), 0));
    assert!(never.seen().iter().all(|s| !s.starts_with("before_model")));

    // a tool replaced by a hook does not run
    let deny = FnHook::new().before_tool(|_, _, _| HookAction::Replace("not today".into()));
    let (a, llm) = build(
        vec![Reply::call("echo", json!({"text": "x"})), Reply::text("ok")],
        vec![Arc::new(deny)],
    );
    a.run("go").await.unwrap();
    assert_eq!(llm.prompts()[1].messages()[2].content, "not today");

    // the model's reply can be replaced
    let swap =
        FnHook::new().after_model(|_, _| HookAction::Replace(ModelResponse::text("swapped")));
    let (a, _) = build(vec![Reply::text("original")], vec![Arc::new(swap)]);
    assert_eq!(a.run("q").await.unwrap().text(), Some("swapped"));

    // before_agent can answer without the model
    let canned = FnHook::new().before_agent(|_, _| HookAction::Replace("closed today".into()));
    let (a, llm) = build(vec![], vec![Arc::new(canned)]);
    let r = a.run("open?").await.unwrap();
    assert_eq!((r.text(), llm.calls()), (Some("closed today"), 0));
    assert_eq!(r.state.messages.len(), 2);
}

#[tokio::test]
async fn abort_stops_the_run_at_every_point() {
    type Make = fn() -> FnHook;
    let cases: [(Make, Vec<Reply>); 6] = [
        (
            || FnHook::new().before_agent(|_, _| HookAction::Abort("no".into())),
            vec![],
        ),
        (
            || FnHook::new().after_agent(|_, _| HookAction::Abort("no".into())),
            vec![Reply::text("a")],
        ),
        (
            || FnHook::new().before_model(|_, _| HookAction::Abort("no".into())),
            vec![],
        ),
        (
            || FnHook::new().after_model(|_, _| HookAction::Abort("no".into())),
            vec![Reply::text("a")],
        ),
        (
            || FnHook::new().before_tool(|_, _, _| HookAction::Abort("no".into())),
            vec![Reply::call("echo", json!({"text": "x"}))],
        ),
        (
            || FnHook::new().after_tool(|_, _, _, _| HookAction::Abort("no".into())),
            vec![Reply::call("echo", json!({"text": "x"}))],
        ),
    ];
    for (i, (make, replies)) in cases.into_iter().enumerate() {
        let (a, _) = build(replies, vec![Arc::new(make())]);
        let r = a.run("go").await.unwrap();
        assert_eq!(
            r.status,
            RunStatus::Failed {
                reason: "stopped by a hook: no".into()
            },
            "case {i}"
        );
        assert!(r.output.is_none(), "case {i}");
    }
}

/// Blocks any answer containing "secret".
struct NoSecrets;

#[async_trait]
impl Guard for NoSecrets {
    async fn check_output(&self, text: &str, _: &GuardContext<'_>) -> GuardVerdict {
        if text.contains("secret") {
            GuardVerdict::Block("leak".into())
        } else {
            GuardVerdict::Allow
        }
    }
}

#[tokio::test]
async fn guards_check_what_hooks_produce() {
    for hook in [
        FnHook::new().after_agent(|_, _| HookAction::Replace("the secret".into())),
        FnHook::new().before_agent(|_, _| HookAction::Replace("the secret".into())),
    ] {
        let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("fine")]));
        let a = Agent::builder(llm)
            .hook(Arc::new(hook))
            .guard(Arc::new(NoSecrets))
            .build()
            .unwrap();
        let r = a.run("q").await.unwrap();
        assert!(
            matches!(r.status, RunStatus::Failed { .. }),
            "{:?}",
            r.status
        );
        assert!(r.output.is_none());
    }
}

#[tokio::test]
async fn instructions_are_filled_in_per_run() {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("a"), Reply::text("b")]));
    let a = Agent::builder(llm.clone())
        .system_prompt("Help {user:name}. {artifact.rules.md} Tone: {tone?}. Literal {{x}}.")
        .build()
        .unwrap();
    let vars = InstructionVars::new()
        .set("user:name", "Ada")
        .artifact("rules.md", "Be kind.");
    a.run_with("q", RunOptions::new().vars(vars)).await.unwrap();
    assert_eq!(
        llm.prompts()[0].prompt_config.system_prompt,
        "Help Ada. Be kind. Tone: . Literal {{x}}."
    );
    // without values the instructions are used as written
    a.run("q").await.unwrap();
    assert!(
        llm.prompts()[1]
            .prompt_config
            .system_prompt
            .starts_with("Help {user:name}")
    );
    // a required value that is missing stops the run before the model is called
    let r = a
        .run_with("q", RunOptions::new().vars(InstructionVars::new()))
        .await
        .unwrap();
    match r.status {
        RunStatus::Failed { reason } => assert!(reason.contains("`user:name`"), "{reason}"),
        other => panic!("{other:?}"),
    }
}

struct Tenant(&'static str);

#[tokio::test]
async fn tools_and_hooks_receive_extensions() {
    let seen = Arc::new(Mutex::new(vec![]));
    let s = seen.clone();
    let who = FnTool::with_context("who", "Who am I", move |ctx: ToolContext, _: NoArgs| {
        let t = ctx.extension::<Tenant>().map(|t| t.0).unwrap_or("none");
        s.lock().unwrap().push(t.to_string());
        async move { Ok::<_, ToolError>("ok") }
    });
    let s = seen.clone();
    let hook = FnHook::new().before_model(move |_, ctx| {
        s.lock().unwrap().push(format!(
            "hook {}",
            ctx.extensions.get::<Tenant>().map_or("none", |t| t.0)
        ));
        HookAction::Continue
    });
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("who", json!({})),
        Reply::text("x"),
    ]));
    let a = Agent::builder(llm)
        .tool(Arc::new(who))
        .hook(Arc::new(hook))
        .build()
        .unwrap();
    a.run_with("q", RunOptions::new().extension(Tenant("acme")))
        .await
        .unwrap();
    assert_eq!(*seen.lock().unwrap(), ["hook acme", "acme", "hook acme"]);
}

#[tokio::test]
async fn long_running_tools_finish_later() {
    let start = FnTool::new("refund", "Starts a refund", |_: NoArgs| async move {
        Ok::<_, ToolError>("ticket 42 opened")
    })
    .long_running();
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("refund", json!({})),
        Reply::text("Your refund is in progress."),
        Reply::text("Your refund went through."),
    ]));
    let a = Agent::builder(llm.clone())
        .tool(Arc::new(start))
        .build()
        .unwrap();
    let r = a.run("refund me").await.unwrap();
    assert!(r.is_completed());
    let pending = r.pending_tools().to_vec();
    assert_eq!(
        (pending.len(), pending[0].interim.as_str()),
        (1, "ticket 42 opened")
    );
    assert!(
        llm.prompts()[1].messages()[2]
            .content
            .contains("still running")
    );

    // saved and restored, as across a restart
    let state: RunState = serde_json::from_str(&serde_json::to_string(&r.state).unwrap()).unwrap();
    let r = a
        .complete_tool(
            state,
            &pending[0].call_id,
            "refunded 30 EUR",
            RunOptions::new(),
        )
        .await
        .unwrap();
    assert_eq!(r.text(), Some("Your refund went through."));
    assert!(r.pending_tools().is_empty());
    let last = llm.prompts()[2].messages().last().unwrap().content.clone();
    assert!(
        last.contains("refunded 30 EUR") && last.contains("`refund`"),
        "{last}"
    );
    let again = a
        .complete_tool(r.state, &pending[0].call_id, "x", RunOptions::new())
        .await;
    assert!(matches!(again, Err(AgentError::State(_))));
}

#[tokio::test]
async fn a_model_rate_limit_shared_by_agents_slows_runs_down() {
    use std::time::{Duration, Instant};
    let backend: Arc<dyn ruxiq_tools::RateLimitBackend> = Arc::new(ruxiq_tools::LocalLimits::new());
    let make = || {
        Agent::builder(Arc::new(ScriptedLlm::new(vec![
            Reply::text("a"),
            Reply::text("b"),
        ])))
        .model_rate_limit("provider-x", 5.0, 1)
        .limits(backend.clone())
        .build()
        .unwrap()
    };
    let (a, b) = (make(), make());
    let started = Instant::now();
    a.run("q").await.unwrap();
    let r = b.run("q").await.unwrap();
    assert!(r.is_completed());
    assert!(
        started.elapsed() >= Duration::from_millis(150),
        "the second agent waited for the shared bucket ({:?})",
        started.elapsed()
    );

    // a limit that cannot grant in time fails the step instead of hanging
    let mut cfg = AgentConfig::default();
    cfg.model_timeout = Some(Duration::from_millis(200));
    let slow = Agent::builder(Arc::new(ScriptedLlm::new(vec![
        Reply::text("a"),
        Reply::text("b"),
    ])))
    .config(cfg)
    .model_rate_limit("slow", 0.01, 1)
    .build()
    .unwrap();
    slow.run("q").await.unwrap();
    let r = slow.run("q").await.unwrap();
    assert!(
        matches!(r.status, RunStatus::Failed { .. }),
        "{:?}",
        r.status
    );
}
