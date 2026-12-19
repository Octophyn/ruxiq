//! Ready-made workflows (sequential, parallel, loop), hooks on model and tool nodes, and run extensions.

use std::sync::Arc;

use ruxiq_agent::{Agent, FnHook, HookAction, ModelResponse};
use ruxiq_graph::prebuilt::{
    ChatState, FlowState, Loop, Parallel, Sequential, exit_loop, react_agent,
};
use ruxiq_graph::*;
use ruxiq_models::prompt::Role;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, NoArgs, ToolContext, ToolError, ToolRegistry};
use serde_json::{Map, json};

fn llm(replies: Vec<Reply>) -> Arc<ScriptedLlm> {
    Arc::new(ScriptedLlm::new(replies))
}

fn agent(llm: &Arc<ScriptedLlm>, name: &str, prompt: &str, key: Option<&str>) -> Arc<Agent> {
    let mut b = Agent::builder(llm.clone()).name(name).system_prompt(prompt);
    if let Some(k) = key {
        b = b.output_key(k);
    }
    Arc::new(b.build().unwrap())
}

#[tokio::test]
async fn a_sequence_hands_results_on_by_name() {
    let research = llm(vec![Reply::text("solar is cheap")]);
    let write = llm(vec![Reply::text("An essay.")]);
    let graph = Sequential::new("report")
        .agent(agent(
            &research,
            "researcher",
            "Research {topic}.",
            Some("findings"),
        ))
        .agent(agent(
            &write,
            "writer",
            "Write about {topic} using: {findings}",
            Some("essay"),
        ))
        .graph()
        .unwrap()
        .compile()
        .unwrap();
    let mut values = Map::new();
    values.insert("topic".into(), json!("energy"));
    let run = graph
        .invoke(FlowState::say_with("go", values))
        .await
        .unwrap();
    assert_eq!(run.state.answer(), Some("An essay."));
    assert_eq!(run.state.value("findings"), Some(&json!("solar is cheap")));
    assert_eq!(run.state.value("essay"), Some(&json!("An essay.")));
    assert_eq!(
        research.prompts()[0].prompt_config.system_prompt,
        "Research energy."
    );
    assert_eq!(
        write.prompts()[0].prompt_config.system_prompt,
        "Write about energy using: solar is cheap"
    );
}

#[tokio::test]
async fn a_parallel_group_runs_every_agent_on_the_same_input() {
    let (a, b) = (
        llm(vec![Reply::text("pros")]),
        llm(vec![Reply::text("cons")]),
    );
    let graph = Parallel::new("review")
        .agent(agent(&a, "optimist", "", Some("pros")))
        .agent(agent(&b, "pessimist", "", Some("cons")))
        .graph()
        .unwrap()
        .compile()
        .unwrap();
    let run = graph.invoke(FlowState::say("a plan")).await.unwrap();
    assert_eq!(run.state.value("pros"), Some(&json!("pros")));
    assert_eq!(run.state.value("cons"), Some(&json!("cons")));
    assert_eq!(run.state.messages.len(), 3);
    for l in [&a, &b] {
        assert_eq!(
            l.prompts()[0].messages().last().unwrap().content,
            "a plan",
            "both see the same input"
        );
    }
}

#[tokio::test]
async fn a_loop_runs_until_an_agent_exits() {
    let writer = llm(vec![
        Reply::text("draft 1"),
        Reply::text("draft 2"),
        Reply::text("draft 3"),
    ]);
    let critic_llm = llm(vec![
        Reply::text("needs work"),
        Reply::call("exit_loop", json!({})),
        Reply::text("good now"),
    ]);
    let critic = Arc::new(
        Agent::builder(critic_llm.clone())
            .name("critic")
            .tool(exit_loop())
            .build()
            .unwrap(),
    );
    let graph = Loop::new("refine")
        .agent(agent(&writer, "writer", "", Some("draft")))
        .agent(critic)
        .max_rounds(5)
        .graph()
        .unwrap()
        .compile()
        .unwrap();
    let run = graph.invoke(FlowState::say("write")).await.unwrap();
    assert_eq!(writer.calls(), 2, "the critic ended the loop in round two");
    assert_eq!(run.state.value("draft"), Some(&json!("draft 2")));
    assert_eq!(run.state.answer(), Some("good now"));
}

#[tokio::test]
async fn a_loop_stops_at_its_round_limit() {
    let writer = llm((0..10).map(|i| Reply::text(format!("d{i}"))).collect());
    let graph = Loop::new("refine")
        .agent(agent(&writer, "writer", "", None))
        .max_rounds(3)
        .graph()
        .unwrap()
        .compile()
        .unwrap();
    graph.invoke(FlowState::say("write")).await.unwrap();
    assert_eq!(writer.calls(), 3);
}

#[tokio::test]
async fn workflows_refuse_bad_setups() {
    assert!(Sequential::new("x").graph().is_err());
    let l = llm(vec![]);
    let same = Parallel::new("x")
        .agent(agent(&l, "a", "", None))
        .agent(agent(&l, "a", "", None))
        .graph();
    assert!(
        same.is_err(),
        "node names come from agent names, so they must differ"
    );
}

/// A database pool, say: something the caller's code hands to nodes and tools without saving it.
#[derive(Debug)]
struct Pool(&'static str);

#[tokio::test]
async fn extensions_reach_nodes_tools_and_hooks() {
    let tools = ToolRegistry::new();
    tools
        .register(Arc::new(FnTool::with_context(
            "which_pool",
            "Names the pool",
            |ctx: ToolContext, _: NoArgs| async move {
                Ok::<_, ToolError>(
                    ctx.extension::<Pool>()
                        .map(|p| p.0)
                        .unwrap_or("none")
                        .to_string(),
                )
            },
        )))
        .unwrap();
    let model = llm(vec![
        Reply::call("which_pool", json!({})),
        Reply::text("done"),
    ]);
    let seen = Arc::new(std::sync::Mutex::new(vec![]));
    let s2 = seen.clone();
    let hook = Arc::new(FnHook::new().before_tool(move |tool, _args, ctx| {
        s2.lock().unwrap().push(format!(
            "{tool} {:?}",
            ctx.extensions.get::<Pool>().map(|p| p.0)
        ));
        HookAction::Continue
    }));
    let graph =
        react_agent::<ChatState>("a", ModelNode::new(model), ToolsNode::new(tools).hook(hook))
            .compile()
            .unwrap();
    let run = graph
        .invoke_with(
            ChatState::say("which?"),
            RunConfig::new().extension(Pool("primary")),
        )
        .await
        .unwrap();
    let results: Vec<_> = run
        .state
        .messages
        .iter()
        .filter(|m| m.role == Role::Tool)
        .collect();
    assert_eq!(results[0].content, "primary");
    assert_eq!(*seen.lock().unwrap(), ["which_pool Some(\"primary\")"]);

    let node = FnNode::new(|_: FlowState, ctx: NodeCtx| async move {
        let pool = ctx.extension::<Pool>().map(|p| p.0).unwrap_or("none");
        Ok(FlowState::say(pool))
    });
    let g = StateGraph::<FlowState>::new("x")
        .add_node("n", node)
        .edge(START, "n")
        .edge("n", END)
        .compile()
        .unwrap();
    let run = g
        .invoke_with(FlowState::update(), RunConfig::new().extension(Pool("p2")))
        .await
        .unwrap();
    assert_eq!(run.state.messages[0].content, "p2");
}

#[tokio::test]
async fn model_and_tool_node_hooks_edit_replace_and_abort() {
    // before_model answers instead of the model; after_tool rewrites a result
    let tools = ToolRegistry::new();
    tools
        .register(Arc::new(FnTool::new(
            "secret",
            "Reads a secret",
            |_: NoArgs| async move { Ok::<_, ToolError>("hunter2") },
        )))
        .unwrap();
    let model = llm(vec![
        Reply::call("secret", json!({})),
        Reply::text("never asked"),
    ]);
    let mask =
        Arc::new(FnHook::new().after_tool(|_, _, _, _| HookAction::Replace("[masked]".into())));
    let answer = Arc::new(FnHook::new().before_model(|req, _| {
        if req.messages.iter().any(|m| m.content == "[masked]") {
            HookAction::Replace(ModelResponse::text("the secret is masked"))
        } else {
            HookAction::Continue
        }
    }));
    let graph = react_agent::<ChatState>(
        "a",
        ModelNode::new(model.clone()).hook(answer),
        ToolsNode::new(tools.clone()).hook(mask),
    )
    .compile()
    .unwrap();
    let run = graph.invoke(ChatState::say("tell me")).await.unwrap();
    assert_eq!(run.state.answer(), Some("the secret is masked"));
    assert_eq!(
        model.calls(),
        1,
        "the second model call was answered by the hook"
    );

    // after_model replaces the reply; aborting fails the run
    let model = llm(vec![Reply::text("raw")]);
    let polish = Arc::new(
        FnHook::new().after_model(|_, _| HookAction::Replace(ModelResponse::text("polished"))),
    );
    let g = react_agent::<ChatState>(
        "a",
        ModelNode::new(model).hook(polish),
        ToolsNode::new(ToolRegistry::new()),
    )
    .compile()
    .unwrap();
    assert_eq!(
        g.invoke(ChatState::say("hi")).await.unwrap().state.answer(),
        Some("polished")
    );

    let stop = Arc::new(FnHook::new().before_model(|_, _| HookAction::Abort("over budget".into())));
    let g = react_agent::<ChatState>(
        "a",
        ModelNode::new(llm(vec![])).hook(stop),
        ToolsNode::new(ToolRegistry::new()),
    )
    .compile()
    .unwrap();
    let err = g
        .invoke(ChatState::say("hi"))
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("stopped by a hook: over budget"), "{err}");
}
