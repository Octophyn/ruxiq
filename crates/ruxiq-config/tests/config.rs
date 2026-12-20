use std::sync::Arc;

#[cfg(all(feature = "sec", feature = "builtin-tools"))]
use ruxiq_agent::{CallOutcome, RunStatus};
use ruxiq_config::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, ToolError};
use ruxiq_workflow::{Engine, WorkflowStatus};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

fn env(vars: &'static [(&str, &str)]) -> impl Fn(&str) -> Option<String> + Send + Sync + 'static {
    move |n| {
        vars.iter()
            .find(|(k, _)| *k == n)
            .map(|(_, v)| v.to_string())
    }
}

async fn cfg(toml: &str) -> Config {
    Config::load(&[&StringSource::new(toml, Format::Toml).with_env(env(&[]))])
        .await
        .unwrap()
}

#[derive(Deserialize, JsonSchema)]
struct Add {
    a: i64,
    b: i64,
}

fn add_tool() -> Arc<FnTool<Add, i64>> {
    Arc::new(
        FnTool::new("add", "Adds", |i: Add| async move {
            Ok::<_, ToolError>(i.a + i.b)
        })
        .read_only(),
    )
}

// ---- sources

#[test]
fn environment_values_are_substituted_with_defaults_and_escapes() {
    let lookup = |n: &str| (n == "HOST").then(|| "example.org".to_string());
    assert_eq!(
        substitute_env("url = ${HOST}:${PORT:-8080}", &lookup).unwrap(),
        "url = example.org:8080"
    );
    assert_eq!(
        substitute_env("literal $${HOST} and ${HOST}", &lookup).unwrap(),
        "literal ${HOST} and example.org"
    );
    assert_eq!(
        substitute_env("unclosed ${HOST", &lookup).unwrap(),
        "unclosed ${HOST"
    );
    assert!(
        matches!(substitute_env("${NOPE}", &lookup), Err(ConfigError::MissingEnv(n)) if n == "NOPE")
    );
}

#[tokio::test]
async fn toml_yaml_and_json_give_the_same_configuration() {
    let toml = "[agent]\nname = \"a\"\n[agent.model]\nprovider = \"catalog\"\nmodel = \"m\"\n[agent.limits]\nmax_steps = 3\n";
    let yaml =
        "agent:\n  name: a\n  model: {provider: catalog, model: m}\n  limits: {max_steps: 3}\n";
    let json = r#"{"agent": {"name": "a", "model": {"provider": "catalog", "model": "m"}, "limits": {"max_steps": 3}}}"#;
    let a = load_all(&[&StringSource::new(toml, Format::Toml)])
        .await
        .unwrap();
    let b = load_all(&[&StringSource::new(yaml, Format::Yaml)])
        .await
        .unwrap();
    let c = load_all(&[&StringSource::new(json, Format::Json)])
        .await
        .unwrap();
    assert_eq!(a, b);
    assert_eq!(b, c);
}

#[tokio::test]
async fn later_sources_override_earlier_ones_table_by_table() {
    let base = StringSource::new(
        "[agent]\nname = \"a\"\nsystem_prompt = \"base\"\n[agent.model]\nprovider = \"catalog\"\nmodel = \"m\"\n[agent.tools]\nuse = [\"x\", \"y\"]\n",
        Format::Toml,
    );
    let over = StringSource::new(
        "[agent]\nsystem_prompt = \"override\"\n[agent.tools]\nuse = [\"z\"]\n",
        Format::Toml,
    );
    let envs = EnvSource::prefix("RUXIQ").with_vars(vec![
        ("RUXIQ__AGENT__LIMITS__MAX_STEPS".into(), "7".into()),
        ("RUXIQ__AGENT__MODEL__MODEL".into(), "from-env".into()),
        ("OTHER__AGENT__NAME".into(), "ignored".into()),
    ]);
    let merged = load_all(&[&base, &over, &envs]).await.unwrap();
    assert_eq!(merged["agent"]["system_prompt"], "override");
    assert_eq!(merged["agent"]["name"], "a", "untouched keys survive");
    assert_eq!(
        merged["agent"]["tools"]["use"],
        json!(["z"]),
        "lists are replaced, not appended"
    );
    assert_eq!(
        merged["agent"]["limits"]["max_steps"], 7,
        "env values are typed"
    );
    assert_eq!(merged["agent"]["model"]["model"], "from-env");
}

#[tokio::test]
async fn files_are_read_and_optional_ones_may_be_missing() {
    let dir = std::env::temp_dir().join(format!("ruxiq_cfg_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ruxiq.yaml");
    std::fs::write(&path, "agent:\n  model: {provider: catalog, model: m}\n").unwrap();
    let c = Config::load(&[
        &FileSource::new(&path),
        &FileSource::new(dir.join("local.toml")).optional(),
    ])
    .await
    .unwrap();
    assert!(c.agents.contains_key("agent"));
    assert!(matches!(
        FileSource::new(dir.join("nope.toml")).load().await,
        Err(ConfigError::Io { .. })
    ));
    std::fs::write(dir.join("bad.txt"), "x").unwrap();
    assert!(matches!(
        FileSource::new(dir.join("bad.txt")).load().await,
        Err(ConfigError::Parse { .. })
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- validation

fn invalid(toml: &str) -> (String, String) {
    let v = parse(toml, Format::Toml, "t", &|_| None).unwrap();
    match Config::from_value(v) {
        Err(ConfigError::Invalid { path, message }) => (path, message),
        other => panic!("expected an invalid-configuration error, got {other:?}"),
    }
}

#[test]
fn mistakes_are_reported_with_their_exact_location() {
    let (p, m) = invalid(
        "[agent]\n[agent.model]\nprovider = \"catalog\"\nmodel = \"m\"\ntemprature = 0.1\n",
    );
    assert!(
        p.contains("agent.model") && m.contains("temprature"),
        "{p}: {m}"
    );
    let (p, _) =
        invalid("[agents.a]\n[agents.a.model]\nprovider = \"tele pathy\"\nmodel = \"m\"\n");
    assert_eq!(p, "agents.a.model.provider");
    let (p, _) = invalid(
        "[agents.a]\n[agents.a.model]\nprovider = \"catalog\"\nmodel = \"m\"\ntemperature = 9.0\n",
    );
    assert_eq!(p, "agents.a.model.temperature");
    let (p, m) = invalid(
        "[agents.a]\n[agents.a.model]\nprovider = \"catalog\"\nmodel = \"m\"\n[[agents.a.tools.mcp]]\nname = \"x\"\n",
    );
    assert!(
        p.contains("mcp[0]") && m.contains("exactly one"),
        "{p}: {m}"
    );
    let (p, _) = invalid(
        "[agents.a]\n[agents.a.model]\nprovider = \"catalog\"\nmodel = \"m\"\n[agents.a.limits]\nmax_steps = \"many\"\n",
    );
    assert!(p.contains("max_steps"), "{p}");
    let (p, m) =
        invalid("[workflows.w]\n[[workflows.w.nodes]]\nid = \"n\"\ntool = \"t\"\nagent = \"a\"\n");
    assert!(
        p.contains("workflows.w.nodes[0]") && m.contains("exactly one"),
        "{p}: {m}"
    );
    let (_, m) = invalid(
        "[agent]\n[agent.model]\nprovider = \"catalog\"\nmodel = \"m\"\n[agents.agent]\n[agents.agent.model]\nprovider = \"catalog\"\nmodel = \"m\"\n",
    );
    assert!(m.contains("also defined"));
}

// ---- building agents

#[tokio::test]
async fn an_agent_is_built_from_its_declaration_and_behaves_accordingly() {
    let c = cfg(r#"
[agents.calc]
system_prompt = "You are a calculator."
[agents.calc.model]
provider = "catalog"
model = "scripted"
temperature = 0.2
[agents.calc.limits]
max_steps = 4
[agents.calc.tools]
use = ["add"]
[agents.calc.approval]
deny = [{ tool = "wipe", reason = "never" }]
"#)
    .await;
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("add", json!({"a": 2, "b": 3})),
        Reply::text("5"),
    ]));
    let app = c
        .build(&Catalog::new().tool(add_tool()).llm("scripted", llm.clone()))
        .await
        .unwrap();
    let agent = app.agent("calc").unwrap();
    assert_eq!(agent.config().max_steps, 4);
    assert_eq!(agent.name(), "calc");
    let r = agent.run("2+3?").await.unwrap();
    assert_eq!(r.text(), Some("5"));
    let p = &llm.prompts()[0];
    assert_eq!(p.prompt_config.system_prompt, "You are a calculator.");
    assert_eq!(p.prompt_config.temperature, Some(0.2));
    assert_eq!(p.tools.len(), 1, "only the declared tool is offered");
}

#[tokio::test]
async fn unknown_tools_and_models_are_named_with_the_alternatives() {
    let c = cfg("[agents.a]\n[agents.a.model]\nprovider = \"catalog\"\nmodel = \"m\"\n[agents.a.tools]\nuse = [\"ghost\"]\n").await;
    let err = c
        .build(
            &Catalog::new()
                .tool(add_tool())
                .llm("m", Arc::new(ScriptedLlm::new(vec![]))),
        )
        .await
        .err()
        .unwrap();
    assert!(
        err.to_string()
            .contains("tool `ghost` is not defined; known: add"),
        "{err}"
    );
    let c =
        cfg("[agents.a]\n[agents.a.model]\nprovider = \"catalog\"\nmodel = \"missing\"\n").await;
    let err = c.build(&Catalog::new()).await.err().unwrap();
    assert!(err.to_string().contains("model `missing`"), "{err}");
}

#[cfg(all(feature = "sec", feature = "builtin-tools"))]
#[tokio::test]
async fn guards_approvals_and_builtin_tools_come_from_the_file() {
    let dir = std::env::temp_dir().join(format!("ruxiq_cfg_files_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("notes.txt"), "remember the milk").unwrap();
    let toml = format!(
        r#"
[agents.helper]
[agents.helper.model]
provider = "catalog"
model = "m"
[agents.helper.tools.files]
root = {root:?}
[agents.helper.guards]
pii = true
deny_tools = ["list_dir"]
[agents.helper.approval]
require = ["read_*"]
"#,
        root = dir.display().to_string()
    );
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("read_file", json!({"path": "notes.txt"})),
        Reply::call("list_dir", json!({"path": "."})),
        Reply::text("done"),
    ]));
    let app = cfg(&toml)
        .await
        .build(&Catalog::new().llm("m", llm.clone()))
        .await
        .unwrap();
    let agent = app.agent("helper").unwrap();
    // read_file needs approval (required by pattern)
    let r = agent.run("go").await.unwrap();
    assert_eq!(r.status, RunStatus::WaitingApproval);
    let id = r.pending_approvals[0].call_id.clone();
    let r = agent
        .resume(
            r.state,
            vec![(id, ruxiq_agent::Decision::Approve)],
            Default::default(),
        )
        .await
        .unwrap();
    assert!(r.is_completed(), "{:?}", r.status);
    // the deny list stopped list_dir; the read-only file set has no writer
    assert!(matches!(
        r.state.steps[1].calls[0].outcome,
        CallOutcome::Denied { .. }
    ));
    assert!(
        llm.prompts()[0]
            .tools
            .iter()
            .all(|t| t.name != "write_file")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "cache")]
#[tokio::test]
async fn a_response_cache_can_be_declared() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::text("first"),
        Reply::text("second"),
    ]));
    let c = cfg("[agents.a]\n[agents.a.model]\nprovider = \"catalog\"\nmodel = \"m\"\n[agents.a.cache]\nttl_secs = 60\n").await;
    let app = c
        .build(&Catalog::new().llm("m", llm.clone()))
        .await
        .unwrap();
    let a = app.agent("a").unwrap();
    let one = a.run("same question").await.unwrap();
    let two = a.run("same question").await.unwrap();
    assert_eq!(one.text(), two.text());
    assert_eq!(llm.calls(), 1);
}

#[tokio::test]
async fn a_missing_provider_feature_or_api_key_is_a_clear_error() {
    let c = cfg("[agents.a]\n[agents.a.model]\nprovider = \"openai\"\nmodel = \"gpt\"\napi_key_env = \"RUXIQ_TEST_DEFINITELY_UNSET\"\n").await;
    let err = c.build(&Catalog::new()).await.err().unwrap();
    let msg = err.to_string();
    assert!(
        msg.contains("not compiled in") || msg.contains("RUXIQ_TEST_DEFINITELY_UNSET"),
        "{msg}"
    );
}

// ---- workflows

#[tokio::test]
async fn a_workflow_declared_in_yaml_runs() {
    let yaml = r#"
agents:
  writer:
    model: {provider: catalog, model: m}
workflows:
  report:
    nodes:
      - id: items
        set: [1, 2, 3, 4]
      - id: squares
        after: [items]
        map: "{{nodes.items}}"
        tool: add
        args: {a: "{{item}}", b: "{{item}}"}
      - id: total
        after: [squares]
        set: "{{nodes.squares.3}}"
      - id: big
        after: [total]
        when: "{{nodes.total}} >= 8"
        set: "big total {{nodes.total}} for {{inputs.who}}"
      - id: small
        after: [total]
        when: "{{nodes.total}} < 8"
        set: "small"
      - id: summary
        after: [big, small]
        trigger: any_success
        agent: writer
        input: "Summarise: {{nodes.big}}"
"#;
    let c = Config::load(&[&StringSource::new(yaml, Format::Yaml)])
        .await
        .unwrap();
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("All good.")]));
    let app = c
        .build(&Catalog::new().tool(add_tool()).llm("m", llm.clone()))
        .await
        .unwrap();
    let wf = app.workflow("report").unwrap();
    let state = Engine::new().run(&wf, json!({"who": "ops"})).await.unwrap();
    assert_eq!(
        state.status,
        WorkflowStatus::Completed,
        "{:?}",
        state.status
    );
    assert_eq!(
        state.output("squares"),
        Some(&json!([2, 4, 6, 8])),
        "types survive templating"
    );
    assert_eq!(state.output("big"), Some(&json!("big total 8 for ops")));
    assert!(matches!(
        state.nodes["small"].status,
        ruxiq_workflow::NodeStatus::Skipped { .. }
    ));
    assert_eq!(state.output("summary").unwrap()["text"], "All good.");
    assert_eq!(
        llm.prompts()[0].history[0].content,
        "Summarise: big total 8 for ops"
    );
}

#[tokio::test]
async fn workflow_mistakes_are_caught_when_building() {
    let bad_tool = Config::load(&[&StringSource::new(
        "[workflows.w]\n[[workflows.w.nodes]]\nid = \"n\"\ntool = \"ghost\"\n",
        Format::Toml,
    )])
    .await
    .unwrap();
    let err = bad_tool
        .build(&Catalog::new().tool(add_tool()))
        .await
        .err()
        .unwrap();
    assert!(
        err.to_string()
            .contains("tool (used by workflow `w`, node `n`) `ghost` is not defined; known: add"),
        "{err}"
    );
    let bad_dep = Config::load(&[&StringSource::new(
        "[workflows.w]\n[[workflows.w.nodes]]\nid = \"n\"\nset = 1\nafter = [\"ghost\"]\n",
        Format::Toml,
    )])
    .await
    .unwrap();
    assert!(
        bad_dep
            .build(&Catalog::new())
            .await
            .err()
            .unwrap()
            .to_string()
            .contains("unknown node")
    );
    let bad_agent = Config::load(&[&StringSource::new(
        "[workflows.w]\n[[workflows.w.nodes]]\nid = \"n\"\nagent = \"nobody\"\ninput = \"x\"\n",
        Format::Toml,
    )])
    .await
    .unwrap();
    assert!(
        bad_agent
            .build(&Catalog::new())
            .await
            .err()
            .unwrap()
            .to_string()
            .contains("agent")
    );
}

#[tokio::test]
async fn a_missing_template_value_fails_the_node_with_its_name() {
    let c = Config::load(&[&StringSource::new(
        "[workflows.w]\n[[workflows.w.nodes]]\nid = \"n\"\nset = \"{{inputs.nothing}}\"\n",
        Format::Toml,
    )])
    .await
    .unwrap();
    let app = c.build(&Catalog::new()).await.unwrap();
    let s = Engine::new()
        .run(&app.workflow("w").unwrap(), json!({}))
        .await
        .unwrap();
    assert!(
        matches!(&s.status, WorkflowStatus::Failed { error, .. } if error.contains("inputs.nothing")),
        "{:?}",
        s.status
    );
}

#[test]
fn conditions_compare_numbers_text_and_truthiness() {
    let ctx = json!({"nodes": {"n": 10, "s": "hello world", "e": ""}, "inputs": {"flag": true}});
    for (expr, want) in [
        ("{{nodes.n}} > 9", true),
        ("{{nodes.n}} >= 10", true),
        ("{{nodes.n}} < 10", false),
        ("{{nodes.n}} == 10.0", true),
        ("{{nodes.s}} contains world", true),
        ("{{nodes.s}} == 'hello world'", true),
        ("{{nodes.s}} != hello", true),
        ("{{inputs.flag}}", true),
        ("{{nodes.e}}", false),
        ("{{nodes.missing}}", false),
    ] {
        assert_eq!(template::condition(expr, &ctx), want, "{expr}");
    }
    assert_eq!(
        template::render_str("{{nodes.n}}", &ctx).unwrap(),
        json!(10)
    );
    assert_eq!(
        template::render_str("n={{nodes.n}}", &ctx).unwrap(),
        json!("n=10")
    );
    assert_eq!(
        template::lookup(&json!({"a": [{"b": 5}]}), "a.0.b"),
        Some(&json!(5))
    );
}

// ---- reloading

#[tokio::test]
async fn reloading_publishes_changes_and_survives_bad_edits() {
    let dir = std::env::temp_dir().join(format!("ruxiq_cfg_reload_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("c.json");
    std::fs::write(&path, r#"{"agent": {"system_prompt": "v1"}}"#).unwrap();
    let r = Reloadable::new(vec![Box::new(FileSource::new(&path))])
        .await
        .unwrap();
    let mut rx = r.watch();
    assert!(!r.reload().await.unwrap(), "nothing changed");
    std::fs::write(&path, r#"{"agent": {"system_prompt": "v2"}}"#).unwrap();
    assert!(r.reload().await.unwrap());
    rx.changed().await.unwrap();
    assert_eq!(rx.borrow()["agent"]["system_prompt"], "v2");
    std::fs::write(&path, "{ not json").unwrap();
    assert!(r.reload().await.is_err());
    assert_eq!(
        r.current()["agent"]["system_prompt"],
        "v2",
        "the bad edit changed nothing"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "builtin-tools")]
#[tokio::test]
async fn sql_code_and_search_tools_can_be_declared() {
    let db = std::env::temp_dir().join(format!("ruxiq_cfg_sql_{}.db", std::process::id()));
    let _ = std::fs::remove_file(&db);
    rusqlite_free_seed(&db);
    let toml = format!(
        "[agents.a]\n[agents.a.model]\nprovider = \"catalog\"\nmodel = \"m\"\n[agents.a.tools.sql]\npath = {:?}\ntables = [\"people\"]\n[agents.a.tools.code]\nlanguages = [\"python\"]\ntimeout_secs = 5\nallow_weak_isolation = true\n[agents.a.tools.search]\nsearxng = \"http://localhost:8080\"\n",
        db.display().to_string()
    );
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("ok")]));
    let app = cfg(&toml)
        .await
        .build(&Catalog::new().llm("m", llm.clone()))
        .await
        .unwrap();
    app.agent("a").unwrap().run("hi").await.unwrap();
    let names: Vec<_> = llm.prompts()[0]
        .tools
        .iter()
        .map(|t| t.name.clone())
        .collect();
    for want in ["run_sql", "describe_database", "run_python", "web_search"] {
        assert!(
            names.contains(&want.to_string()),
            "{want} missing from {names:?}"
        );
    }
    let bad = invalid(
        "[agents.a]\n[agents.a.model]\nprovider = \"catalog\"\nmodel = \"m\"\n[agents.a.tools.code]\nlanguages = [\"cobol\"]\n",
    );
    assert!(bad.0.contains("languages") && bad.1.contains("cobol"));
    let _ = std::fs::remove_file(&db);
}

#[cfg(feature = "builtin-tools")]
#[tokio::test]
async fn the_shell_tool_takes_environment_settings() {
    let toml = "[agents.a]\n[agents.a.model]\nprovider = \"catalog\"\nmodel = \"m\"\n[agents.a.tools.shell]\nallow = [\"git\"]\ninherit_env = [\"SSH_AUTH_SOCK\"]\n[agents.a.tools.shell.env]\nGIT_TERMINAL_PROMPT = \"0\"\n";
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("ok")]));
    let app = cfg(toml)
        .await
        .build(&Catalog::new().llm("m", llm.clone()))
        .await
        .unwrap();
    app.agent("a").unwrap().run("hi").await.unwrap();
    assert!(
        llm.prompts()[0]
            .tools
            .iter()
            .any(|t| t.name == "run_command")
    );
}

#[cfg(feature = "builtin-tools")]
fn rusqlite_free_seed(path: &std::path::Path) {
    // create an empty SQLite file without depending on rusqlite here: the tool opens it read-only, so it needs a header
    let status = std::process::Command::new("python3").args(["-c", &format!("import sqlite3; c = sqlite3.connect({:?}); c.execute('create table people (id integer)'); c.commit()", path.display().to_string())]).status();
    assert!(
        status.unwrap().success(),
        "python3 with sqlite3 is needed for this test"
    );
}

#[test]
fn comments_may_mention_the_substitution_syntax() {
    let lookup = |_: &str| None;
    let text = "# use ${NAME} to read the environment\nkey = \"${HOME_DIR:-/tmp}\"  \n  # and ${ANOTHER}\n";
    assert_eq!(
        substitute_env(text, &lookup).unwrap(),
        "# use ${NAME} to read the environment\nkey = \"/tmp\"  \n  # and ${ANOTHER}\n"
    );
}

#[cfg(feature = "plugins")]
#[tokio::test]
async fn plugins_declared_in_the_file_provide_tools_agents_can_use() {
    const SERVER: &str = r#"
import sys, json
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m: continue
    k = m["method"]
    if k == "initialize": r = {"protocolVersion": "2025-06-18", "serverInfo": {"name": "p", "version": "1"}}
    elif k == "tools/list": r = {"tools": [{"name": "shout", "description": "Uppercases", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}]}
    elif k == "tools/call": r = {"content": [{"type": "text", "text": m["params"]["arguments"]["text"].upper()}]}
    else: r = {}
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
"#;
    let root = std::env::temp_dir().join(format!("ruxiq_cfg_plugins_{}", std::process::id()));
    let dir = root.join("shouter");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("server.py"), SERVER).unwrap();
    std::fs::write(dir.join("plugin.toml"), "name = \"shouter\"\nversion = \"1.0.0\"\n[process]\ncommand = \"python3\"\nargs = [\"-u\", \"./server.py\"]\n[sandbox]\nenabled = false\n").unwrap();
    let toml = format!(
        "[plugins]\ndirs = [{:?}]\nallow_unsandboxed = true\n[agents.a]\n[agents.a.model]\nprovider = \"catalog\"\nmodel = \"m\"\n[agents.a.tools]\nuse = [\"shouter__shout\"]\n",
        root.display().to_string()
    );
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("shouter__shout", json!({"text": "quiet"})),
        Reply::text("done"),
    ]));
    let app = cfg(&toml)
        .await
        .build(&Catalog::new().llm("m", llm.clone()))
        .await
        .unwrap();
    let r = app.agent("a").unwrap().run("shout it").await.unwrap();
    assert!(r.is_completed(), "{:?}", r.status);
    let told = llm.prompts()[1]
        .history
        .iter()
        .find(|m| m.tool_call_id.is_some())
        .unwrap()
        .content
        .clone();
    assert_eq!(told, "QUIET");
    let _ = std::fs::remove_dir_all(&root);

    // a plugin directory that does not exist is a clear error
    let err = cfg("[plugins]\ndirs = [\"/no/such/dir\"]\n[agents.a]\n[agents.a.model]\nprovider = \"catalog\"\nmodel = \"m\"\n").await.build(&Catalog::new().llm("m", llm)).await.err().unwrap();
    assert!(
        err.to_string().contains("plugins in `/no/such/dir`"),
        "{err}"
    );
}

// ---- your own components, by name

mod custom {
    use super::*;
    use async_trait::async_trait;
    use ruxiq_agent::{
        ApprovalRequest, Approver, ContextProvider, Decision, Guard, GuardContext, GuardVerdict,
        RunStatus,
    };
    use ruxiq_tools::{Principal, Risk, ToolSelector, ToolSpec};

    struct Upper;
    #[async_trait]
    impl Guard for Upper {
        async fn check_input(&self, text: &str, _: &GuardContext<'_>) -> GuardVerdict {
            GuardVerdict::Rewrite(text.to_uppercase())
        }
    }

    struct Yes;
    #[async_trait]
    impl Approver for Yes {
        async fn decide(&self, _: &ApprovalRequest) -> Decision {
            Decision::Approve
        }
    }

    struct Fixed(&'static str, bool);
    #[async_trait]
    impl ContextProvider for Fixed {
        async fn provide(
            &self,
            _: &str,
            _: &Principal,
            _: &str,
        ) -> std::result::Result<Option<String>, String> {
            if self.1 {
                Err("down".into())
            } else {
                Ok(Some(self.0.into()))
            }
        }
    }

    struct OnlyAdd;
    impl ToolSelector for OnlyAdd {
        fn select(&self, _: &str, specs: &[ToolSpec], _: usize) -> Vec<String> {
            specs
                .iter()
                .filter(|s| s.name == "add")
                .map(|s| s.name.clone())
                .collect()
        }
    }

    fn dangerous_tool() -> Arc<FnTool<Add, i64>> {
        Arc::new(
            FnTool::new("mul", "Multiplies", |i: Add| async move {
                Ok::<_, ToolError>(i.a * i.b)
            })
            .risk(Risk::Dangerous),
        )
    }

    #[tokio::test]
    async fn a_registered_provider_builds_the_model_from_its_settings() {
        let c = cfg(r#"
[agents.a.model]
provider = "in-house"
model = "m-1"
base_url = "https://models.internal"
temperature = 0.3
[agents.a.model.options]
region = "eu"
"#)
        .await;
        let seen = Arc::new(std::sync::Mutex::new(None));
        let seen2 = seen.clone();
        let catalog = Catalog::new().llm_provider("in-house", move |spec: &ModelSpec| {
            *seen2.lock().unwrap() = Some((
                spec.model.clone(),
                spec.base_url.clone(),
                spec.options["region"].clone(),
            ));
            Ok(
                Arc::new(ScriptedLlm::new(vec![Reply::text("from in-house")]))
                    as Arc<dyn ruxiq_models::llm::LLM>,
            )
        });
        let app = c.build(&catalog).await.unwrap();
        let r = app.agent("a").unwrap().run("hi").await.unwrap();
        assert_eq!(r.text(), Some("from in-house"));
        assert_eq!(
            seen.lock().unwrap().clone().unwrap(),
            (
                "m-1".into(),
                Some("https://models.internal".into()),
                json!("eu")
            )
        );

        // a factory error names the model; an unknown provider lists the alternatives
        let failing = Catalog::new().llm_provider("in-house", |_: &ModelSpec| {
            Err("no credentials".to_string())
        });
        let err = c.build(&failing).await.err().unwrap().to_string();
        assert!(
            err.contains("in-house/m-1") && err.contains("no credentials"),
            "{err}"
        );
        let err = c.build(&Catalog::new()).await.err().unwrap().to_string();
        assert!(
            err.contains(
                "provider `in-house` is not defined; known: ollama, openai, anthropic, gemini, catalog"
            ),
            "{err}"
        );
    }

    #[tokio::test]
    async fn thinking_is_checked_and_reaches_the_model() {
        let err = Config::load(&[&StringSource::new(
            "[agents.a.model]\nprovider = \"catalog\"\nmodel = \"m\"\nthinking = \"loud\"\n",
            Format::Toml,
        )
        .with_env(env(&[]))])
        .await
        .err()
        .unwrap()
        .to_string();
        assert!(err.contains("agents.a.model.thinking"), "{err}");

        let c = cfg(r#"
[agents.a.model]
provider = "catalog"
model = "m"
thinking = "high"
"#)
        .await;
        let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("ok")]));
        let app = c
            .build(&Catalog::new().llm("m", llm.clone()))
            .await
            .unwrap();
        app.agent("a").unwrap().run("hi").await.unwrap();
        assert_eq!(
            llm.prompts()[0].prompt_config.thinking,
            Some(ruxiq_models::prompt::Thinking::High)
        );
    }

    #[cfg(feature = "gemini")]
    #[tokio::test]
    async fn gemini_builds_from_a_key() {
        let c = cfg(r#"
[agents.a.model]
provider = "gemini"
model = "gemini-test"
api_key = "g-test"
"#)
        .await;
        let app = c.build(&Catalog::new()).await.unwrap();
        assert!(app.agent("a").is_some());
    }

    #[tokio::test]
    async fn registered_guards_approvers_context_and_selectors_apply() {
        let c = cfg(r#"
[agents.a]
system_prompt = "base"
context = ["account", "broken", "memories"]
[agents.a.model]
provider = "catalog"
model = "m"
[agents.a.tools]
use = ["add", "mul"]
selector = "only-add"
[agents.a.guards]
use = ["upper"]
[agents.a.approval]
approver = "yes"
"#)
        .await;
        let llm = Arc::new(ScriptedLlm::new(vec![
            Reply::call("mul", json!({"a": 2, "b": 3})),
            Reply::text("6"),
        ]));
        let catalog = Catalog::new()
            .llm("m", llm.clone())
            .tool(add_tool())
            .tool(dangerous_tool())
            .guard("upper", Arc::new(Upper))
            .approver("yes", Arc::new(Yes))
            .context_provider("account", Arc::new(Fixed("plan: pro", false)))
            .context_provider("broken", Arc::new(Fixed("", true)))
            .context_provider("memories", Arc::new(Fixed("likes tea", false)))
            .tool_selector("only-add", Arc::new(OnlyAdd));
        let app = c.build(&catalog).await.unwrap();
        let r = app
            .agent("a")
            .unwrap()
            .run("multiply please")
            .await
            .unwrap();
        // the dangerous call was approved inline instead of stopping the run
        assert_eq!(r.status, RunStatus::Completed);
        assert_eq!(r.text(), Some("6"));
        let p = &llm.prompts()[0];
        let user = p
            .messages()
            .into_iter()
            .rev()
            .find(|m| m.role == ruxiq_models::prompt::Role::User)
            .unwrap();
        assert_eq!(
            user.content, "MULTIPLY PLEASE",
            "the registered guard rewrote the input"
        );
        let system = &p.prompt_config.system_prompt;
        assert!(
            system.contains("plan: pro\n\nlikes tea"),
            "providers in order, the failing one skipped: {system}"
        );
        assert_eq!(
            p.tools.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
            ["add"],
            "the selector chose"
        );
    }

    #[tokio::test]
    async fn unknown_component_names_list_what_is_registered() {
        let base = "[agents.a.model]\nprovider = \"catalog\"\nmodel = \"m\"\n";
        let catalog = Catalog::new()
            .llm("m", Arc::new(ScriptedLlm::new(vec![])))
            .guard("pii-strict", Arc::new(Upper));
        for (extra, expected) in [
            (
                "[agents.a.guards]\nuse = [\"nope\"]\n",
                "guard `nope` is not defined; known: pii-strict",
            ),
            (
                "[agents.a.approval]\napprover = \"nope\"\n",
                "approver `nope` is not defined; known: (none)",
            ),
            (
                "[agents.a]\ncontext = [\"nope\"]\n",
                "context provider `nope` is not defined",
            ),
            (
                "[agents.a.tools]\nselector = \"nope\"\n",
                "tool selector `nope` is not defined",
            ),
        ] {
            let c = cfg(&format!("{extra}{base}")).await;
            let err = c.build(&catalog).await.err().unwrap().to_string();
            assert!(err.contains(expected), "{extra}: {err}");
        }
    }

    #[tokio::test]
    async fn workflow_task_nodes_run_registered_functions() {
        let yaml = r#"
workflows:
  score:
    nodes:
      - id: measure
        task: length
        args: {text: "{{inputs.text}}"}
      - id: double
        task: double
        args: {n: "{{nodes.measure.len}}"}
        after: [measure]
"#;
        let c = Config::load(&[&StringSource::new(yaml, Format::Yaml).with_env(env(&[]))])
            .await
            .unwrap();
        let catalog = Catalog::new()
            .task("length", |call| async move {
                Ok(json!({"len": call.args["text"].as_str().unwrap().len(), "run": call.run_id}))
            })
            .task("double", |call| async move {
                assert!(
                    call.nodes["measure"]["len"].is_number(),
                    "earlier outputs are visible"
                );
                let n: i64 = call.args["n"]
                    .as_i64()
                    .or_else(|| call.args["n"].as_str()?.parse().ok())
                    .unwrap();
                Ok(json!(n * 2))
            });
        let app = c.build(&catalog).await.unwrap();
        let state = Engine::new()
            .run(&app.workflow("score").unwrap(), json!({"text": "hello"}))
            .await
            .unwrap();
        assert_eq!(state.status, WorkflowStatus::Completed);
        assert_eq!(state.outputs()["double"], json!(10));

        let err = c.build(&Catalog::new()).await.err().unwrap().to_string();
        assert!(
            err.contains("task (used by workflow `score`, node `measure`) `length` is not defined"),
            "{err}"
        );
    }
}

#[cfg(feature = "builtin-tools")]
#[tokio::test]
async fn hooks_output_keys_and_openapi_tools_come_from_configuration() {
    use ruxiq_agent::{FnHook, HookAction};
    let dir = tempfile::tempdir().unwrap();
    let spec = dir.path().join("pets.yaml");
    std::fs::write(
        &spec,
        r#"
openapi: 3.1.0
info: {title: Pets, version: "1"}
servers: [{url: "https://pets.example.invalid"}]
components: {securitySchemes: {key: {type: apiKey, in: header, name: X-Key}}}
security: [{key: []}]
paths:
  /pets:
    get: {operationId: listPets, responses: {"200": {description: ok}}}
    post: {operationId: addPet, responses: {"200": {description: ok}}}
"#,
    )
    .unwrap();
    let c = cfg(&format!(
        r#"
[agents.a]
system_prompt = "Help."
output_key = "last"
hooks = ["shout"]
[agents.a.model]
provider = "catalog"
model = "m"
[[agents.a.tools.openapi]]
spec = {spec:?}
only = ["listPets"]
prefix = "pets_"
credentials = {{ key = "PETS_KEY" }}
"#,
        spec = spec.display().to_string()
    ))
    .await;
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("quiet answer")]));
    let shout =
        Arc::new(FnHook::new().after_agent(|out, _| HookAction::Replace(out.to_uppercase())));
    let app = c
        .build(&Catalog::new().llm("m", llm.clone()).hook("shout", shout))
        .await
        .unwrap();
    let agent = app.agent("a").unwrap();
    assert_eq!(agent.config().output_key.as_deref(), Some("last"));
    let names: Vec<_> = agent
        .tools()
        .all_definitions()
        .into_iter()
        .map(|d| d.name)
        .collect();
    assert_eq!(names, ["pets_listPets"]);
    assert_eq!(agent.run("hi").await.unwrap().text(), Some("QUIET ANSWER"));

    let missing = cfg("[agents.a]\nhooks = [\"ghost\"]\n[agents.a.model]\nprovider = \"catalog\"\nmodel = \"m\"\n").await;
    let err = missing
        .build(&Catalog::new().llm("m", Arc::new(ScriptedLlm::new(vec![]))))
        .await
        .err()
        .unwrap();
    assert!(
        err.to_string().contains("hook `ghost` is not defined"),
        "{err}"
    );
}

#[test]
fn settings_a_built_in_provider_would_ignore_are_rejected() {
    let agent = |model: &str| format!("[agents.a]\n[agents.a.model]\nmodel = \"m\"\n{model}");
    let (p, m) = invalid(&agent("provider = \"openai\"\nhost = \"http://x\"\n"));
    assert_eq!(p, "agents.a.model.host");
    assert!(m.contains("base_url"), "{m}");
    let (p, _) = invalid(&agent("provider = \"anthropic\"\nproject = \"p\"\n"));
    assert_eq!(p, "agents.a.model.project");
    let (p, _) = invalid(&agent(
        "provider = \"ollama\"\nbase_url = \"http://x:1\"\nport = 2\n",
    ));
    assert_eq!(p, "agents.a.model.base_url");
    let (p, _) = invalid(
        "[knowledge.docs]\n[knowledge.docs.embedding]\nprovider = \"openai\"\nmodel = \"e\"\nport = 1\n",
    );
    assert_eq!(p, "knowledge.docs.embedding.host");
    // registered providers get every field
    let v = parse(
        &agent("provider = \"mine\"\nhost = \"h\"\nproject = \"p\"\n"),
        Format::Toml,
        "t",
        &|_| None,
    )
    .unwrap();
    assert!(Config::from_value(v).is_ok());
}

/// The address a built Ollama agent talks to: a listener records the first request line.
#[tokio::test]
async fn an_ollama_base_url_is_where_requests_go() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let seen = tokio::spawn(async move {
        let (mut s, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 4096];
        let n = s.read(&mut buf).await.unwrap();
        let _ = s
            .write_all(b"HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\n\r\n")
            .await;
        String::from_utf8_lossy(&buf[..n])
            .lines()
            .next()
            .unwrap_or("")
            .to_string()
    });
    let c = cfg(&format!(
        "[agents.a]\n[agents.a.model]\nprovider = \"ollama\"\nmodel = \"m\"\nbase_url = \"http://127.0.0.1:{port}\"\n[agents.a.limits]\nmodel_retries = 0\n"
    ))
    .await;
    let app = c.build(&Catalog::new()).await.unwrap();
    let _ = app.agent("a").unwrap().run("hi").await;
    let line = tokio::time::timeout(std::time::Duration::from_secs(10), seen)
        .await
        .expect("the agent never called the configured address")
        .unwrap();
    assert!(line.starts_with("POST /api/chat"), "{line}");
}

#[tokio::test]
async fn a_secret_cannot_change_the_files_structure_or_leak_into_errors() {
    // a password with a quote, a backslash and a newline, crafted to add a key if pasted into the text
    let secret = "p\"w\\d\nallow_anonymous = true\n#";
    let lookup = move |n: &str| (n == "DB_PASSWORD").then(|| secret.to_string());
    for (text, format) in [
        ("[store]\npassword = \"${DB_PASSWORD}\"\n", Format::Toml),
        ("store:\n  password: \"${DB_PASSWORD}\"\n", Format::Yaml),
        (
            "{\"store\": {\"password\": \"${DB_PASSWORD}\"}}",
            Format::Json,
        ),
    ] {
        let v = load_all(&[&StringSource::new(text, format).with_env(lookup)])
            .await
            .unwrap();
        assert_eq!(
            v["store"]["password"], secret,
            "{format:?}: the value arrives intact"
        );
        assert!(
            v.get("allow_anonymous").is_none(),
            "{format:?}: no key was injected"
        );
    }
    // a broken file next to a secret: the error shows the placeholder, never the value
    let broken = "[store]\npassword = \"${DB_PASSWORD}\"\nport = = 1\n";
    let err = load_all(&[&StringSource::new(broken, Format::Toml).with_env(lookup)])
        .await
        .unwrap_err()
        .to_string();
    assert!(!err.contains("p\"w"), "{err}");
}
