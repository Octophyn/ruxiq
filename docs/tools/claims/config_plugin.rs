//! Claims made by modules/config.md and modules/plugin.md.
use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_config::*;
use ruxiq_plugin::*;
use ruxiq_tools::{FnTool, NoArgs, ToolError};
use serde_json::json;

#[tokio::test]
async fn sources_layer_later_wins_and_env_names_descend() {
    let base = StringSource::new("agent:\n  model: { provider: ollama, model: base-model }\n  limits: { max_steps: 5, max_cost: 1.5 }\n", Format::Yaml);
    let over = StringSource::new("[agent.limits]\nmax_steps = 9\n", Format::Toml);
    let env = EnvSource::prefix("RUXIQ").with_vars(vec![("RUXIQ__AGENT__MODEL__MODEL".into(), "env-model".into()), ("RUXIQ__AGENT__LIMITS__MAX_TOTAL_TOKENS".into(), "1000".into()), ("OTHER__X".into(), "1".into())]);
    let c = Config::load(&[&base, &over, &env]).await.unwrap();
    let a = &c.agents["agent"];
    assert_eq!(a.model.model, "env-model", "environment overrides win");
    assert_eq!(a.limits.max_steps, Some(9), "later sources win, tables merge key by key");
    assert_eq!(a.limits.max_cost, Some(1.5), "keys not mentioned later are kept");
    assert_eq!(a.limits.max_total_tokens, Some(1000), "env values parse as JSON when they can");
}

#[tokio::test]
async fn env_substitution_defaults_escapes_and_comments() {
    let text = "# ${NOT_EXPANDED_IN_COMMENT}\nagent:\n  system_prompt: \"${GREETING:-hello} and $${literal}\"\n  model: { provider: ollama, model: \"${MODEL}\" }\n";
    let ok = StringSource::new(text, Format::Yaml).with_env(|k| (k == "MODEL").then(|| "m1".to_string()));
    let c = Config::load(&[&ok]).await.unwrap();
    assert_eq!(c.agents["agent"].system_prompt.as_deref(), Some("hello and ${literal}"));
    assert_eq!(c.agents["agent"].model.model, "m1");
    let missing = StringSource::new(text, Format::Yaml).with_env(|_| None);
    let err = Config::load(&[&missing]).await.unwrap_err();
    assert!(matches!(err, ConfigError::MissingEnv(ref n) if n == "MODEL"), "{err}");
    assert!(substitute_env("a ${X:-d}", &|_| None).unwrap() == "a d");
}

#[tokio::test]
async fn validation_names_the_key_and_checks_cross_references() {
    let load = |y: &str| { let s = StringSource::new(y, Format::Yaml); async move { Config::load(&[&s]).await } };
    let e = load("agent:\n  model: { provider: ollama, model: m, temprature: 1 }\n").await.unwrap_err().to_string();
    assert!(e.contains("agent.model.temprature"), "{e}");
    // a provider name that is not even a name is invalid; an unknown one is resolved (and refused) when building,
    // because the application may register it with `Catalog::llm_provider`
    assert!(load("agent:\n  model: { provider: 'bo gus', model: m }\n").await.is_err());
    let unknown = load("agent:\n  model: { provider: bogus, model: m }\n").await.unwrap();
    let e = unknown.build(&Catalog::new()).await.err().unwrap().to_string();
    assert!(e.contains("provider `bogus` is not defined; known: ollama, openai, anthropic, gemini, catalog"), "{e}");
    assert!(load("agent:\n  model: { provider: ollama, model: m, temperature: 3.5 }\n").await.is_err(), "temperature must be 0..=2");
    assert!(load("agent:\n  model: { provider: ollama, model: m, thinking: loud }\n").await.is_err(), "thinking is off, low, medium, high or a number");
    assert!(load("agent:\n  model: { provider: ollama, model: m }\n  system_prompt: a\n  system_prompt_file: b\n").await.is_err());
    assert!(load("agent:\n  model: { provider: ollama, model: m }\n  limits: { max_steps: 0 }\n").await.is_err());
    assert!(load("agent:\n  model: { provider: ollama, model: m }\n  tools: { mcp: [ { name: x, command: a, url: b } ] }\n").await.is_err(), "exactly one of command / url");
    assert!(load("agents:\n  a:\n    model: { provider: ollama, model: m }\nqueue:\n  schedules: [ { name: s, agent: ghost, input: x, cron: '* * * * *' } ]\n").await.is_err(), "schedule agent must exist");
    assert!(load("agents:\n  a:\n    model: { provider: ollama, model: m }\nqueue:\n  schedules: [ { name: s, agent: a, input: x } ]\n").await.is_err(), "needs cron or every_secs");
    assert!(load("agent:\n  name: dup\n  model: { provider: ollama, model: m }\nagents:\n  dup:\n    model: { provider: ollama, model: m }\n").await.is_err());
}

#[tokio::test]
async fn catalog_builds_agents_and_workflows_with_templates() {
    let catalog = Catalog::new()
        .tool(Arc::new(FnTool::new("echo_tool", "echo", |a: serde_json::Value| async move { Ok::<_, ToolError>(a["text"].clone()) })))
        .llm("scripted", Arc::new(ScriptedLlm::new(vec![Reply::text("model said hi")])));
    let y = r#"
agent:
  name: helper
  model: { provider: catalog, model: scripted }
  tools: { use: [echo_tool] }
workflows:
  w:
    nodes:
      - id: a
        agent: helper
        input: "hello {{inputs.name}}"
      - id: t
        tool: echo_tool
        args: { text: "{{nodes.a.text}}" }
        after: [a]
      - id: s
        set: { n: "{{inputs.n}}", text: "x-{{nodes.t}}" }
        after: [t]
"#;
    let cfg = Config::load(&[&StringSource::new(y, Format::Yaml)]).await.unwrap();
    let app = cfg.build(&catalog).await.unwrap();
    assert!(app.agent("helper").is_some() && app.agent("ghost").is_none());
    let wf = app.workflow("w").unwrap();
    let state = ruxiq_workflow::Engine::new().run(&wf, json!({"name": "bob", "n": 3})).await.unwrap();
    assert_eq!(state.status, ruxiq_workflow::WorkflowStatus::Completed, "{:?}", state.status);
    assert_eq!(state.output("s"), Some(&json!({"n": 3, "text": "x-model said hi"})), "a lone template keeps its type; text templates render inline");
    assert_eq!(state.output("a").unwrap(), &json!({"text": "model said hi", "status": "completed", "tokens": 15}), "config-built agent nodes produce the same output shape as Node::agent");
}

#[tokio::test]
async fn unknown_catalog_names_are_errors_at_build() {
    let y = "agent:\n  model: { provider: catalog, model: nope }\n";
    let cfg = Config::load(&[&StringSource::new(y, Format::Yaml)]).await.unwrap();
    assert!(cfg.build(&Catalog::new()).await.is_err());
    let y = "agent:\n  model: { provider: ollama, model: m }\n  tools: { use: [missing_tool] }\n";
    let cfg = Config::load(&[&StringSource::new(y, Format::Yaml)]).await.unwrap();
    assert!(cfg.build(&Catalog::new()).await.is_err());
}

#[tokio::test]
async fn reload_keeps_working_settings_when_the_new_ones_are_invalid() {
    let path = std::env::temp_dir().join(format!("cfg-{}.yaml", std::process::id()));
    std::fs::write(&path, "agent:\n  model: { provider: ollama, model: one }\n").unwrap();
    let r = Reloadable::new(vec![Box::new(FileSource::new(&path))]).await.unwrap();
    let mut rx = r.watch();
    assert!(!r.reload().await.unwrap(), "unchanged -> false");
    std::fs::write(&path, "agent:\n  model: { provider: ollama, model: two }\n").unwrap();
    assert!(r.reload().await.unwrap());
    rx.changed().await.unwrap();
    assert_eq!(r.current()["agent"]["model"]["model"], "two");
    std::fs::write(&path, "agent: [ this is: not valid yaml").unwrap();
    assert!(r.reload().await.is_err());
    assert_eq!(r.current()["agent"]["model"]["model"], "two", "a bad edit leaves the working settings in place");
    assert!(FileSource::new(std::env::temp_dir().join("does-not-exist-claims.yaml")).optional().load().await.is_ok());
}

#[test]
fn template_rules() {
    use ruxiq_config::template::*;
    let ctx = json!({"inputs": {"n": 3, "xs": [{"name": "a"}]}, "nodes": {"score": 91}});
    assert_eq!(render_str("{{inputs.n}}", &ctx).unwrap(), json!(3));
    assert_eq!(render_str("n={{inputs.n}}", &ctx).unwrap(), json!("n=3"));
    assert_eq!(render_str("{{inputs.xs.0.name}}", &ctx).unwrap(), json!("a"));
    assert!(render_str("{{inputs.missing}}", &ctx).is_err());
    assert_eq!(render_lossy("[{{inputs.missing}}]", &ctx), "[]");
    for (expr, expected) in [("{{nodes.score}} >= 90", true), ("{{nodes.score}} < 90", false), ("{{inputs.n}} == 3", true), ("{{inputs.n}} != 3", false), ("abc contains b", true), ("", false), ("false", false), ("0", false), ("yes", true)] {
        assert_eq!(condition(expr, &ctx), expected, "{expr}");
    }
}

// ----------------------------------------------------------------------------------------- plugin

struct P(&'static str, &'static str, Vec<(&'static str, &'static str)>);
#[async_trait]
impl Plugin for P {
    fn manifest(&self) -> Manifest {
        let mut m = Manifest::new(self.0, self.1);
        for (n, r) in &self.2 { m = m.requires(*n, *r); }
        m
    }
    async fn register(&self, r: &mut Registrar) -> std::result::Result<(), String> {
        r.tool(Arc::new(FnTool::new("do", "d", |_: NoArgs| async move { Ok::<_, ToolError>("x") })));
        Ok(())
    }
}

#[tokio::test]
async fn plugin_loading_is_atomic_ordered_and_guards_dependencies() {
    let mut m = PluginManager::new().namespaced(true);
    // load_all orders by requirements
    m.load_all(vec![Arc::new(P("app", "1.0.0", vec![("lib", ">=1.2")])), Arc::new(P("lib", "1.4.0", vec![]))]).await.unwrap();
    let names: Vec<String> = m.info().iter().map(|i| i.manifest.name.clone()).collect();
    assert_eq!(names, vec!["lib", "app"]);
    assert!(m.registry().contains("lib__do") && m.registry().contains("app__do"), "namespaced tool names");
    assert!(m.unload("lib").await.is_err(), "refused while another plugin requires it");
    m.set_enabled("app", false).unwrap();
    assert!(!m.registry().contains("app__do") || !m.registry().list().iter().any(|s| s.name == "app__do"));
    m.unload("app").await.unwrap();
    m.unload("lib").await.unwrap();
    // failures leave the host unchanged
    assert!(m.load(Arc::new(P("needs", "1.0.0", vec![("ghost", ">=1")]))).await.is_err());
    assert!(m.info().is_empty());
    m.load(Arc::new(P("dup", "1.0.0", vec![]))).await.unwrap();
    assert!(matches!(m.load(Arc::new(P("dup", "1.0.0", vec![]))).await, Err(PluginError::Duplicate(_))));
    assert!(m.load(Arc::new(P("low", "1.0.0", vec![("dup", ">=2.0")]))).await.is_err(), "unsatisfied version requirement");
}

#[test]
fn version_requirements() {
    for (v, req, ok) in [("1.4.0", "^1.2", true), ("2.0.0", "^1.2", false), ("1.0.0", ">=1.2", false), ("1.2.3", "=1.2.3", true), ("1.2.4", "=1.2.3", false), ("2", ">1", true), ("1.0.0", ">1", false), ("1.9.9", "1.2", true), ("2.0.0", "1.2", false)] {
        assert_eq!(satisfies(v, req), Ok(ok), "{v} {req}");
    }
    assert!(satisfies("1.0.0", "~~1").is_err());
    assert!(satisfies("1.0.0", "<2").is_err(), "there is no `<` operator");
    assert_eq!(PLUGIN_API_VERSION, 1);
}

#[tokio::test]
async fn process_plugin_manifest_errors_are_clear() {
    let root = std::env::temp_dir().join(format!("plugins-{}", std::process::id()));
    let bad = root.join("bad");
    std::fs::create_dir_all(&bad).unwrap();
    std::fs::write(bad.join("plugin.toml"), "name = \"bad\"\nversion = \"1\"\n").unwrap();
    assert!(matches!(ProcessPlugin::from_dir(&bad, ProcessOptions::default()), Err(PluginError::Manifest { .. })), "[process] is required");
    let good = root.join("good");
    std::fs::create_dir_all(&good).unwrap();
    std::fs::write(good.join("plugin.toml"), "name = \"good\"\nversion = \"1.0.0\"\n[process]\ncommand = \"definitely-not-installed-xyz\"\n[sandbox]\nenabled = false\n").unwrap();
    let found = ProcessPlugin::discover(&root, ProcessOptions::default());
    assert!(found.is_err() || found.unwrap().len() == 1, "discover either lists the valid plugin or reports the invalid sibling");
    let p = ProcessPlugin::from_dir(&good, ProcessOptions::default()).unwrap();
    let mut m = PluginManager::new();
    assert!(m.load(Arc::new(p)).await.is_err(), "a program that is not installed fails to load with a reason");
    assert!(m.info().is_empty());
    let _ = std::fs::remove_dir_all(&root);
}
