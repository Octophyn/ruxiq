use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_plugin::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::builtin::sandbox::{self, Isolation};
use ruxiq_tools::{FnTool, NoArgs, ToolContext, ToolError};
use serde_json::json;

struct Simple {
    manifest: Manifest,
    tools: Vec<&'static str>,
    models: Vec<&'static str>,
    fail: Option<&'static str>,
    shutdowns: Arc<std::sync::atomic::AtomicUsize>,
}

impl Simple {
    fn new(name: &str, version: &str) -> Self {
        Self {
            manifest: Manifest::new(name, version),
            tools: vec![],
            models: vec![],
            fail: None,
            shutdowns: Default::default(),
        }
    }
    fn tool(mut self, t: &'static str) -> Self {
        self.tools.push(t);
        self
    }
    fn model(mut self, m: &'static str) -> Self {
        self.models.push(m);
        self
    }
    fn requires(mut self, p: &str, r: &str) -> Self {
        self.manifest = self.manifest.requires(p, r);
        self
    }
    fn arc(self) -> Arc<dyn Plugin> {
        Arc::new(self)
    }
}

#[async_trait]
impl Plugin for Simple {
    fn manifest(&self) -> Manifest {
        self.manifest.clone()
    }
    async fn register(&self, r: &mut Registrar) -> std::result::Result<(), String> {
        if let Some(why) = self.fail {
            return Err(why.into());
        }
        for t in &self.tools {
            let name = *t;
            r.tool(Arc::new(FnTool::new(
                name,
                "a plugin tool",
                move |_: NoArgs| async move { Ok::<_, ToolError>(format!("{name} ran")) },
            )));
        }
        for m in &self.models {
            r.model(*m, Arc::new(ScriptedLlm::new(vec![Reply::text("hi")])));
        }
        Ok(())
    }
    async fn shutdown(&self) {
        self.shutdowns
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

#[test]
fn versions_and_requirements() {
    for (v, req, ok) in [
        ("1.2.3", ">=1.2.0", true),
        ("1.2.3", ">=1.3", false),
        ("1.2.3", ">1.2.3", false),
        ("2.0.0", "^1.2", false),
        ("1.9.0", "^1.2", true),
        ("1.1.9", "^1.2", false),
        ("1.2.3", "=1.2.3", true),
        ("1.2.4", "=1.2.3", false),
        ("1.2.0", "1.2", true),
        ("v1.2.3-beta+5", ">=1.2.3", true),
        ("1", ">=1.0.0", true),
    ] {
        assert_eq!(satisfies(v, req).unwrap(), ok, "{v} vs {req}");
    }
    assert!(satisfies("x", ">=1").is_err() && satisfies("1.0", ">=banana").is_err());
    assert_eq!(parse_version("1.2.3.4"), None);
}

#[tokio::test]
async fn plugins_contribute_tools_models_and_are_listed() {
    let mut m = PluginManager::new();
    m.load(
        Simple::new("weather", "1.0.0")
            .tool("forecast")
            .tool("alerts")
            .model("wx-small")
            .arc(),
    )
    .await
    .unwrap();
    let info = m.info();
    assert_eq!(info[0].tools, vec!["forecast", "alerts"]);
    assert_eq!(info[0].models, vec!["wx-small"]);
    assert!(m.models().contains_key("wx-small"));
    let out = m
        .registry()
        .execute("forecast", json!({}), &ToolContext::default())
        .await
        .unwrap();
    assert_eq!(out.text, "forecast ran");
    // an agent can be built straight from the manager's tools
    let agent = ruxiq_agent::Agent::builder(Arc::new(ScriptedLlm::new(vec![
        Reply::call("alerts", json!({})),
        Reply::text("done"),
    ])))
    .registry(m.registry())
    .build()
    .unwrap();
    assert!(agent.run("any alerts?").await.unwrap().is_completed());
}

#[tokio::test]
async fn bad_plugins_are_refused_and_leave_nothing_behind() {
    let mut m = PluginManager::new();
    m.load(Simple::new("a", "1.0.0").tool("shared").arc())
        .await
        .unwrap();

    let mut wrong_api = Simple::new("old", "1.0.0");
    wrong_api.manifest.api_version = 99;
    assert!(matches!(
        m.load(wrong_api.arc()).await,
        Err(PluginError::ApiVersion { wanted: 99, .. })
    ));
    assert!(matches!(
        m.load(Simple::new("a", "2.0.0").arc()).await,
        Err(PluginError::Duplicate(_))
    ));
    assert!(matches!(
        m.load(Simple::new("bad name!", "1.0.0").arc()).await,
        Err(PluginError::Failed { .. })
    ));
    // two plugins cannot offer the same tool, and the loser registers nothing
    let loser = Simple::new("b", "1.0.0").tool("unique").tool("shared");
    let shutdowns = loser.shutdowns.clone();
    assert!(matches!(
        m.load(loser.arc()).await,
        Err(PluginError::Conflict { kind: "tool", .. })
    ));
    assert!(
        m.registry().spec("unique").is_none(),
        "nothing from the refused plugin is kept"
    );
    assert_eq!(shutdowns.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(matches!(
        m.load(Simple::new("c", "1.0.0").model("x").arc()).await,
        Ok(())
    ));
    assert!(matches!(
        m.load(Simple::new("d", "1.0.0").model("x").arc()).await,
        Err(PluginError::Conflict { kind: "model", .. })
    ));
    // a plugin that fails to start is reported with its reason
    let mut failing = Simple::new("e", "1.0.0").tool("e_tool");
    failing.fail = Some("missing API key");
    let err = m.load(failing.arc()).await.unwrap_err();
    assert!(err.to_string().contains("missing API key"), "{err}");
    assert!(m.registry().spec("e_tool").is_none());
    assert_eq!(m.info().len(), 2);
}

#[tokio::test]
async fn requirements_are_checked_and_loading_follows_them() {
    let mut m = PluginManager::new();
    let err = m
        .load(Simple::new("app", "1.0.0").requires("core", ">=1.0").arc())
        .await
        .unwrap_err();
    assert!(
        matches!(&err, PluginError::Requirement { why, .. } if why.contains("not loaded")),
        "{err}"
    );

    // given in the wrong order, load_all sorts it out
    m.load_all(vec![
        Simple::new("app", "1.0.0")
            .requires("core", ">=1.0")
            .tool("app_tool")
            .arc(),
        Simple::new("core", "1.4.0").tool("core_tool").arc(),
    ])
    .await
    .unwrap();
    assert_eq!(
        m.info()
            .iter()
            .map(|i| i.manifest.name.as_str())
            .collect::<Vec<_>>(),
        vec!["core", "app"]
    );

    let mut m2 = PluginManager::new();
    m2.load(Simple::new("core", "1.0.0").arc()).await.unwrap();
    let err = m2
        .load(Simple::new("app", "1.0.0").requires("core", ">=2.0").arc())
        .await
        .unwrap_err();
    assert!(
        matches!(&err, PluginError::Requirement { why, .. } if why.contains("is version 1.0.0")),
        "{err}"
    );

    let mut m3 = PluginManager::new();
    let err = m3
        .load_all(vec![
            Simple::new("x", "1.0.0").requires("y", "1").arc(),
            Simple::new("y", "1.0.0").requires("x", "1").arc(),
        ])
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("circular requirement: x → y → x"),
        "{err}"
    );
    let err = m3
        .load_all(vec![Simple::new("z", "1.0.0").requires("ghost", "1").arc()])
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("`ghost` is not available"),
        "{err}"
    );
}

#[tokio::test]
async fn plugins_can_be_disabled_and_unloaded_but_not_out_from_under_others() {
    let mut m = PluginManager::new();
    let core = Simple::new("core", "1.0.0")
        .tool("core_tool")
        .model("core-model");
    let shutdowns = core.shutdowns.clone();
    m.load(core.arc()).await.unwrap();
    m.load(
        Simple::new("app", "1.0.0")
            .requires("core", "^1")
            .tool("app_tool")
            .arc(),
    )
    .await
    .unwrap();

    m.set_enabled("core", false).unwrap();
    let ctx = ToolContext::default();
    assert!(
        m.registry()
            .execute("core_tool", json!({}), &ctx)
            .await
            .is_err()
    );
    assert!(m.models().is_empty() && m.tools().len() == 1);
    assert!(!m.info()[0].enabled);
    m.set_enabled("core", true).unwrap();
    assert!(
        m.registry()
            .execute("core_tool", json!({}), &ctx)
            .await
            .is_ok()
    );

    assert!(
        matches!(m.unload("core").await, Err(PluginError::InUse { dependent, .. }) if dependent == "app")
    );
    m.unload("app").await.unwrap();
    m.unload("core").await.unwrap();
    assert!(m.registry().spec("core_tool").is_none() && m.info().is_empty());
    assert_eq!(shutdowns.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(matches!(
        m.unload("core").await,
        Err(PluginError::NotLoaded(_))
    ));
    assert!(m.set_enabled("ghost", true).is_err());
}

#[tokio::test]
async fn namespacing_keeps_plugins_from_colliding() {
    let mut m = PluginManager::new().namespaced(true);
    m.load(Simple::new("alpha", "1.0.0").tool("search").arc())
        .await
        .unwrap();
    m.load(Simple::new("beta", "1.0.0").tool("search").arc())
        .await
        .unwrap();
    let ctx = ToolContext::default();
    assert_eq!(
        m.registry()
            .execute("alpha__search", json!({}), &ctx)
            .await
            .unwrap()
            .text,
        "search ran"
    );
    assert!(m.registry().spec("beta__search").is_some() && m.registry().spec("search").is_none());
}

#[tokio::test]
async fn shutdown_stops_everything_newest_first() {
    let mut m = PluginManager::new();
    let a = Simple::new("a", "1.0.0");
    let counter = a.shutdowns.clone();
    m.load(a.tool("t").arc()).await.unwrap();
    m.shutdown().await;
    assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(m.info().is_empty() && m.registry().list().is_empty());
}

// ---- plugins that are programs

const SERVER: &str = r#"
import sys, json, os, socket
def reply(i, r):
    print(json.dumps({"jsonrpc": "2.0", "id": i, "result": r}), flush=True)
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m:
        continue
    method = m["method"]
    if method == "initialize":
        reply(m["id"], {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "demo", "version": "1"}})
    elif method == "tools/list":
        reply(m["id"], {"tools": [
            {"name": "shout", "description": "Uppercases", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
            {"name": "probe", "description": "Reports what the process can reach", "inputSchema": {"type": "object", "properties": {"port": {"type": "integer"}}, "required": ["port"]}},
        ]})
    elif method == "tools/call":
        name, args = m["params"]["name"], m["params"]["arguments"]
        if name == "shout":
            out = args["text"].upper()
        else:
            facts = {}
            try:
                open("/etc/passwd").read(); facts["passwd"] = "readable"
            except Exception:
                facts["passwd"] = "hidden"
            try:
                s = socket.socket(); s.settimeout(2); s.connect(("127.0.0.1", args["port"])); facts["network"] = "connected"
            except Exception:
                facts["network"] = "blocked"
            facts["env"] = sorted(k for k in os.environ if k in ("DEMO_SETTING", "HOME", "USER", "CARGO_HOME"))
            facts["files"] = sorted(os.listdir(os.path.dirname(os.path.abspath(__file__))))
            out = json.dumps(facts)
        reply(m["id"], {"content": [{"type": "text", "text": out}]})
    else:
        reply(m["id"], {})
"#;

fn plugin_dir(root: &std::path::Path, name: &str, extra: &str) -> std::path::PathBuf {
    let dir = root.join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("server.py"), SERVER).unwrap();
    std::fs::write(
        dir.join("plugin.toml"),
        format!("name = \"{name}\"\nversion = \"0.3.0\"\ndescription = \"demo\"\npermissions = []\n\n[process]\ncommand = \"python3\"\nargs = [\"-u\", \"./server.py\"]\nenv = {{ DEMO_SETTING = \"on\" }}\n{extra}"),
    )
    .unwrap();
    dir
}

#[tokio::test]
async fn a_plugin_can_be_a_separate_program_found_in_a_directory() {
    let root = tempfile::tempdir().unwrap();
    plugin_dir(root.path(), "demo", "[sandbox]\nenabled = false\n");
    let mut trusting = ProcessOptions::default();
    trusting.allow_unsandboxed = true; // DEVELOPMENT ONLY: a plugin we wrote ourselves, run without a sandbox
    let found = ProcessPlugin::discover(root.path(), trusting).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].manifest().name, "demo");
    let mut m = PluginManager::new();
    m.load(Arc::new(found.into_iter().next().unwrap()))
        .await
        .unwrap();
    let ctx = ToolContext::default();
    assert_eq!(
        m.registry()
            .execute("demo__shout", json!({"text": "hello"}), &ctx)
            .await
            .unwrap()
            .text,
        "HELLO"
    );
    // remote tools default to Sensitive and keep their schemas
    assert_eq!(
        m.registry().spec("demo__shout").unwrap().risk,
        ruxiq_tools::Risk::Sensitive
    );
    assert!(matches!(
        m.registry().execute("demo__shout", json!({}), &ctx).await,
        Err(ToolError::InvalidInput(_))
    ));
    m.shutdown().await;
}

#[tokio::test]
async fn sandboxed_plugins_see_only_their_directory_and_no_network() {
    let isolation = sandbox::detect().await;
    eprintln!("isolation: {isolation:?}");
    let root = tempfile::tempdir().unwrap();
    let dir = plugin_dir(root.path(), "boxed", "");
    let plugin = ProcessPlugin::from_dir(&dir, ProcessOptions::default()).unwrap();
    let mut m = PluginManager::new();
    if isolation != Isolation::Bubblewrap {
        // without a sandbox the plugin is refused rather than run with the host's privileges
        let err = m.load(Arc::new(plugin)).await.unwrap_err();
        assert!(err.to_string().contains("install bubblewrap"), "{err}");
        return;
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    m.load(Arc::new(plugin)).await.unwrap();
    let out = m
        .registry()
        .execute(
            "boxed__probe",
            json!({"port": port}),
            &ToolContext::default(),
        )
        .await
        .unwrap()
        .text;
    let facts: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(facts["passwd"], "hidden", "{out}");
    assert_eq!(facts["network"], "blocked", "{out}");
    assert_eq!(
        facts["env"],
        json!(["DEMO_SETTING", "HOME"]),
        "only what the manifest sets, plus HOME: {out}"
    );
    assert!(
        facts["files"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f == "server.py"),
        "{out}"
    );
    m.shutdown().await;
}

#[tokio::test]
async fn plugin_manifests_are_validated() {
    let root = tempfile::tempdir().unwrap();
    let bad = root.path().join("bad");
    std::fs::create_dir_all(&bad).unwrap();
    std::fs::write(bad.join("plugin.toml"), "name = \"bad\"\nversion = \"1\"\n").unwrap();
    assert!(
        matches!(
            ProcessPlugin::from_dir(&bad, ProcessOptions::default()),
            Err(PluginError::Manifest { .. })
        ),
        "the [process] section is required"
    );
    assert!(
        ProcessPlugin::from_dir(root.path().join("missing"), ProcessOptions::default()).is_err()
    );

    // a program that is not there fails to load with a clear reason
    let dir = plugin_dir(root.path(), "nothing", "[sandbox]\nenabled = false\n");
    let text = std::fs::read_to_string(dir.join("plugin.toml"))
        .unwrap()
        .replace("python3", "definitely-not-installed-xyz");
    std::fs::write(dir.join("plugin.toml"), text).unwrap();
    let mut trusting = ProcessOptions::default();
    trusting.allow_unsandboxed = true;
    let mut m = PluginManager::new();
    let err = m
        .load(Arc::new(ProcessPlugin::from_dir(&dir, trusting).unwrap()))
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("cannot start the plugin process"),
        "{err}"
    );
}

#[tokio::test]
async fn a_missing_plugin_deep_in_a_chain_is_named_and_cycles_are_traced() {
    // app → core → ghost: the cause is the missing ghost, not a cycle between app and core
    let err = PluginManager::new()
        .load_all(vec![
            Simple::new("app", "1.0.0").requires("core", "1").arc(),
            Simple::new("core", "1.0.0").requires("ghost", "1").arc(),
        ])
        .await
        .unwrap_err();
    assert!(
        matches!(&err, PluginError::Requirement { plugin, why, .. } if plugin == "core" && why.contains("`ghost` is not available")),
        "{err}"
    );
    // a longer cycle, reached from a plugin outside it
    let err = PluginManager::new()
        .load_all(vec![
            Simple::new("ui", "1.0.0").requires("a", "1").arc(),
            Simple::new("a", "1.0.0").requires("b", "1").arc(),
            Simple::new("b", "1.0.0").requires("c", "1").arc(),
            Simple::new("c", "1.0.0").requires("a", "1").arc(),
        ])
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("circular requirement: a → b → c → a"),
        "{err}"
    );
}

#[tokio::test]
async fn a_manifest_only_asks_and_the_host_grants() {
    let root = tempfile::tempdir().unwrap();
    let secret_dir = tempfile::tempdir().unwrap();
    let granted_dir = tempfile::tempdir().unwrap();
    let load = |section: String, options: ProcessOptions| {
        let dir = plugin_dir(root.path(), "greedy", &section);
        async move {
            let mut m = PluginManager::new();
            let r = m
                .load(Arc::new(ProcessPlugin::from_dir(&dir, options).unwrap()))
                .await;
            m.shutdown().await;
            r
        }
    };
    let refused = |r: std::result::Result<(), PluginError>, what: &str| {
        let err = r.expect_err(what);
        assert!(matches!(err, PluginError::Failed { .. }), "{err}");
        assert!(err.to_string().contains(what), "{err}");
    };

    // switching the sandbox off is the host's decision
    refused(
        load(
            "[sandbox]\nenabled = false\n".into(),
            ProcessOptions::default(),
        )
        .await,
        "sandbox off",
    );
    // network
    refused(
        load(
            "[sandbox]\nnetwork = true\n".into(),
            ProcessOptions::default(),
        )
        .await,
        "network access",
    );
    let mut other = ProcessOptions::default();
    other.grant_network = vec!["someone-else".into()];
    refused(
        load("[sandbox]\nnetwork = true\n".into(), other).await,
        "network access",
    );
    // read paths: outside the grant, a `..` escape from it, and a path that does not exist
    let mut paths = ProcessOptions::default();
    paths.grant_read_paths = vec![granted_dir.path().to_path_buf()];
    for wanted in [
        secret_dir.path().display().to_string(),
        granted_dir
            .path()
            .join("..")
            .join(secret_dir.path().file_name().unwrap())
            .display()
            .to_string(),
        "/definitely/not/here".to_string(),
    ] {
        refused(
            load(
                format!("[sandbox]\nread_paths = [{wanted:?}]\n"),
                paths.clone(),
            )
            .await,
            "outside the paths the host granted",
        );
    }

    // granted requests pass the check (they may still fail later where there is no sandbox)
    let mut ok = ProcessOptions::default();
    ok.grant_network = vec!["greedy".into()];
    ok.grant_read_paths = vec![granted_dir.path().to_path_buf()];
    let section = format!(
        "[sandbox]\nnetwork = true\nread_paths = [{:?}]\n",
        granted_dir.path().display().to_string()
    );
    if let Err(e) = load(section, ok).await {
        assert!(e.to_string().contains("install bubblewrap"), "{e}");
    }
}
