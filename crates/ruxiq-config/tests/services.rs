//! `[memory]`, `[knowledge]`, `[cache]`, `[sessions]`, `[artifacts]`, `limits.shared` and `store.workflows`.
#![cfg(all(
    feature = "memory",
    feature = "knowledge",
    feature = "sessions",
    feature = "cache"
))]

use std::sync::Arc;
use std::time::{Duration, Instant};

use ruxiq_config::*;
use ruxiq_memory::{Caller, NewMemory, Scope};
use ruxiq_rag::model::{Document, Source, SourceKind};
use ruxiq_rag::retrieve::Query;
use ruxiq_testkit::{HashEmbedder, Reply, ScriptedLlm};
use serde_json::json;

async fn load(toml: &str) -> Result<Config> {
    Config::load(&[&StringSource::new(toml, Format::Toml)]).await
}

async fn build(toml: &str, catalog: Catalog) -> Result<App> {
    load(toml).await?.build(&catalog).await
}

fn dir() -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "ruxiq-config-services-{}-{}",
        std::process::id(),
        ruxiq_session::new_id("t")
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn path(d: &std::path::Path, name: &str) -> String {
    d.join(name).to_string_lossy().replace('\\', "/")
}

#[tokio::test]
async fn a_knowledge_base_is_searchable_and_agents_get_a_search_tool() {
    let d = dir();
    let toml = format!(
        r#"
[knowledge.docs]
embedding = {{ provider = "catalog", model = "hash" }}
sqlite = "{}"
hybrid = true
top_k = 2
description = "Searches the handbook."

[agents.helper]
model = {{ provider = "catalog", model = "m" }}
knowledge = ["docs"]
"#,
        path(&d, "kb.db")
    );
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("search_docs", json!({"query": "refund window"})),
        Reply::text("30 days"),
    ]));
    let catalog = Catalog::new()
        .llm("m", llm.clone())
        .embedder("hash", Arc::new(HashEmbedder::default()));
    let app = build(&toml, catalog.clone()).await.unwrap();

    let kb = app.knowledge["docs"].clone();
    let report = kb
        .ingest_documents(vec![
            Document::new(
                Source::new(SourceKind::File, "refunds.md"),
                "The refund window is 30 days from delivery.",
            ),
            Document::new(
                Source::new(SourceKind::File, "shipping.md"),
                "Orders ship within two business days.",
            ),
        ])
        .await;
    assert!(report.is_success(), "{report:?}");

    let agent = app.agent("helper").unwrap();
    let spec = agent
        .tools()
        .list()
        .into_iter()
        .find(|t| t.name == "search_docs")
        .expect("a search tool");
    assert_eq!(spec.description, "Searches the handbook.");
    let run = agent.run("How long is the refund window?").await.unwrap();
    assert_eq!(run.output.as_deref(), Some("30 days"));
    let seen = format!("{:?}", llm.prompts()[1]);
    assert!(seen.contains("refund window is 30 days"), "{seen}");

    // the vectors and the keyword index are in the file: a fresh build finds them
    let again = build(&toml, catalog).await.unwrap();
    let hits = again.knowledge["docs"]
        .search(&Query::new("refund"))
        .await
        .unwrap();
    assert!(hits[0].chunk.text.contains("30 days"));
}

#[tokio::test]
async fn memory_is_recalled_into_context_and_offered_as_tools() {
    let d = dir();
    let toml = format!(
        r#"
[memory]
sqlite = "{}"

[agents.helper]
model = {{ provider = "catalog", model = "m" }}
memory = {{ tools = true, limit = 3 }}

[agents.plain]
model = {{ provider = "catalog", model = "m" }}
"#,
        path(&d, "memory.db")
    );
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("tea")]));
    let app = build(&toml, Catalog::new().llm("m", llm.clone()))
        .await
        .unwrap();
    let memory = app.memory.clone().unwrap();
    memory
        .remember(
            &Caller::new("default").agent("helper"),
            NewMemory::new(Scope::Agent("helper".into()), "The user prefers green tea."),
        )
        .await
        .unwrap();

    let helper = app.agent("helper").unwrap();
    for t in ["remember", "recall", "forget"] {
        assert!(helper.tools().contains(t), "{t}");
    }
    assert!(!app.agent("plain").unwrap().tools().contains("remember"));
    helper.run("Which tea does the user prefer?").await.unwrap();
    let seen = format!("{:?}", llm.prompts()[0]);
    assert!(seen.contains("green tea"), "{seen}");
}

#[tokio::test]
async fn sessions_and_artifacts_give_a_runner_and_artifact_tools() {
    let d = dir();
    let toml = format!(
        r#"
[sessions]
sqlite = "{}"

[artifacts]
dir = "{}"
max_bytes = 1024
allow = ["text/plain"]

[agents.writer]
model = {{ provider = "catalog", model = "m" }}
artifacts = true
"#,
        path(&d, "sessions.db"),
        path(&d, "artifacts")
    );
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call(
            "save_artifact",
            json!({"name": "notes.txt", "content": "hello", "mime_type": "text/plain"}),
        ),
        Reply::text("saved"),
    ]));
    let app = build(&toml, Catalog::new().llm("m", llm)).await.unwrap();
    assert!(
        app.agent("writer")
            .unwrap()
            .tools()
            .contains("save_artifact")
    );
    assert!(app.runner("missing").is_none());
    let runner = app.runner("writer").unwrap();
    let turn = runner
        .run(
            "ann",
            "s1",
            "write notes",
            ruxiq_agent::RunOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(turn.text(), Some("saved"));
    let listed = app
        .artifacts
        .as_ref()
        .unwrap()
        .list(&runner.key("ann", "s1", &ruxiq_agent::RunOptions::default()))
        .await
        .unwrap();
    assert_eq!(listed.len(), 1);

    // an agent asking for artifacts without the section is refused
    let err = build(
        r#"
[agents.writer]
model = { provider = "catalog", model = "m" }
artifacts = true
"#,
        Catalog::new().llm("m", Arc::new(ScriptedLlm::new(vec![]))),
    )
    .await
    .err()
    .unwrap();
    assert!(err.to_string().contains("[artifacts]"), "{err}");
}

#[tokio::test]
async fn the_shared_cache_serves_every_agent() {
    let toml = r#"
[cache]
max_entries = 100

[agents.a]
model = { provider = "catalog", model = "m" }
cache = { ttl_secs = 60 }

[agents.b]
model = { provider = "catalog", model = "m" }
cache = { ttl_secs = 60 }
"#;
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("4")]));
    let app = build(toml, Catalog::new().llm("m", llm.clone()))
        .await
        .unwrap();
    let a = app.agent("a").unwrap().run("2+2?").await.unwrap();
    let b = app.agent("b").unwrap().run("2+2?").await.unwrap();
    assert_eq!(a.output, b.output);
    assert_eq!(
        llm.calls(),
        1,
        "the second agent was answered from the shared cache"
    );
}

#[tokio::test]
async fn shared_limits_pace_model_calls_across_agents() {
    let toml = r#"
[limits]
shared = true

[agents.a]
model = { provider = "catalog", model = "m" }
limits = { model_rate = { per_second = 5.0, burst = 1, key = "m" } }

[agents.b]
model = { provider = "catalog", model = "m" }
limits = { model_rate = { per_second = 5.0, burst = 1, key = "m" } }
"#;
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::text("1"),
        Reply::text("2"),
        Reply::text("3"),
    ]));
    let catalog = Catalog::new()
        .llm("m", llm)
        .limits(Arc::new(ruxiq_tools::LocalLimits::new()));
    let app = build(toml, catalog).await.unwrap();
    let start = Instant::now();
    app.agent("a").unwrap().run("x").await.unwrap();
    app.agent("b").unwrap().run("x").await.unwrap();
    app.agent("a").unwrap().run("x").await.unwrap();
    // one call at once, then one every 200 ms
    assert!(
        start.elapsed() >= Duration::from_millis(350),
        "{:?}",
        start.elapsed()
    );

    let err = build(
        toml,
        Catalog::new().llm("m", Arc::new(ScriptedLlm::new(vec![]))),
    )
    .await
    .err()
    .unwrap();
    assert!(err.to_string().contains("Catalog::limits"), "{err}");
}

#[tokio::test]
async fn workflow_state_is_kept_where_the_store_says() {
    let d = dir();
    let toml = format!(
        r#"
[store]
workflows = "{}"

[workflows.w]
[[workflows.w.nodes]]
id = "a"
set = {{ ok = true }}
"#,
        path(&d, "wf")
    );
    let app = build(&toml, Catalog::new()).await.unwrap();
    assert!(app.workflow_store.is_some());
    let run = app
        .engine()
        .run(&app.workflow("w").unwrap(), json!({}))
        .await
        .unwrap();
    assert_eq!(run.output("a"), Some(&json!({"ok": true})));
    assert!(std::fs::read_dir(d.join("wf")).unwrap().count() > 0);
}

#[tokio::test]
async fn postgres_backed_sections_need_their_stores_from_the_catalog() {
    for (section, method) in [
        ("[memory]", "memory_store"),
        ("[sessions]", "sessions"),
        ("[cache]", "cache"),
        ("[artifacts]", "artifacts"),
        (
            "[knowledge.docs]\nembedding = { provider = \"catalog\", model = \"hash\" }",
            "vector_store",
        ),
    ] {
        let toml = format!("[store]\npostgres = \"postgres://db/app\"\n\n{section}\n");
        let err = build(
            &toml,
            Catalog::new()
                .run_store(Arc::new(ruxiq_agent::InMemoryRunStore::new()))
                .embedder("hash", Arc::new(HashEmbedder::default())),
        )
        .await
        .err()
        .unwrap();
        assert!(
            err.to_string().contains(&format!("Catalog::{method}")),
            "{section}: {err}"
        );
    }
}

#[tokio::test]
async fn mistakes_in_the_services_sections_are_named() {
    let cases = [
        (
            "[store]\npostgres = \"postgres://db/app\"\n[memory]\nsqlite = \"m.db\"",
            "memory.sqlite",
        ),
        (
            "[agents.a]\nmodel = { provider = \"catalog\", model = \"m\" }\nknowledge = [\"nope\"]",
            "agents.a.knowledge[0]",
        ),
        (
            "[agents.a]\nmodel = { provider = \"catalog\", model = \"m\" }\nmemory = {}",
            "agents.a.memory",
        ),
        (
            "[knowledge.Docs]\nembedding = { provider = \"ollama\", model = \"e\" }",
            "knowledge.Docs",
        ),
        (
            "[knowledge.docs]\nembedding = { provider = \"ollama\", model = \"e\" }\ntop_k = 0",
            "knowledge.docs.top_k",
        ),
        (
            "[artifacts]\ndir = \"a\"\ns3 = { bucket = \"b\" }",
            "artifacts",
        ),
        (
            "[agents.a]\nmodel = { provider = \"catalog\", model = \"m\" }\nlimits = { model_rate = { per_second = 0.0, burst = 1 } }",
            "agents.a.limits.model_rate",
        ),
    ];
    for (toml, at) in cases {
        match load(toml).await {
            Err(ConfigError::Invalid { path, .. }) => assert_eq!(path, at, "{toml}"),
            other => panic!("{toml}: {:?}", other.map(|_| ())),
        }
    }
}

#[tokio::test]
async fn a_knowledge_base_syncs_with_its_sources() {
    let d = dir();
    let docs = d.join("docs");
    std::fs::create_dir_all(&docs).unwrap();
    std::fs::write(
        docs.join("a.md"),
        "# Refunds\n\nThe refund window is 30 days.",
    )
    .unwrap();
    std::fs::write(docs.join("b.txt"), "Orders ship within two days.").unwrap();
    let toml = format!(
        r#"
[knowledge.docs]
embedding = {{ provider = "catalog", model = "hash" }}
sources = ["{}"]

[knowledge.empty]
embedding = {{ provider = "catalog", model = "hash" }}
"#,
        path(&d, "docs")
    );
    let app = build(
        &toml,
        Catalog::new().embedder("hash", Arc::new(HashEmbedder::default())),
    )
    .await
    .unwrap();
    let reports = app.sync_knowledge("docs").await.unwrap();
    assert_eq!(reports[0].1.ingest.documents, 2);

    std::fs::remove_file(docs.join("b.txt")).unwrap();
    let reports = app.sync_knowledge("docs").await.unwrap();
    assert_eq!(reports[0].1.removed.len(), 1, "{:?}", reports[0].1);

    assert!(app.sync_knowledge("empty").await.is_err());
    assert!(app.sync_knowledge("nope").await.is_err());
}
