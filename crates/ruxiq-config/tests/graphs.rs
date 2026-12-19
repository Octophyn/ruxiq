#![cfg(feature = "graph")]

use std::sync::Arc;

use ruxiq_config::*;
use ruxiq_graph::{FnNode, GraphRun, GraphStatus, JsonState, JsonUpdate, NodeCtx, RunConfig};
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::{FnTool, ToolError};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

async fn load(toml: &str) -> Result<Config> {
    Config::load(&[&StringSource::new(toml, Format::Toml)]).await
}

async fn app(toml: &str, catalog: Catalog) -> App {
    load(toml).await.unwrap().build(&catalog).await.unwrap()
}

fn input(v: Value) -> JsonUpdate {
    JsonUpdate(v.as_object().unwrap().clone())
}

async fn run(app: &App, graph: &str, v: Value) -> GraphRun<JsonState> {
    app.graph(graph).unwrap().invoke(input(v)).await.unwrap()
}

#[derive(Deserialize, JsonSchema)]
struct Add {
    a: i64,
    b: i64,
}

fn add() -> Arc<FnTool<Add, i64>> {
    Arc::new(FnTool::new("add", "Adds", |i: Add| async move {
        Ok::<_, ToolError>(i.a + i.b)
    }))
}

const CLASSIFIER: &str = r#"
[agents.classifier.model]
provider = "catalog"
model = "m"
"#;

#[tokio::test]
async fn agents_tools_and_cases_work_together() {
    let toml = format!(
        r#"{CLASSIFIER}
[graphs.support.state]
question = {{}}
kind = {{}}
total = {{ reducer = "add", default = 1 }}
log = {{ reducer = "append", default = [] }}

[[graphs.support.nodes]]
id = "classify"
agent = "classifier"
input = "Classify: {{{{state.question}}}}"
update = {{ kind = "{{{{result.json.kind}}}}", log = ["said {{{{result.text}}}}"] }}

[[graphs.support.nodes]]
id = "refund"
tool = "add"
args = {{ a = "{{{{state.total}}}}", b = 2 }}
output = "total"

[[graphs.support.nodes]]
id = "answer"
set = {{ log = ["answered {{{{state.question}}}}"] }}

[[graphs.support.edges]]
from = "START"
to = "classify"

[[graphs.support.routes]]
from = "classify"
cases = [{{ when = "{{{{state.kind}}}} == refund", to = "refund" }}]
else = "answer"
"#
    );
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::text(r#"{"kind": "refund"}"#),
        Reply::text(r#"{"kind": "x == x"}"#),
    ]));
    let app = app(&toml, Catalog::new().llm("m", llm.clone()).tool(add())).await;
    let r = run(&app, "support", json!({"question": "money back?"})).await;
    assert!(r.is_completed());
    assert_eq!(r.state.get("kind"), "refund");
    // 1 at first; the node adds 1 + 2 through the reducer
    assert_eq!(r.state.get("total"), &json!(4));
    assert!(format!("{:?}", llm.prompts()[0]).contains("Classify: money back?"));
    // what the model says cannot choose the branch by looking like a condition
    let r = run(&app, "support", json!({"question": "hi"})).await;
    assert_eq!(
        r.state.get("log"),
        &json!([r#"said {"kind": "x == x"}"#, "answered hi"])
    );
}

#[tokio::test]
async fn a_conversation_continues_in_its_thread() {
    let toml = format!(
        r#"{CLASSIFIER}
[graphs.chat.state]
messages = {{ reducer = "append", default = [] }}
[[graphs.chat.nodes]]
id = "talk"
agent = "classifier"
chat = "messages"
[[graphs.chat.edges]]
from = "START"
to = "talk"
"#
    );
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::text("hello ada"),
        Reply::text("you are ada"),
    ]));
    let app = app(&toml, Catalog::new().llm("m", llm.clone())).await;
    let g = app.graph("chat").unwrap();
    for say in ["i am ada", "who am i?"] {
        let msg = json!({"messages": [{"role": "user", "content": say}]});
        g.invoke_with(input(msg), RunConfig::thread("t"))
            .await
            .unwrap();
    }
    let state = g
        .state(&RunConfig::thread("t"))
        .await
        .unwrap()
        .unwrap()
        .state;
    let messages = state.get("messages").as_array().unwrap();
    assert_eq!(messages.len(), 4, "{messages:?}");
    assert_eq!(messages[3]["content"], "you are ada");
    assert!(format!("{:?}", llm.prompts()[1]).contains("hello ada"));
}

#[tokio::test]
async fn each_item_gets_its_own_run_and_a_list_of_froms_joins() {
    let toml = r#"
[graphs.mr.state]
items = {}
done = { reducer = "append", default = [] }
[[graphs.mr.nodes]]
id = "square"
tool = "add"
args = { a = "{{item.n}}", b = "{{item.n}}" }
update = { done = ["{{item.name}}={{result}}"] }
[[graphs.mr.nodes]]
id = "left"
set = { done = ["left"] }
[[graphs.mr.nodes]]
id = "right"
set = { done = ["right"] }
[[graphs.mr.nodes]]
id = "both"
set = { done = ["both"] }
[[graphs.mr.routes]]
from = "START"
each = "{{state.items}}"
to = "square"
[[graphs.mr.edges]]
from = "square"
to = ["left", "right"]
[[graphs.mr.edges]]
from = ["left", "right"]
to = "both"
"#;
    let app = app(toml, Catalog::new().tool(add())).await;
    let items = json!({"items": [{"name": "x", "n": 1}, {"name": "y", "n": 2}]});
    let r = run(&app, "mr", items).await;
    assert_eq!(
        r.state.get("done"),
        &json!(["x=2", "y=4", "left", "right", "both"])
    );
}

#[tokio::test]
async fn questions_stop_the_graph_until_they_are_answered() {
    let toml = r#"
[graphs.pay]
interrupt_before = ["pay"]
[graphs.pay.state]
amount = {}
answer = {}
paid = { default = false }
[[graphs.pay.nodes]]
id = "ask"
interrupt = { question = "Pay {{state.amount}}?", amount = "{{state.amount}}" }
output = "answer"
[[graphs.pay.nodes]]
id = "pay"
set = { paid = true }
[[graphs.pay.edges]]
from = "START"
to = "ask"
[[graphs.pay.routes]]
from = "ask"
cases = [{ when = "{{state.answer}} == yes", to = "pay" }]
"#;
    let app = app(toml, Catalog::new()).await;
    let g = app.graph("pay").unwrap();
    let cfg = RunConfig::thread("t");
    let r = g
        .invoke_with(input(json!({"amount": 5})), cfg.clone())
        .await
        .unwrap();
    assert_eq!(r.status, GraphStatus::Interrupted);
    assert_eq!(
        r.interrupts[0].payload,
        json!({"question": "Pay 5?", "amount": 5})
    );
    let r = g.resume("yes", cfg.clone()).await.unwrap();
    assert_eq!(
        (r.status, &r.next[..]),
        (GraphStatus::Interrupted, &["pay".to_string()][..])
    );
    let r = g.continue_run(cfg).await.unwrap();
    assert!(r.is_completed() && r.state.get("paid") == true);
}

#[tokio::test]
async fn code_supplies_nodes_routers_reducers_and_tasks() {
    let toml = r#"
[graphs.own.state]
text = {}
best = { reducer = "max", default = 0 }
n = { reducer = "add", default = 0 }
[[graphs.own.nodes]]
id = "shout"
node = "shout"
[[graphs.own.nodes]]
id = "score"
task = "length"
args = { of = "{{state.text}}" }
update = { best = "{{result}}", n = 1 }
[[graphs.own.edges]]
from = "START"
to = "shout"
[[graphs.own.edges]]
from = "shout"
to = "score"
[[graphs.own.routes]]
from = "score"
router = "again"
to = ["score", "END"]
"#;
    let shout = FnNode::new(|s: JsonState, _: NodeCtx| async move {
        let t = s.get("text").as_str().unwrap_or_default().to_uppercase();
        Ok(JsonUpdate::default().set("text", t))
    });
    let catalog = Catalog::new()
        .graph_node("shout", Arc::new(shout))
        .router("again", |s: &JsonState| {
            if s.get("n").as_i64() < Some(3) {
                "score"
            } else {
                ruxiq_graph::END
            }
        })
        .reducer("max", |a, b| {
            let n = |v: &Value| v.as_i64().ok_or("not a number".to_string());
            Ok(json!(n(&a)?.max(n(&b)?)))
        })
        .task("length", |c| async move {
            assert_eq!(c.inputs["text"], c.args["of"]);
            Ok(json!(c.args["of"].as_str().unwrap().len()))
        });
    let r = run(&app(toml, catalog).await, "own", json!({"text": "abcd"})).await;
    assert_eq!(
        r.state.values().clone(),
        *json!({"text": "ABCD", "best": 4, "n": 3})
            .as_object()
            .unwrap()
    );
}

const NESTED: &str = r#"
[graphs.outer.state]
topic = {}
draft = {}
[[graphs.outer.nodes]]
id = "write"
graph = "inner"
args = { subject = "{{state.topic}}" }
update = { draft = "{{result.text}}" }
[[graphs.outer.edges]]
from = "START"
to = "write"

[graphs.inner.state]
subject = {}
text = {}
[[graphs.inner.nodes]]
id = "go"
set = { text = "about {{state.subject}}" }
[[graphs.inner.edges]]
from = "START"
to = "go"
"#;

#[tokio::test]
async fn a_graph_can_be_a_node_of_another() {
    let app = app(NESTED, Catalog::new()).await;
    assert_eq!(app.graphs.len(), 2);
    let r = run(&app, "outer", json!({"topic": "rust"})).await;
    assert_eq!(r.state.get("draft"), "about rust");

    let circular = NESTED.replace(
        "set = { text = \"about {{state.subject}}\" }",
        "graph = \"outer\"",
    );
    let err = load(&circular)
        .await
        .unwrap()
        .build(&Catalog::new())
        .await
        .err()
        .unwrap();
    assert!(err.to_string().contains("contains this graph"), "{err}");
}

#[tokio::test]
async fn threads_survive_a_restart_when_a_file_is_configured() {
    let d = tempfile::tempdir().unwrap();
    let file = d.path().join("threads.db");
    let toml = format!(
        "[store]\nthreads = {:?}\n[graphs.count.state]\nn = {{ reducer = \"add\", default = 0 }}\n[[graphs.count.nodes]]\nid = \"one\"\nset = {{ n = 1 }}\n[[graphs.count.edges]]\nfrom = \"START\"\nto = \"one\"\n",
        file.to_str().unwrap()
    );
    for expected in [1, 2] {
        let app = app(&toml, Catalog::new()).await;
        let g = app.graph("count").unwrap();
        let r = g
            .invoke_with(JsonUpdate::default(), RunConfig::thread("t"))
            .await
            .unwrap();
        assert_eq!(r.state.get("n"), &json!(expected));
    }
    // a database nobody opened is an error, not threads that vanish
    let pg = toml.replace(
        &format!("threads = {:?}", file.to_str().unwrap()),
        "postgres = \"host=x\"",
    );
    let err = load(&pg)
        .await
        .unwrap()
        .build(&Catalog::new().run_store(Arc::new(ruxiq_agent::InMemoryRunStore::new())))
        .await
        .err()
        .unwrap();
    assert!(err.to_string().contains("Catalog::checkpoints"), "{err}");
}

#[tokio::test]
async fn mistakes_are_named_precisely() {
    let base = "[graphs.g.state]\na = {}\n[[graphs.g.nodes]]\nid = \"n\"\n";
    for (rest, needle) in [
        ("", "exactly one of"),
        ("set = { a = 1 }\ntool = \"t\"\n", "exactly one of"),
        ("set = { b = 1 }\n", "`b` is not a field of the state (a)"),
        ("tool = \"t\"\noutput = \"c\"\n", "graphs.g.nodes[0]"),
        ("agent = \"x\"\n", "`input` or `chat`"),
        ("set = { a = 1 }\noutput = \"a\"\n", "do not go with"),
        ("set = { a = 1 }\nargs = 1\n", "`args` goes with"),
        ("tool = \"t\"\noutputs = \"a\"\n", "outputs"),
        (
            "set = { a = 1 }\n[[graphs.g.routes]]\nfrom = \"n\"\n",
            "`cases`, `each` or `router`",
        ),
        (
            "set = { a = 1 }\n[[graphs.g.routes]]\nfrom = \"n\"\nrouter = \"r\"\n",
            "say where it leads",
        ),
    ] {
        let err = load(&format!("{base}{rest}")).await.err();
        let err = err.unwrap_or_else(|| panic!("accepted: {rest}"));
        assert!(err.to_string().contains(needle), "{needle}: {err}");
    }
    let start = "[[graphs.g.edges]]\nfrom = \"START\"\nto = \"n\"\n";
    for (rest, needle) in [
        ("tool = \"nope\"\n", "tool (used by graph `g`, node `n`)"),
        ("task = \"nope\"\n", "task (used by graph"),
        ("node = \"nope\"\n", "graph node (used by graph"),
        ("graph = \"nope\"\n", "graph (used by graph"),
        ("agent = \"nope\"\ninput = \"x\"\n", "agent (used by graph"),
        (
            "set = { a = 1 }\n[[graphs.g.routes]]\nfrom = \"n\"\nrouter = \"nope\"\nto = \"n\"\n",
            "router (used by graph",
        ),
        (
            "set = { a = 1 }\n[[graphs.g.edges]]\nfrom = \"n\"\nto = \"ghost\"\n",
            "ghost",
        ),
    ] {
        let cfg = load(&format!("{base}{rest}{start}")).await.unwrap();
        let err = cfg.build(&Catalog::new()).await.err();
        let err = err.unwrap_or_else(|| panic!("built: {rest}"));
        assert!(err.to_string().contains(needle), "{needle}: {err}");
    }
}
