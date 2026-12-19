//! Graphs from `[graphs.<name>]`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use ruxiq_agent::Agent;
use ruxiq_graph::{
    AgentNode, CheckpointStore, Graph, InMemoryCheckpoints, JsonState, JsonUpdate, Next, Node,
    NodeCtx, NodeOptions, NodeResult, Reducer, SqliteCheckpoints, StateGraph, Subgraph, ToolNode,
};
use ruxiq_tools::{Principal, RetryPolicy, ToolRegistry};
use serde_json::{Map, Value, json};

use crate::build::{Catalog, TaskCall, unresolved};
use crate::error::{ConfigError, Result};
use crate::spec::{Config, GraphNodeSpec, GraphSpec, OneOrMany};
use crate::template::{condition, render_str, render_value};

type RouterFn = Arc<dyn Fn(&JsonState) -> Next + Send + Sync>;

/// What code provides to graphs.
#[derive(Default, Clone)]
pub(crate) struct GraphParts {
    nodes: BTreeMap<String, Arc<dyn Node<JsonState>>>,
    routers: BTreeMap<String, RouterFn>,
    reducers: BTreeMap<String, Reducer>,
    store: Option<Arc<dyn CheckpointStore>>,
}

impl Catalog {
    /// Makes a node of your own available to graphs as `node = "name"`.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use ruxiq_config::Catalog;
    /// use ruxiq_graph::{FnNode, JsonState, JsonUpdate, NodeCtx};
    ///
    /// let shout = FnNode::new(|s: JsonState, _: NodeCtx| async move {
    ///     let text = s.get("text").as_str().unwrap_or_default().to_uppercase();
    ///     Ok(JsonUpdate::default().set("text", text))
    /// });
    /// let catalog = Catalog::new().graph_node("shout", Arc::new(shout));
    /// ```
    pub fn graph_node(mut self, name: impl Into<String>, node: Arc<dyn Node<JsonState>>) -> Self {
        self.graph.nodes.insert(name.into(), node);
        self
    }

    /// Makes a router available to graph routes as `router = "name"`. It may lead to the nodes in the route's `to`.
    ///
    /// ```
    /// use ruxiq_config::Catalog;
    ///
    /// let catalog = Catalog::new().router("by_length", |s| {
    ///     if s.get("text").as_str().is_some_and(|t| t.len() > 80) { "shorten" } else { "publish" }
    /// });
    /// ```
    pub fn router<N: Into<Next>>(
        mut self,
        name: impl Into<String>,
        router: impl Fn(&JsonState) -> N + Send + Sync + 'static,
    ) -> Self {
        self.graph
            .routers
            .insert(name.into(), Arc::new(move |s| router(s).into()));
        self
    }

    /// Makes a reducer available to the state fields of graphs as `reducer = "name"`. It gets the current value (`null`
    /// at first) and the update.
    pub fn reducer(
        mut self,
        name: impl Into<String>,
        f: impl Fn(Value, Value) -> std::result::Result<Value, String> + Send + Sync + 'static,
    ) -> Self {
        self.graph.reducers.insert(name.into(), Reducer::custom(f));
        self
    }

    /// Keeps the threads of every graph here, overriding `store.threads`. Required for `store.postgres`.
    pub fn checkpoints(mut self, store: Arc<dyn CheckpointStore>) -> Self {
        self.graph.store = Some(store);
        self
    }
}

/// Builds every graph, those used by others first.
pub(crate) fn build_graphs(
    cfg: &Config,
    agents: &BTreeMap<String, Arc<Agent>>,
    tools: &ToolRegistry,
    catalog: &Catalog,
) -> Result<BTreeMap<String, Graph<JsonState>>> {
    let mut built = BTreeMap::new();
    if cfg.graphs.is_empty() {
        return Ok(built);
    }
    let settings = cfg.store.clone().unwrap_or_default();
    let store: Arc<dyn CheckpointStore> = match (&catalog.graph.store, &settings.threads) {
        (Some(s), _) => s.clone(),
        (None, Some(path)) => Arc::new(
            SqliteCheckpoints::open(path)
                .map_err(|e| ConfigError::build(format!("the thread store `{path}`"), e))?,
        ),
        // silently keeping threads in memory would lose them on the next restart
        (None, None) if settings.postgres.is_some() => {
            return Err(ConfigError::Unresolved(
                "the graphs' threads need the `store.postgres` database: pass the store to `Catalog::checkpoints` (the `ruxiq` command line does this)".into(),
            ));
        }
        (None, None) => Arc::new(InMemoryCheckpoints::new()),
    };
    let mut b = Builder {
        cfg,
        agents,
        tools,
        catalog,
        store,
        open: BTreeSet::new(),
    };
    for name in cfg.graphs.keys() {
        b.build(name, &mut built)?;
    }
    Ok(built)
}

struct Builder<'a> {
    cfg: &'a Config,
    agents: &'a BTreeMap<String, Arc<Agent>>,
    tools: &'a ToolRegistry,
    catalog: &'a Catalog,
    store: Arc<dyn CheckpointStore>,
    /// Graphs being built, to notice one that contains itself.
    open: BTreeSet<String>,
}

/// What templates see.
fn context(state: &JsonState, ctx: &NodeCtx) -> Value {
    json!({"state": state.values(), "item": ctx.item::<Value>().unwrap_or_default()})
}

fn text(v: Value) -> String {
    match v {
        Value::String(s) => s,
        other => other.to_string(),
    }
}

/// How a node's result changes the state.
#[derive(Clone)]
struct Output {
    field: Option<String>,
    update: Option<Value>,
}

impl Output {
    fn of(n: &GraphNodeSpec) -> Self {
        Self {
            field: n.output.clone(),
            update: n
                .update
                .clone()
                .map(|u| Value::Object(u.into_iter().collect())),
        }
    }

    /// `main` is what `output` stores; `result` is what `update` templates see, along with what is in `context`.
    fn apply(&self, context: &Value, result: Value, main: Value) -> NodeResult<JsonUpdate> {
        if let Some(f) = &self.field {
            return Ok(JsonUpdate::default().set(f.clone(), main));
        }
        let Some(u) = &self.update else {
            return Ok(JsonUpdate::default());
        };
        let mut t = context.clone();
        t["result"] = result;
        fields(u, &t)
    }
}

fn fields(template: &Value, t: &Value) -> NodeResult<JsonUpdate> {
    match render_value(template, t)? {
        Value::Object(m) => Ok(JsonUpdate(m)),
        _ => Err("an update sets fields".into()),
    }
}

impl Builder<'_> {
    fn build(&mut self, name: &str, built: &mut BTreeMap<String, Graph<JsonState>>) -> Result<()> {
        if built.contains_key(name) {
            return Ok(());
        }
        let spec = &self.cfg.graphs[name];
        self.open.insert(name.into());
        for n in &spec.nodes {
            let Some(inner) = &n.graph else { continue };
            if !self.cfg.graphs.contains_key(inner) {
                return Err(unresolved(
                    &format!("graph (used by graph `{name}`, node `{}`)", n.id),
                    inner,
                    self.cfg.graphs.keys().cloned(),
                ));
            }
            if self.open.contains(inner) {
                return Err(ConfigError::build(
                    format!("graph `{name}`"),
                    format!("node `{}` runs `{inner}`, which contains this graph", n.id),
                ));
            }
            self.build(inner, built)?;
        }
        self.open.remove(name);
        let graph = self.graph(name, spec, built)?;
        built.insert(name.into(), graph);
        Ok(())
    }

    fn graph(
        &self,
        name: &str,
        spec: &GraphSpec,
        built: &BTreeMap<String, Graph<JsonState>>,
    ) -> Result<Graph<JsonState>> {
        let what = |n: &str, id: &str| format!("{n} (used by graph `{name}`, node `{id}`)");
        let mut state = JsonState::new();
        for (field, f) in &spec.state {
            let reducer = match f.reducer.as_deref() {
                None | Some("replace") => Reducer::Replace,
                Some("append") => Reducer::Append,
                Some("merge") => Reducer::Merge,
                Some("add") => Reducer::Add,
                Some(custom) => {
                    let known = &self.catalog.graph.reducers;
                    known.get(custom).cloned().ok_or_else(|| {
                        unresolved(
                            &format!("reducer (used by graph `{name}`, field `{field}`)"),
                            custom,
                            ["replace", "append", "merge", "add"]
                                .into_iter()
                                .map(String::from)
                                .chain(known.keys().cloned()),
                        )
                    })?
                }
            };
            // every field exists from the start, so templates can refer to it
            state = state
                .field(field, reducer)
                .value(field, f.default.clone().unwrap_or_default());
        }
        let mut g = StateGraph::starting_with(name, state)
            .checkpoints(self.store.clone())
            .client_fields(
                spec.client_fields
                    .clone()
                    .unwrap_or_else(|| spec.state.keys().cloned().collect()),
            )
            .interrupt_before(spec.interrupt_before.clone())
            .interrupt_after(spec.interrupt_after.clone());
        if let Some(n) = spec.recursion_limit {
            g = g.recursion_limit(n);
        }
        if let Some(n) = spec.max_concurrency {
            g = g.max_concurrency(n);
        }
        for n in &spec.nodes {
            g = self.node(g, n, &what, built)?;
            let mut o = NodeOptions::new();
            if let Some(r) = &n.retry {
                o = o.retry(RetryPolicy::exponential(
                    r.attempts,
                    Duration::from_millis(r.base_delay_ms.unwrap_or(500)),
                ));
            }
            if let Some(s) = n.timeout_secs {
                o = o.timeout(Duration::from_secs(s));
            }
            g = g.options(&n.id, o);
        }
        for e in &spec.edges {
            for to in e.to.names() {
                g = match &e.from {
                    OneOrMany::One(from) => g.edge(end(from), end(&to)),
                    OneOrMany::Many(from) => g.join(from.iter().map(|f| end(f)), end(&to)),
                };
            }
        }
        for r in &spec.routes {
            let from = end(&r.from);
            let to: Vec<String> =
                r.to.iter()
                    .flat_map(|t| t.names())
                    .map(|t| end(&t))
                    .collect();
            if let Some(router) = &r.router {
                let known = &self.catalog.graph.routers;
                let f = known.get(router).cloned().ok_or_else(|| {
                    unresolved(
                        &format!("router (used by graph `{name}`, route from `{from}`)"),
                        router,
                        known.keys().cloned(),
                    )
                })?;
                g = g.route_to(from, to, move |s: &JsonState| f(s));
            } else if let Some(each) = &r.each {
                let (each, target, at) = (each.clone(), to[0].clone(), from.clone());
                g = g.route_to(from, to, move |s: &JsonState| {
                    match render_str(&each, &json!({"state": s.values()})) {
                        Ok(Value::Array(items)) => Next::send_each(&target, items),
                        Ok(Value::Null) => Next::end(),
                        other => {
                            tracing::warn!(from = %at, each = %each, value = ?other, "`each` is not a list; nothing to run");
                            Next::end()
                        }
                    }
                });
            } else {
                let otherwise = end(r.otherwise.as_deref().unwrap_or("END"));
                let cases: Vec<(String, String)> = r
                    .cases
                    .iter()
                    .map(|c| (c.when.clone(), end(&c.to)))
                    .collect();
                let targets: Vec<String> = cases
                    .iter()
                    .map(|(_, to)| to.clone())
                    .chain([otherwise.clone()])
                    .collect();
                g = g.route_to(from, targets, move |s: &JsonState| {
                    let t = json!({"state": s.values()});
                    cases
                        .iter()
                        .find(|(when, _)| condition(when, &t))
                        .map_or(&otherwise, |(_, to)| to)
                        .clone()
                });
            }
        }
        g.compile()
            .map_err(|e| ConfigError::build(format!("graph `{name}`"), e))
    }

    fn node(
        &self,
        g: StateGraph<JsonState>,
        n: &GraphNodeSpec,
        what: &dyn Fn(&str, &str) -> String,
        built: &BTreeMap<String, Graph<JsonState>>,
    ) -> Result<StateGraph<JsonState>> {
        let id = n.id.clone();
        let out = Output::of(n);
        let args = n.args.clone().unwrap_or_else(|| json!({}));
        Ok(if let Some(a) = &n.agent {
            let agent =
                self.agents.get(a).cloned().ok_or_else(|| {
                    unresolved(&what("agent", &id), a, self.agents.keys().cloned())
                })?;
            if let Some(field) = &n.chat {
                return Ok(g.add_node(id, AgentNode::chat_field(agent, field)));
            }
            let input = n.input.clone().unwrap_or_default();
            g.node(id, move |s: JsonState, ctx: NodeCtx| {
                let t = context(&s, &ctx);
                let (agent, input, out) = (agent.clone(), input.clone(), out.clone());
                async move {
                    let input = text(render_str(&input, &t)?);
                    let node = AgentNode::new(
                        agent,
                        move |_: &JsonState, _| Ok(input.clone()),
                        move |_, r| {
                            let answer = r.output.unwrap_or_default();
                            let mut result = Map::new();
                            if let Ok(v) = serde_json::from_str::<Value>(&answer) {
                                result.insert("json".into(), v);
                            }
                            result.insert("text".into(), json!(answer));
                            out.apply(&t, Value::Object(result), json!(answer))
                        },
                    );
                    node.run(Arc::new(s), ctx).await
                }
            })
        } else if let Some(tool) = &n.tool {
            if self.tools.spec(tool).is_none() {
                return Err(unresolved(
                    &what("tool", &id),
                    tool,
                    self.tools.list().into_iter().map(|s| s.name),
                ));
            }
            let (tools, tool) = (self.tools.clone(), tool.clone());
            g.node(id, move |s: JsonState, ctx: NodeCtx| {
                let t = context(&s, &ctx);
                let (tools, tool) = (tools.clone(), tool.clone());
                let (args, out) = (args.clone(), out.clone());
                async move {
                    let args = render_value(&args, &t)?;
                    let node = ToolNode::new(
                        tools,
                        tool,
                        move |_: &JsonState, _| Ok(args.clone()),
                        move |_, v| out.apply(&t, v.clone(), v),
                    );
                    // without a caller (a run from code or the command line) whoever wrote the file is trusted
                    let node = node.principal(Principal::superuser());
                    node.run(Arc::new(s), ctx).await
                }
            })
        } else if let Some(task) = &n.task {
            let tasks = &self.catalog.tasks;
            let f = tasks
                .get(task)
                .cloned()
                .ok_or_else(|| unresolved(&what("task", &id), task, tasks.keys().cloned()))?;
            g.node(id, move |s: JsonState, ctx: NodeCtx| {
                let (f, args, out) = (f.clone(), args.clone(), out.clone());
                async move {
                    let t = context(&s, &ctx);
                    let call = TaskCall {
                        args: render_value(&args, &t)?,
                        inputs: t["state"].clone(),
                        nodes: json!({}),
                        run_id: ctx.task_id().to_string(),
                    };
                    let v = f(call).await?;
                    out.apply(&t, v.clone(), v)
                }
            })
        } else if let Some(inner) = &n.graph {
            let inner = built[inner].clone();
            g.node(id, move |s: JsonState, ctx: NodeCtx| {
                let t = context(&s, &ctx);
                let (inner, args, out) = (inner.clone(), args.clone(), out.clone());
                async move {
                    let input = fields(&args, &t)?;
                    let node = Subgraph::new(
                        inner,
                        move |_: &JsonState, _| Ok(input.clone()),
                        move |_, c: JsonState| {
                            let v = Value::Object(c.values().clone());
                            out.apply(&t, v.clone(), v)
                        },
                    );
                    node.run(Arc::new(s), ctx).await
                }
            })
        } else if let Some(node) = &n.node {
            let known = &self.catalog.graph.nodes;
            let node = known
                .get(node)
                .cloned()
                .ok_or_else(|| unresolved(&what("graph node", &id), node, known.keys().cloned()))?;
            g.add_node(id, node)
        } else if let Some(payload) = &n.interrupt {
            let payload = payload.clone();
            g.node(id, move |s: JsonState, ctx: NodeCtx| {
                let (payload, out) = (payload.clone(), out.clone());
                async move {
                    let t = context(&s, &ctx);
                    let answer: Value = ctx.interrupt(render_value(&payload, &t)?)?;
                    out.apply(&t, answer.clone(), answer)
                }
            })
        } else {
            let set = n.set.clone().unwrap_or_default();
            let set = Value::Object(set.into_iter().collect());
            g.node(id, move |s: JsonState, ctx: NodeCtx| {
                let set = set.clone();
                async move { fields(&set, &context(&s, &ctx)) }
            })
        })
    }
}

/// `START` and `END` as written in files.
fn end(name: &str) -> String {
    match name {
        "START" => ruxiq_graph::START.into(),
        "END" => ruxiq_graph::END.into(),
        n => n.into(),
    }
}
