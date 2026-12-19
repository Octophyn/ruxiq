//! Building a graph.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::checkpoint::{CheckpointStore, Task};
use crate::error::{GraphError, NodeResult, Result};
use crate::node::{FnNode, Node, NodeCtx, NodeOptions};
use crate::state::{GraphState, IntoCommand};

/// Where a graph begins: edges from here lead to the first nodes.
pub const START: &str = "__start__";
/// Where a graph ends.
pub const END: &str = "__end__";

/// A node to run next, and what to pass to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Target {
    /// The node.
    pub node: String,
    /// Read by the node with [`NodeCtx::item`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item: Option<Value>,
}

/// Where to go next: no node, one, or several at once. Returned by routers and carried by
/// [`Command`](crate::Command)s. A node name converts into it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Next(Vec<Target>);

impl Next {
    /// Nowhere: this path ends.
    pub fn end() -> Self {
        Self::default()
    }

    /// One node.
    pub fn to(node: impl Into<String>) -> Self {
        Self::end().and(node)
    }

    /// Several nodes, run at the same time.
    pub fn all<T: Into<String>>(nodes: impl IntoIterator<Item = T>) -> Self {
        nodes.into_iter().fold(Self::end(), Self::and)
    }

    /// Runs `node` with an item of its own. Sending several items to one node runs it once for each, at the same
    /// time (map-reduce).
    pub fn send(node: impl Into<String>, item: impl Into<Value>) -> Self {
        Self::end().and_send(node, item)
    }

    /// One [`send`](Self::send) per item.
    pub fn send_each<T: Into<Value>>(node: &str, items: impl IntoIterator<Item = T>) -> Self {
        items
            .into_iter()
            .fold(Self::end(), |n, i| n.and_send(node, i))
    }

    /// Adds a node.
    pub fn and(mut self, node: impl Into<String>) -> Self {
        let node = node.into();
        if node != END {
            self.0.push(Target { node, item: None });
        }
        self
    }

    /// Adds a node with an item of its own.
    pub fn and_send(mut self, node: impl Into<String>, item: impl Into<Value>) -> Self {
        self.0.push(Target {
            node: node.into(),
            item: Some(item.into()),
        });
        self
    }

    /// The nodes, in order.
    pub fn targets(&self) -> &[Target] {
        &self.0
    }

    /// Whether there is nowhere to go.
    pub fn is_end(&self) -> bool {
        self.0.is_empty()
    }
}

impl From<&str> for Next {
    fn from(node: &str) -> Self {
        Next::to(node)
    }
}

impl From<String> for Next {
    fn from(node: String) -> Self {
        Next::to(node)
    }
}

impl<T: Into<String>> From<Vec<T>> for Next {
    fn from(nodes: Vec<T>) -> Self {
        Next::all(nodes)
    }
}

type RouteFn<S> = Arc<dyn Fn(&S) -> Next + Send + Sync>;

#[derive(Clone)]
struct Route<S> {
    f: RouteFn<S>,
    /// Where it may lead, if declared.
    targets: Option<Vec<String>>,
}

#[derive(Clone)]
pub(crate) struct NodeEntry<S> {
    pub node: Arc<dyn Node<S>>,
    pub options: NodeOptions,
}

/// A graph being put together. [`compile`](Self::compile) checks it and returns a [`Graph`] to run.
///
/// Nodes run in steps: all nodes reached in one step run at the same time on the same state, their updates are combined
/// by the state's reducers, and then the edges decide the next step.
///
/// ```
/// # use ruxiq_graph::*;
/// # #[derive(Clone, Default, serde::Serialize, serde::Deserialize, GraphState)]
/// # struct Review { topic: String, draft: String, good: bool }
/// # fn main() -> Result<()> {
/// # let draft = |_: Review, _: NodeCtx| async { Ok(Review::update().draft("...")) };
/// # let check = |_: Review, _: NodeCtx| async { Ok(Review::update().good(true)) };
/// let graph = StateGraph::<Review>::new("review")
///     .node("draft", draft)
///     .node("check", check)
///     .edge(START, "draft")
///     .edge("draft", "check")
///     .route("check", |s: &Review| if s.good { END } else { "draft" })
///     .compile()?;
/// # Ok(()) }
/// ```
pub struct StateGraph<S: GraphState> {
    g: Inner<S>,
    errors: Vec<String>,
}

#[derive(Clone)]
pub(crate) struct Inner<S> {
    pub name: String,
    pub initial: S,
    pub nodes: BTreeMap<String, NodeEntry<S>>,
    edges: BTreeMap<String, Vec<String>>,
    routes: BTreeMap<String, Vec<Route<S>>>,
    joins: Vec<(BTreeSet<String>, String)>,
    pub before: BTreeSet<String>,
    pub after: BTreeSet<String>,
    pub client_fields: Option<BTreeSet<String>>,
    pub recursion_limit: usize,
    pub max_concurrency: usize,
    pub store: Option<Arc<dyn CheckpointStore>>,
    #[cfg(feature = "memory")]
    pub memory: Option<Arc<ruxiq_memory::MemoryManager>>,
}

impl<S: GraphState + Default> StateGraph<S> {
    /// A graph whose threads start from `S::default()`. The name is part of every thread's key, so keep it stable.
    pub fn new(name: impl Into<String>) -> Self {
        Self::starting_with(name, S::default())
    }
}

impl<S: GraphState> StateGraph<S> {
    /// A graph whose threads start from `initial`.
    pub fn starting_with(name: impl Into<String>, initial: S) -> Self {
        Self {
            g: Inner {
                name: name.into(),
                initial,
                nodes: BTreeMap::new(),
                edges: BTreeMap::new(),
                routes: BTreeMap::new(),
                joins: vec![],
                before: BTreeSet::new(),
                after: BTreeSet::new(),
                client_fields: None,
                recursion_limit: 25,
                max_concurrency: 16,
                store: None,
                #[cfg(feature = "memory")]
                memory: None,
            },
            errors: vec![],
        }
    }

    /// Adds an async function `(state, ctx) -> Ok(update)` as a node.
    pub fn node<F, Fut, R>(self, name: impl Into<String>, f: F) -> Self
    where
        F: Fn(S, NodeCtx) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = NodeResult<R>> + Send + 'static,
        R: IntoCommand<S> + Send + 'static,
    {
        self.add_node(name, FnNode::new(f))
    }

    /// Adds a [`Node`]: a built-in one ([`AgentNode`](crate::AgentNode), [`Subgraph`](crate::Subgraph), ...) or your own.
    pub fn add_node(mut self, name: impl Into<String>, node: impl Node<S> + 'static) -> Self {
        let name = name.into();
        if name.is_empty() || name == START || name == END {
            self.errors
                .push(format!("`{name}` cannot be used as a node name"));
        }
        let entry = NodeEntry {
            node: Arc::new(node),
            options: NodeOptions::default(),
        };
        if self.g.nodes.insert(name.clone(), entry).is_some() {
            self.errors.push(format!("there are two nodes `{name}`"));
        }
        self
    }

    /// Retries, a timeout and drawing hints for a node added before.
    pub fn options(mut self, node: &str, options: NodeOptions) -> Self {
        match self.g.nodes.get_mut(node) {
            Some(e) => e.options = options,
            None => self.errors.push(format!(
                "options are given for `{node}`, which is not a node"
            )),
        }
        self
    }

    /// `to` runs after `from`. Several edges from one node run their targets at the same time. A node without any way
    /// onwards ends its path.
    pub fn edge(mut self, from: impl Into<String>, to: impl Into<String>) -> Self {
        self.g.edges.entry(from.into()).or_default().push(to.into());
        self
    }

    /// `to` runs once **all** of `from` have finished, however many steps apart.
    pub fn join<T: Into<String>>(
        mut self,
        from: impl IntoIterator<Item = T>,
        to: impl Into<String>,
    ) -> Self {
        self.g
            .joins
            .push((from.into_iter().map(Into::into).collect(), to.into()));
        self
    }

    /// Decides where to go after `from` by looking at the state, as it is after the whole step.
    pub fn route<F, N>(self, from: impl Into<String>, router: F) -> Self
    where
        F: Fn(&S) -> N + Send + Sync + 'static,
        N: Into<Next>,
    {
        self.add_route(from.into(), None, Arc::new(move |s| router(s).into()))
    }

    /// Like [`route`](Self::route) with the possible targets declared: they are checked, and drawn by
    /// [`Graph::mermaid`].
    pub fn route_to<F, N, T>(
        self,
        from: impl Into<String>,
        targets: impl IntoIterator<Item = T>,
        router: F,
    ) -> Self
    where
        F: Fn(&S) -> N + Send + Sync + 'static,
        N: Into<Next>,
        T: Into<String>,
    {
        let targets = targets.into_iter().map(Into::into).collect();
        self.add_route(
            from.into(),
            Some(targets),
            Arc::new(move |s| router(s).into()),
        )
    }

    fn add_route(mut self, from: String, targets: Option<Vec<String>>, f: RouteFn<S>) -> Self {
        self.g
            .routes
            .entry(from)
            .or_default()
            .push(Route { f, targets });
        self
    }

    /// Stops before any of these nodes runs, so a person can look at (and change) the state. Carry on with
    /// [`Graph::continue_run`].
    pub fn interrupt_before<T: Into<String>>(mut self, nodes: impl IntoIterator<Item = T>) -> Self {
        self.g.before.extend(nodes.into_iter().map(Into::into));
        self
    }

    /// Stops after any of these nodes ran, if there is more to do.
    pub fn interrupt_after<T: Into<String>>(mut self, nodes: impl IntoIterator<Item = T>) -> Self {
        self.g.after.extend(nodes.into_iter().map(Into::into));
        self
    }

    /// Saves every step, which threads, interrupts, time travel and recovery from crashes need.
    pub fn checkpoints(mut self, store: Arc<dyn CheckpointStore>) -> Self {
        self.g.store = Some(store);
        self
    }

    /// Most steps in one run (default 25), so a cycle cannot go on forever.
    pub fn recursion_limit(mut self, steps: usize) -> Self {
        self.g.recursion_limit = steps.max(1);
        self
    }

    /// The state fields (by their JSON names) that clients of a server may set with their input; they also cannot
    /// overwrite a field that has a reducer. Without this they may set **every** field, so use it whenever the state holds
    /// anything clients must not decide, such as an `approved` flag. Runs started from code are not restricted.
    pub fn client_fields<T: Into<String>>(mut self, fields: impl IntoIterator<Item = T>) -> Self {
        self.g.client_fields = Some(fields.into_iter().map(Into::into).collect());
        self
    }

    /// Most nodes running at the same time (default 16).
    pub fn max_concurrency(mut self, nodes: usize) -> Self {
        self.g.max_concurrency = nodes.max(1);
        self
    }

    /// Long-term memory for the nodes, shared by all threads: see [`NodeCtx::memory`].
    #[cfg(feature = "memory")]
    pub fn memory(mut self, memory: Arc<ruxiq_memory::MemoryManager>) -> Self {
        self.g.memory = Some(memory);
        self
    }

    /// Checks that the graph fits together. Every problem found is in the error.
    pub fn compile(self) -> Result<Graph<S>> {
        let (g, mut errors) = (self.g, self.errors);
        let is_node = |n: &str| g.nodes.contains_key(n);
        let mut check = |what: &str, from: &str, to: Option<&str>| {
            if from != START && !is_node(from) {
                errors.push(format!("{what} starts at `{from}`, which is not a node"));
            }
            if let Some(to) = to.filter(|t| *t != END && !is_node(t)) {
                errors.push(format!(
                    "{what} from `{from}` leads to `{to}`, which is not a node"
                ));
            }
        };
        for (from, tos) in &g.edges {
            for to in tos {
                check("an edge", from, Some(to));
            }
        }
        for (from, routes) in &g.routes {
            check("a route", from, None);
            for to in routes.iter().flat_map(|r| r.targets.iter().flatten()) {
                check("a route", from, Some(to));
            }
        }
        for (from, to) in &g.joins {
            for f in from {
                check("a join", f, Some(to));
            }
        }
        for (name, e) in &g.nodes {
            for to in &e.options.leads_to {
                check("`leads_to`", name, Some(to));
            }
        }
        for (_, to) in g.joins.iter().filter(|(from, _)| from.is_empty()) {
            errors.push(format!("the join to `{to}` waits for no node"));
        }
        for n in g.before.iter().chain(&g.after).filter(|n| !is_node(n)) {
            errors.push(format!("an interrupt is set on `{n}`, which is not a node"));
        }
        if !g.edges.contains_key(START) && !g.routes.contains_key(START) {
            errors.push("nothing leads from START to a first node".into());
        }
        if errors.is_empty() {
            Ok(Graph(Arc::new(g)))
        } else {
            Err(GraphError::Invalid(errors.join("; ")))
        }
    }
}

/// A graph ready to run. Cheap to clone and safe to share.
pub struct Graph<S: GraphState>(pub(crate) Arc<Inner<S>>);

impl<S: GraphState> Clone for Graph<S> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<S: GraphState> Graph<S> {
    /// The graph's name.
    pub fn name(&self) -> &str {
        &self.0.name
    }

    /// Its node names.
    pub fn nodes(&self) -> impl Iterator<Item = &str> {
        self.0.nodes.keys().map(String::as_str)
    }

    /// The same graph with another checkpoint store.
    pub fn with_checkpoints(&self, store: Arc<dyn CheckpointStore>) -> Self {
        let mut g = (*self.0).clone();
        g.store = Some(store);
        Self(Arc::new(g))
    }

    /// The graph as a [Mermaid](https://mermaid.js.org) flowchart. Dotted lines are routes and commands; routes
    /// without declared targets are not drawn.
    pub fn mermaid(&self) -> String {
        let ids: BTreeMap<&str, String> = [START, END]
            .into_iter()
            .chain(self.nodes())
            .enumerate()
            .map(|(i, n)| (n, format!("n{i}")))
            .collect();
        let id = |n: &str| ids.get(n).cloned().unwrap_or_default();
        let mut out = String::from("flowchart TD\n");
        out += &format!("    {}([start])\n    {}([end])\n", id(START), id(END));
        for n in self.nodes() {
            let label = n.replace('"', "#quot;");
            out += &format!("    {}[\"{label}\"]\n", id(n));
        }
        for (from, tos) in &self.0.edges {
            for to in tos {
                out += &format!("    {} --> {}\n", id(from), id(to));
            }
        }
        for (from, to) in &self.0.joins {
            for f in from {
                out += &format!("    {} --> {}\n", id(f), id(to));
            }
        }
        let routes = self.0.routes.iter().flat_map(|(from, rs)| {
            rs.iter()
                .flat_map(|r| r.targets.iter().flatten())
                .map(move |to| (from, to))
        });
        let commands = self
            .0
            .nodes
            .iter()
            .flat_map(|(from, e)| e.options.leads_to.iter().map(move |to| (from, to)));
        for (from, to) in routes.chain(commands) {
            out += &format!("    {} -.-> {}\n", id(from), id(to));
        }
        for n in self.nodes() {
            let onwards = self.0.edges.contains_key(n)
                || self.0.routes.contains_key(n)
                || self.0.joins.iter().any(|(f, _)| f.contains(n))
                || !self.0.nodes[n].options.leads_to.is_empty();
            if !onwards {
                out += &format!("    {} --> {}\n", id(n), id(END));
            }
        }
        out
    }
}

impl<S: GraphState> Inner<S> {
    /// The tasks of the next step after `done` finished, in the order the nodes finished. A node reached several
    /// times runs once, except for [`Next::send`], which runs it once per item.
    pub fn advance(
        &self,
        state: &S,
        done: &[(&str, &Next)],
        joins: &mut BTreeMap<String, BTreeSet<String>>,
    ) -> Result<Vec<Task>> {
        let mut out: Vec<Task> = vec![];
        let mut add = |from: &str, t: Target, allowed: Option<&[String]>| -> Result<()> {
            let bad = |why| {
                Err(GraphError::BadTarget {
                    from: from.into(),
                    to: t.node.clone(),
                    why,
                })
            };
            if t.node == END {
                return Ok(());
            }
            if !self.nodes.contains_key(&t.node) {
                return bad("which is not a node");
            }
            if allowed.is_some_and(|a| !a.contains(&t.node)) {
                return bad("which is not one of the targets declared for it");
            }
            if t.item.is_some() || !out.iter().any(|o| o.node == t.node && o.item.is_none()) {
                out.push(Task::new(t.node, t.item));
            }
            Ok(())
        };
        let mut seen = BTreeSet::new();
        for (from, goto) in done {
            // a node run for several items leaves through its edges once
            if seen.insert(*from) {
                for to in self.edges.get(*from).into_iter().flatten() {
                    add(
                        from,
                        Target {
                            node: to.clone(),
                            item: None,
                        },
                        None,
                    )?;
                }
                for r in self.routes.get(*from).into_iter().flatten() {
                    for t in (r.f)(state).0 {
                        add(from, t, r.targets.as_deref())?;
                    }
                }
                for (sources, to) in &self.joins {
                    if !sources.contains(*from) {
                        continue;
                    }
                    let id = serde_json::json!([sources, to]).to_string();
                    let arrived = joins.entry(id.clone()).or_default();
                    arrived.insert(from.to_string());
                    if arrived == sources {
                        joins.remove(&id);
                        add(
                            from,
                            Target {
                                node: to.clone(),
                                item: None,
                            },
                            None,
                        )?;
                    }
                }
            }
            for t in &goto.0 {
                add(from, t.clone(), None)?;
            }
        }
        Ok(out)
    }
}
