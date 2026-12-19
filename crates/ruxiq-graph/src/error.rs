/// What nodes return on failure: any error (`?` converts it), or a plain message (`Err("no such order".into())`).
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// The result of a node.
pub type NodeResult<T> = std::result::Result<T, BoxError>;

/// A result with a [`GraphError`].
pub type Result<T> = std::result::Result<T, GraphError>;

/// What can go wrong building or running a graph. A failed run leaves the thread at its last checkpoint, with the
/// finished nodes of the failed step kept, so [`Graph::continue_run`](crate::Graph::continue_run) retries only what failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum GraphError {
    /// The graph does not fit together. Reported by [`StateGraph::compile`](crate::StateGraph::compile).
    #[error("invalid graph: {0}")]
    Invalid(String),

    /// The request cannot be carried out: nothing to resume, an update that does not fit the state...
    #[error("{0}")]
    Request(String),

    /// There is no such graph, thread or checkpoint (or it belongs to someone else).
    #[error("{0}")]
    NotFound(String),

    /// A node failed.
    #[error("node `{node}` failed: {source}")]
    Node {
        /// Which node.
        node: String,
        /// Its error.
        #[source]
        source: BoxError,
    },

    /// Two nodes replaced the same field in one step. Give the field a reducer, or run the nodes one after the other.
    #[error("nodes {} both set `{field}` in one step; give the field a reducer to combine them", .nodes.join(" and "))]
    Conflict {
        /// The field.
        field: String,
        /// The nodes that set it.
        nodes: Vec<String>,
    },

    /// A router or command named a node that does not exist (or, for routers with declared targets, is not one of them).
    #[error("`{from}` leads to `{to}`, {why}")]
    BadTarget {
        /// The node or router.
        from: String,
        /// The target it named.
        to: String,
        /// What is wrong with it.
        why: &'static str,
    },

    /// The run took this many steps without reaching the end. Raise the limit, or fix the cycle that never ends;
    /// the thread can be continued.
    #[error("the graph did not finish within {0} steps")]
    RecursionLimit(usize),

    /// Another run moved this thread on at the same time (in this process or another one). Nothing was overwritten.
    #[error("the thread was changed by another run at the same time")]
    Concurrent,

    /// A run of this thread is in progress and the double-text policy is to refuse.
    #[error("a run of this thread is already in progress")]
    Busy,

    /// This needs a checkpoint store and the graph has none.
    #[error("no checkpoint store is configured, which {0} needs")]
    NoStore(&'static str),

    /// The checkpoint store failed.
    #[error("checkpoint store error: {0}")]
    Store(String),
}
