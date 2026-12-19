//! The examples check their own results; this keeps them true.

macro_rules! examples {
    ($($(#[$m:meta])* $name:ident = $path:literal;)*) => {$(
        $(#[$m])*
        #[path = $path]
        mod $name;

        $(#[$m])*
        #[test]
        fn $name() {
            $name::main().unwrap();
        }
    )*};
}

examples! {
    agents = "../examples/graph_agents.rs";
    branching = "../examples/graph_branching.rs";
    human_in_the_loop = "../examples/graph_human_in_the_loop.rs";
    map_reduce = "../examples/graph_map_reduce.rs";
    #[cfg(feature = "memory")]
    memory = "../examples/graph_memory.rs";
    streaming = "../examples/graph_streaming.rs";
    subgraphs = "../examples/graph_subgraphs.rs";
    time_travel = "../examples/graph_time_travel.rs";
}
