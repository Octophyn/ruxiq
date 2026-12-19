use ruxiq_graph::GraphState;

#[derive(Clone, Default, serde::Serialize, serde::Deserialize, GraphState)]
struct Tuple(u32);

#[derive(Clone, serde::Serialize, serde::Deserialize, GraphState)]
enum E {
    A,
}

#[derive(Clone, Default, serde::Serialize, serde::Deserialize, GraphState)]
struct Generic<T> {
    x: T,
}

fn main() {}
