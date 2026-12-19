use ruxiq_graph::GraphState;
use ruxiq_graph::Message;

#[derive(Clone, Default, serde::Serialize, serde::Deserialize, GraphState)]
struct Unknown {
    #[reducer(sum)]
    x: u32,
}

#[derive(Clone, Default, serde::Serialize, serde::Deserialize, GraphState)]
struct Two {
    #[reducer(add)]
    #[reducer(replace)]
    x: u32,
}

#[derive(Clone, Default, serde::Serialize, serde::Deserialize, GraphState)]
struct UpdateWithoutWith {
    #[reducer(append, update = u32)]
    x: Vec<u32>,
}

#[derive(Clone, Default, serde::Serialize, serde::Deserialize, GraphState)]
struct MessagesNotAppended {
    #[graph(messages)]
    messages: Vec<Message>,
}

#[derive(Clone, Default, serde::Serialize, serde::Deserialize, GraphState)]
struct TwoMessageFields {
    #[reducer(append)]
    #[graph(messages)]
    a: Vec<Message>,
    #[reducer(append)]
    #[graph(messages)]
    b: Vec<Message>,
}

fn main() {}
