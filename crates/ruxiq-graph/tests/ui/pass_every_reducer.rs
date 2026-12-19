//! Every reducer, the messages field and serde renames.
use std::collections::BTreeMap;

use ruxiq_graph::GraphState;
use ruxiq_graph::HasMessages;
use ruxiq_graph::Message;
use serde::{Deserialize, Serialize};

fn keep_max(current: &mut u32, update: u32) {
    *current = (*current).max(update);
}

fn push_len(current: &mut Vec<usize>, update: String) {
    current.push(update.len());
}

/// State with one field per reducer.
#[derive(Debug, Clone, Default, Serialize, Deserialize, GraphState)]
#[serde(rename_all = "camelCase")]
struct State {
    #[reducer(append)]
    #[graph(messages)]
    messages: Vec<Message>,
    /// Replaced on update.
    current_step: String,
    #[reducer(replace)]
    explicit: u8,
    #[reducer(merge)]
    notes: BTreeMap<String, String>,
    #[reducer(add)]
    count: u64,
    #[reducer(with = keep_max)]
    best: u32,
    #[reducer(with = push_len, update = String)]
    lengths: Vec<usize>,
    #[serde(rename = "who")]
    owner: Option<String>,
}

fn main() {
    let update = StateUpdate::default().count(2u64).current_step("plan".to_owned());
    let _ = update;
    let s = State::default();
    let _ = s.messages();
}
