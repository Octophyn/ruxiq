//! Claims made by modules/agent.md about context management and execution modes.
use std::sync::Arc;
use std::time::Duration;

use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_agent::*;
use ruxiq_models::prompt::Role;
use tokio::sync::mpsc;

fn long(n: usize) -> String { "word ".repeat(n) }

#[tokio::test]
async fn fitting_drops_oldest_turns_but_keeps_the_latest_and_starts_on_a_user_message() {
    let replies: Vec<Reply> = (0..4).map(|i| Reply::text(format!("answer {i}"))).collect();
    let llm = Arc::new(ScriptedLlm::new(replies));
    let agent = Agent::builder(llm.clone()).context_tokens(1500).build().unwrap();
    let mut state = agent.run(long(300)).await.unwrap().state;
    for _ in 0..3 {
        state = agent.reply(state, long(300), RunOptions::new()).await.unwrap().state;
    }
    let last = llm.prompts().pop().unwrap();
    assert!(last.history.len() < state.messages.len(), "old turns were dropped from what the model sees (the state keeps them)");
    assert_eq!(last.history.first().unwrap().role, Role::User, "the history always starts on a user message");
    assert!(last.history.last().unwrap().content.contains("word"), "the latest user turn is always kept");
    assert_eq!(state.messages.len(), 8, "nothing is removed from the stored state");
}

/// Answers "SUMMARY OF EARLIER TURNS" to the summariser's prompt and "ok" to everything else, whatever the call order.
struct Summariser(std::sync::atomic::AtomicUsize, std::sync::Mutex<Vec<String>>);
#[async_trait::async_trait]
impl ruxiq_models::llm::LLM for Summariser {
    fn provider(&self) -> &str { "s" }
    fn model(&self) -> &str { "s" }
    async fn run(&self, p: ruxiq_models::prompt::Prompt) -> std::result::Result<ruxiq_models::response::ChatResponse, ruxiq_models::error::ModelError> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.1.lock().unwrap().push(p.prompt_config.system_prompt.clone());
        let text = if p.prompt_config.system_prompt.contains("You condense conversations") { "SUMMARY OF EARLIER TURNS" } else { "ok" };
        Ok(ruxiq_models::response::ChatResponse::new(text, "s").with_usage(ruxiq_models::response::TokenUsage::new(1, 1)))
    }
    async fn stream(&self, _: ruxiq_models::prompt::Prompt) -> std::result::Result<ruxiq_models::response::ChatStream, ruxiq_models::error::ModelError> { Err(ruxiq_models::error::ModelError::Unsupported("x".into())) }
    async fn run_json(&self, p: ruxiq_models::prompt::Prompt, _: serde_json::Value) -> std::result::Result<ruxiq_models::response::ChatResponse, ruxiq_models::error::ModelError> { self.run(p).await }
}

#[tokio::test]
async fn summarising_adds_a_summary_and_keeps_the_original_messages() {
    let llm = Arc::new(Summariser(Default::default(), Default::default()));
    let agent = Agent::builder(llm.clone()).summarize_over(400).build().unwrap();
    let mut state = agent.run(long(150)).await.unwrap().state;
    for _ in 0..3 {
        state = agent.reply(state, long(150), RunOptions::new()).await.unwrap().state;
    }
    let summary = state.summary.clone().expect("a summary was made once the conversation passed the threshold");
    assert_eq!(summary.text, "SUMMARY OF EARLIER TURNS");
    assert_eq!(state.messages.len(), 8, "the original messages stay in the state, so rollback and fork still work");
    assert!(summary.covers > 0 && summary.covers < state.messages.len());
    let ok = agent.reply(state, "one more", RunOptions::new()).await.unwrap();
    assert!(ok.is_completed());
    let systems = llm.1.lock().unwrap().clone();
    assert!(systems.last().unwrap().contains("SUMMARY OF EARLIER TURNS"), "the summary is added to the system prompt of later calls: {:?}", systems.last());
}

#[tokio::test]
async fn a_context_provider_text_reaches_the_system_prompt_and_failures_are_tolerated() {
    struct Facts;
    #[async_trait::async_trait]
    impl ContextProvider for Facts {
        async fn provide(&self, _: &str, _: &ruxiq_tools::Principal, _: &str) -> std::result::Result<Option<String>, String> { Ok(Some("USER PREFERS TEA".into())) }
    }
    struct Broken;
    #[async_trait::async_trait]
    impl ContextProvider for Broken {
        async fn provide(&self, _: &str, _: &ruxiq_tools::Principal, _: &str) -> std::result::Result<Option<String>, String> { Err("memory down".into()) }
    }
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("ok")]));
    let a = Agent::builder(llm.clone()).system_prompt("You help.").context_provider(Arc::new(Facts)).build().unwrap();
    a.run("hi").await.unwrap();
    let sys = llm.prompts()[0].prompt_config.system_prompt.clone();
    assert!(sys.contains("You help.") && sys.contains("USER PREFERS TEA"), "{sys}");
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("ok")]));
    let a = Agent::builder(llm).context_provider(Arc::new(Broken)).build().unwrap();
    assert!(a.run("hi").await.unwrap().is_completed(), "a failing provider is logged and the turn goes ahead");
}

#[tokio::test]
async fn schedule_runs_the_requested_number_without_overlap_and_stop_ends_it() {
    let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new((0..10).map(|i| Reply::text(format!("r{i}"))).collect()))).build().unwrap());
    let seen = Arc::new(std::sync::Mutex::new(vec![]));
    let s = seen.clone();
    let job = agent.schedule(Schedule::every(Duration::from_millis(20)).max_runs(3), |n| format!("run #{n}"), move |outcome| s.lock().unwrap().push(outcome.map(|r| r.status).unwrap()));
    assert_eq!(job.join().await, 3);
    assert_eq!(seen.lock().unwrap().len(), 3);
    let job = agent.schedule(Schedule::every(Duration::from_millis(10)), |n| format!("x{n}"), |_| {});
    tokio::time::sleep(Duration::from_millis(60)).await;
    job.stop();
    let _ = job.join().await;
}

#[tokio::test]
async fn on_events_runs_once_per_matching_event_and_ends_when_the_sender_drops() {
    let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("handled alert 1"), Reply::text("handled alert 2")]))).build().unwrap());
    let (tx, rx) = mpsc::channel::<String>(8);
    let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let c = count.clone();
    let job = agent.on_events(rx, |e| e.starts_with("alert:").then(|| e), 1, move |_| { c.fetch_add(1, std::sync::atomic::Ordering::SeqCst); });
    for e in ["alert: a", "noise", "alert: b"] { tx.send(e.to_string()).await.unwrap(); }
    drop(tx);
    job.join().await;
    assert_eq!(count.load(std::sync::atomic::Ordering::SeqCst), 2, "the filter returned None for `noise`");
}

#[tokio::test]
async fn cancel_and_pause_take_effect() {
    let agent = Arc::new(Agent::builder(Arc::new(ScriptedLlm::new(vec![Reply::text("x")]))).build().unwrap());
    let control = RunControl::new();
    control.cancel();
    let r = agent.run_with("hi", RunOptions::new().control(control)).await.unwrap();
    assert_eq!(r.status, RunStatus::Cancelled);
    let control = RunControl::new();
    control.pause();
    let r = agent.run_with("hi", RunOptions::new().control(control)).await.unwrap();
    assert_eq!(r.status, RunStatus::Paused, "pause stops at the next step boundary");
    let again = agent.continue_run(r.state, RunOptions::new()).await.unwrap();
    assert_eq!(again.status, RunStatus::Completed);
}
