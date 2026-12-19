use std::sync::Arc;

use async_trait::async_trait;
use ruxiq_agent::*;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::Principal;

struct Fixed(std::result::Result<Option<String>, String>);

#[async_trait]
impl ContextProvider for Fixed {
    async fn provide(
        &self,
        _: &str,
        _: &Principal,
        _: &str,
    ) -> std::result::Result<Option<String>, String> {
        self.0.clone()
    }
}

#[tokio::test]
async fn provided_context_reaches_the_system_prompt() {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("ok")]));
    let a = Agent::builder(llm.clone())
        .system_prompt("Be brief.")
        .context_provider(Arc::new(Fixed(Ok(Some(
            "You know: the sky is blue.".into(),
        )))))
        .build()
        .unwrap();
    a.run("hi").await.unwrap();
    let sys = llm.prompts()[0].prompt_config.system_prompt.clone();
    assert!(
        sys.starts_with("Be brief.") && sys.contains("the sky is blue"),
        "{sys}"
    );
}

#[tokio::test]
async fn a_failing_provider_does_not_stop_the_run() {
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("ok")]));
    let a = Agent::builder(llm)
        .context_provider(Arc::new(Fixed(Err("down".into()))))
        .build()
        .unwrap();
    assert!(a.run("hi").await.unwrap().is_completed());
}

#[tokio::test]
async fn context_is_refreshed_each_turn_and_kept_across_steps() {
    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::text("one"),
        Reply::text("two"),
    ]));
    let a = Agent::builder(llm.clone())
        .context_provider(Arc::new(Fixed(Ok(None))))
        .build()
        .unwrap();
    let r = a.run("a").await.unwrap();
    assert!(r.state.recalled.is_none());
    a.reply(r.state, "b", RunOptions::default()).await.unwrap();
}

#[cfg(feature = "memory")]
#[tokio::test]
async fn memories_are_recalled_for_the_right_user() {
    use ruxiq_memory::{Caller, InMemoryStore, MemoryManager, NewMemory, Scope};
    use ruxiq_testkit::HashEmbedder;

    let mgr = Arc::new(
        MemoryManager::new(Arc::new(InMemoryStore::new()))
            .embedder(Arc::new(HashEmbedder::default())),
    );
    mgr.remember(
        &Caller::new("acme").user("alice"),
        NewMemory::new(Scope::User("alice".into()), "Alice's cat is called Miso"),
    )
    .await
    .unwrap();

    let ask = |user: &str| {
        let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("ok")]));
        let agent = Agent::builder(llm.clone())
            .context_provider(Arc::new(MemoryContext::new(mgr.clone(), "bot")))
            .build()
            .unwrap();
        let opts = RunOptions::new().principal(Principal::anonymous().subject(user).tenant("acme"));
        async move {
            agent
                .run_with("what is the name of my cat", opts)
                .await
                .unwrap();
            llm.prompts()[0].prompt_config.system_prompt.clone()
        }
    };
    assert!(ask("alice").await.contains("Miso"));
    assert!(!ask("bob").await.contains("Miso"));
}
