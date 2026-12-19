//! Changing what a run does: hooks (edit requests, answer in place of the model or a tool, stop the run) and guards
//! (allow, rewrite or block text crossing the model boundary), built-in and your own.
//!
//! ```text
//! cargo run -p ruxiq --example hooks_and_guards --features agent,sec
//! ```

use ruxiq::agent::{
    FnHook, GuardContext, GuardVerdict, HookAction, HookContext, ModelRequest, ModelResponse,
};
use ruxiq::prelude::*;
use ruxiq::sec::{InjectionGuard, PiiGuard, ToolPolicy};
use ruxiq_testkit::{Reply, ScriptedLlm};
use serde_json::json;

/// A hook with its own state: tells the model the caller's locale.
struct Locale;

#[async_trait]
impl Hook for Locale {
    async fn before_model(
        &self,
        request: &mut ModelRequest,
        ctx: &HookContext<'_>,
    ) -> HookAction<ModelResponse> {
        if let Some(locale) = ctx.metadata.get("locale").and_then(|v| v.as_str()) {
            request
                .system
                .push_str(&format!("\nAnswer in the locale {locale}."));
        }
        HookAction::Continue
    }
}

/// A guard of your own: keeps an internal codename out of answers.
struct NoCodenames;

#[async_trait]
impl Guard for NoCodenames {
    async fn check_output(&self, text: &str, _ctx: &GuardContext<'_>) -> GuardVerdict {
        if text.contains("FALCON") {
            GuardVerdict::Block("mentions an internal codename".into())
        } else {
            GuardVerdict::Allow
        }
    }
}

/// Runs a database query.
///
/// # Arguments
/// * `sql` - The query.
#[tool]
async fn query(sql: String) -> String {
    format!("3 rows for `{sql}`")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let hooks = FnHook::new()
        // answer greetings without calling the model
        .before_model(|req, _| match req.messages.last() {
            Some(m) if m.content.trim().eq_ignore_ascii_case("hi") => {
                HookAction::Replace(ModelResponse::text("Hello!"))
            }
            _ => HookAction::Continue,
        })
        // keep tools away from production
        .before_tool(|_, args, _| {
            if args.to_string().contains("prod") {
                HookAction::Replace("Refused: production databases are off limits.".into())
            } else {
                HookAction::Continue
            }
        });

    let llm = Arc::new(ScriptedLlm::new(vec![
        Reply::call("query", json!({"sql": "select * from prod.users"})),
        Reply::text("I cannot query production."),
        Reply::text("Project FALCON ships in May."),
        Reply::text("Thanks, noted."),
    ]));
    let agent = Agent::builder(llm)
        .tool(Arc::new(query_tool()))
        .hook(Arc::new(hooks))
        .hook(Arc::new(Locale))
        .guard(Arc::new(InjectionGuard::new())) // ready-made guards from ruxiq-sec
        .guard(Arc::new(PiiGuard::new())) // redacts e-mail addresses, card numbers … in both directions
        .guard(Arc::new(ToolPolicy::new().deny(["shell"])))
        .guard(Arc::new(NoCodenames))
        .build()?;

    let greeting = agent.run("hi").await?;
    println!(
        "hi -> {} (the model was not called)",
        greeting.text().unwrap_or_default()
    );

    let opts = RunOptions::new().metadata("locale", json!("nb-NO"));
    let refused = agent.run_with("Count the users in prod", opts).await?;
    println!("prod -> {}", refused.text().unwrap_or_default());

    let blocked = agent.run("When does the new project ship?").await?;
    println!("codename -> {:?}", blocked.status); // Failed: the guard blocked the answer
    let pii = agent.run("Contact me at ada@example.com").await?;
    let seen = pii
        .state
        .messages
        .iter()
        .find(|m| m.role == Role::User)
        .map(|m| m.content.as_str());
    println!("pii -> the model saw {:?}", seen.unwrap_or_default());
    Ok(())
}
