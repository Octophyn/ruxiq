//! `init` and `new`: starting files.

use std::path::{Path, PathBuf};

use ruxiq_config::{Config, ConfigError};

pub const INIT_CONFIG: &str = r##"# Ruxiq configuration. Run `ruxiq check`, then `ruxiq run assistant "hello"`.
# ${NAME} reads an environment variable; ${NAME:-default} gives it a default.
# Override anything from the environment: RUXIQ__AGENTS__ASSISTANT__LIMITS__MAX_STEPS=4

[agents.assistant]
system_prompt = "You are a helpful assistant. Be concise."

[agents.assistant.model]
provider = "ollama"
model = "${RUXIQ_MODEL:-qwen3:4b}"

[agents.assistant.limits]
max_steps = 8

# Hosted models work the same way:
#   provider = "openai"     model = "..."   api_key_env = "OPENAI_API_KEY"      (base_url for compatible servers)
#   provider = "anthropic"  model = "..."   api_key_env = "ANTHROPIC_API_KEY"
#   provider = "gemini"     model = "..."   api_key_env = "GEMINI_API_KEY"      (or project = "..." for Vertex AI)
# A remote Ollama: base_url = "http://gpu-box:11434" (or set OLLAMA_HOST).

# Give the agent tools. This one may only read inside the directory it is given:
# [agents.assistant.tools.files]
# root = "."
# writable = false

# Dangerous tools wait for your approval by default. Make it explicit with:
# [agents.assistant.approval]
# require = ["run_*"]

# Guardrails:
# [agents.assistant.guards]
# pii = true
# injection = true

# Keep runs, so they can be looked up and approvals answered over `ruxiq serve` (one host):
# [store]
# runs_dir = "runs"
# threads = "threads.db"   # the threads of graphs
# Or PostgreSQL, shared by any number of hosts (it holds the job queue and the threads of graphs too):
# [store]
# postgres = "${DATABASE_URL}"
"##;

pub fn agent_block(name: &str, model: &str) -> String {
    format!(
        "\n[agents.{name}]\nsystem_prompt = \"You are {name}.\"\n\n[agents.{name}.model]\nprovider = \"ollama\"\nmodel = \"{model}\"\n\n[agents.{name}.limits]\nmax_steps = 8\n"
    )
}

pub fn workflow_block(name: &str, agent: &str) -> String {
    format!(
        "\n[workflows.{name}]\n\n[[workflows.{name}.nodes]]\nid = \"draft\"\nagent = \"{agent}\"\ninput = \"{{{{inputs.task}}}}\"\n\n[[workflows.{name}.nodes]]\nid = \"review\"\nafter = [\"draft\"]\napproval = \"Publish this? {{{{nodes.draft.text}}}}\"\n"
    )
}

pub fn graph_block(name: &str, agent: &str) -> String {
    format!(
        r#"
[graphs.{name}]

[graphs.{name}.state]
task = {{}}
draft = {{}}
feedback = {{ default = "" }}

[[graphs.{name}.nodes]]
id = "write"
agent = "{agent}"
input = "{{{{state.task}}}} {{{{state.feedback}}}}"
output = "draft"

[[graphs.{name}.nodes]]
id = "review"
interrupt = "{{{{state.draft}}}}\n\nAnswer ok to accept, or say what to change."
output = "feedback"

[[graphs.{name}.edges]]
from = "START"
to = "write"

[[graphs.{name}.edges]]
from = "write"
to = "review"

[[graphs.{name}.routes]]
from = "review"
cases = [{{ when = "{{{{state.feedback}}}} == ok", to = "END" }}]
else = "write"
"#
    )
}

pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// Writes the starting files into `dir`. Existing files are kept unless `force`.
pub fn init(dir: &Path, force: bool) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let config = dir.join("ruxiq.toml");
    if config.exists() && !force {
        return Err(format!(
            "{} already exists (use --force to overwrite)",
            config.display()
        ));
    }
    std::fs::write(&config, INIT_CONFIG).map_err(|e| e.to_string())?;
    let mut written = vec![config];
    let ignore = dir.join(".gitignore");
    let existing = std::fs::read_to_string(&ignore).unwrap_or_default();
    if !existing.lines().any(|l| l.trim() == "ruxiq.local.toml") {
        let mut text = existing;
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str("ruxiq.local.toml\n");
        std::fs::write(&ignore, text).map_err(|e| e.to_string())?;
        written.push(ignore);
    }
    Ok(written)
}

/// Appends `block` to the config file after checking the result still parses and the name is free.
pub async fn append(path: &Path, kind: &str, name: &str, block: &str) -> Result<(), String> {
    if !valid_name(name) {
        return Err(format!(
            "`{name}` is not a valid name: use letters, digits, `-` and `_`"
        ));
    }
    let existing = std::fs::read_to_string(path).map_err(|e| {
        format!(
            "cannot read {}: {e} (run `ruxiq init` first)",
            path.display()
        )
    })?;
    if path.extension().and_then(|e| e.to_str()) != Some("toml") {
        return Err(format!(
            "`new` edits TOML files; {} is not one",
            path.display()
        ));
    }
    if let Ok(cfg) = parse_text(&existing).await {
        let taken = match kind {
            "agent" => cfg.agents.contains_key(name),
            "graph" => cfg.graphs.contains_key(name),
            _ => cfg.workflows.contains_key(name),
        };
        if taken {
            return Err(format!("a {kind} called `{name}` already exists"));
        }
    }
    let combined = format!(
        "{}{block}",
        if existing.ends_with('\n') {
            existing.clone()
        } else {
            format!("{existing}\n")
        }
    );
    parse_text(&combined)
        .await
        .map_err(|e| format!("the new {kind} would make the file invalid: {e}"))?;
    std::fs::write(path, combined).map_err(|e| e.to_string())
}

async fn parse_text(text: &str) -> Result<Config, ConfigError> {
    use ruxiq_config::{Format, StringSource};
    Config::load(&[&StringSource::new(text, Format::Toml).with_env(|n| Some(format!("<{n}>")))])
        .await
}
