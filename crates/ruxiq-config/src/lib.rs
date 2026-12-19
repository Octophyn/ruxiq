//! Build agents, tools, workflows and graphs from TOML, YAML or JSON.
//!
//! ```toml
//! [agent]
//! name = "researcher"
//! system_prompt = "You research topics and cite sources."
//!
//! [agent.model]
//! provider = "ollama"
//! model = "qwen3:4b"
//!
//! [agent.limits]
//! max_steps = 8
//!
//! [agent.tools]
//! use = ["search"]
//! [agent.tools.http]
//! hosts = ["en.wikipedia.org"]
//!
//! [agent.guards]
//! pii = true
//! injection = true
//! ```
//!
//! * Sources layer: files, environment overrides (`RUXIQ__AGENT__MODEL__MODEL=...`), inline text, or your
//!   own [`ConfigSource`] (a remote store). `${VAR}` and `${VAR:-default}` are filled in from the
//!   environment, so secrets stay out of files. Later sources win.
//! * [`Config::from_value`] checks the schema and names the exact key of any mistake or typo.
//! * [`Catalog`] supplies what code owns: custom tools and models referred to by name.
//! * [`Config::build`] returns an [`App`] of ready agents, workflows and graphs.
//! * [`Reloadable`] re-reads sources while running; a bad edit leaves the working settings in place.
//!
//! Workflows are declared as nodes with `after`, `when`, `retry`, `timeout_secs`, `map` and
//! `{{inputs.x}}` / `{{nodes.id.field}}` templates; see [`template`].
//!
//! Graphs ([`GraphSpec`]) are declared as `state` fields with reducers, `nodes`, `edges` and `routes`. They become
//! `ruxiq-graph` graphs: with cycles, threads, interrupts and streaming.
#![warn(missing_docs)]

mod build;
mod error;
#[cfg(feature = "graph")]
mod graphs;
mod services;
mod source;
mod spec;
pub mod template;

pub use build::{App, Catalog, LlmFactory, TaskCall};
pub use error::{ConfigError, Result};
pub use source::{
    ConfigSource, EnvSource, FileSource, Format, Reloadable, StringSource, load_all, merge, parse,
    substitute_env,
};
pub use spec::*;

impl Config {
    /// Loads and merges sources, then checks them against the schema.
    pub async fn load(sources: &[&dyn ConfigSource]) -> Result<Config> {
        Config::from_value(load_all(sources).await?)
    }
}
