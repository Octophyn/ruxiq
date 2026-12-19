//! Extending Ruxiq with third-party code.
//!
//! * [`Plugin`] — a named, versioned bundle of tools, models, observers and guards, loaded in-process
//!   (trusted code you compile in).
//! * [`ProcessPlugin`] — a plugin that is a separate program speaking MCP, in any language, started inside a
//!   Bubblewrap sandbox (private filesystem, no network unless it asks). Discover them in a directory with
//!   [`ProcessPlugin::discover`].
//! * [`PluginManager`] — loads plugins in dependency order, checks API and version requirements, refuses
//!   name conflicts, and can disable or unload a plugin at run time.
//!
//! The manager hands back plain tools, models, observers and guards, which `ruxiq-config` adds to its catalog.
#![warn(missing_docs)]

mod error;
mod manager;
mod manifest;
mod plugin;
mod process;

pub use error::{PluginError, Result};
pub use manager::{PluginInfo, PluginManager};
pub use manifest::{Manifest, PLUGIN_API_VERSION, parse_version, satisfies};
pub use plugin::{Plugin, Registrar};
pub use process::{ProcessOptions, ProcessPlugin};
