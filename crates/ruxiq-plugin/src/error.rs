#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
/// What can go wrong loading, running or unloading plugins.
pub enum PluginError {
    /// The manifest file is missing or wrong.
    #[error("invalid plugin manifest `{path}`: {message}")]
    Manifest {
        /// The manifest file.
        path: String,
        /// What is wrong with it.
        message: String,
    },
    /// The plugin was built for a different plugin API.
    #[error("plugin `{plugin}` needs plugin API version {wanted}, this host provides {have}")]
    ApiVersion {
        /// The plugin.
        plugin: String,
        /// The API version it was built for.
        wanted: u32,
        /// The API version this host provides.
        have: u32,
    },
    /// A plugin with this name is already loaded.
    #[error("plugin `{0}` is already loaded")]
    Duplicate(String),
    #[error("plugin `{plugin}` requires `{requirement}`, which is not satisfied: {why}")]
    /// A plugin this one needs is missing or has the wrong version.
    Requirement {
        /// The plugin with the requirement.
        plugin: String,
        /// What it requires, e.g. `other >=1.2`.
        requirement: String,
        /// Why it is not met.
        why: String,
    },
    /// Two plugins (or a plugin and the host) offer the same name.
    #[error("plugin `{plugin}` offers {kind} `{name}`, which already exists")]
    Conflict {
        /// The plugin that offered the name second.
        plugin: String,
        /// What the name is for: `tool`, `model`, …
        kind: &'static str,
        /// The name.
        name: String,
    },
    /// No plugin with this name is loaded.
    #[error("plugin `{0}` is not loaded")]
    NotLoaded(String),
    /// Unloading would break another plugin.
    #[error("plugin `{plugin}` is needed by `{dependent}`")]
    InUse {
        /// The plugin to unload.
        plugin: String,
        /// The plugin that needs it.
        dependent: String,
    },
    /// The plugin failed while being set up or used.
    #[error("plugin `{plugin}` failed: {message}")]
    Failed {
        /// The plugin.
        plugin: String,
        /// What went wrong.
        message: String,
    },
    /// The plugin asks for isolation this machine cannot provide.
    #[error("plugin `{plugin}` cannot be isolated: {message}")]
    Isolation {
        /// The plugin.
        plugin: String,
        /// Why isolation is not possible.
        message: String,
    },
}

/// A result with a [`PluginError`].
pub type Result<T> = std::result::Result<T, PluginError>;
