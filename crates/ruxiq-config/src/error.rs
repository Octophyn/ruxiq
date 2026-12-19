/// What can go wrong loading a configuration or building from it.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ConfigError {
    /// A file could not be read.
    #[error("cannot read `{path}`: {message}")]
    Io {
        /// The file.
        path: String,
        /// What went wrong.
        message: String,
    },
    /// The text is not valid TOML/YAML/JSON.
    #[error("cannot parse {source_name}: {message}")]
    Parse {
        /// The source's name (a path, `env`, …).
        source_name: String,
        /// What is wrong.
        message: String,
    },
    /// `${NAME}` was used but the variable is not set and no default was given.
    #[error("environment variable `{0}` is not set (use `${{{0}:-default}}` to give it a default)")]
    MissingEnv(String),
    /// The settings do not fit the schema. The path says where.
    #[error("invalid configuration at `{path}`: {message}")]
    Invalid {
        /// Where in the settings, such as `agents.support.model`.
        path: String,
        /// What is wrong.
        message: String,
    },
    /// Something the configuration refers to does not exist (a tool, an agent, a model).
    #[error("{0}")]
    Unresolved(String),
    /// Building a component failed.
    #[error("cannot build {what}: {message}")]
    Build {
        /// What was being built.
        what: String,
        /// What went wrong.
        message: String,
    },
}

/// A result with a [`ConfigError`].
pub type Result<T> = std::result::Result<T, ConfigError>;

impl ConfigError {
    pub(crate) fn build(what: impl Into<String>, message: impl ToString) -> Self {
        Self::Build {
            what: what.into(),
            message: message.to_string(),
        }
    }
}
