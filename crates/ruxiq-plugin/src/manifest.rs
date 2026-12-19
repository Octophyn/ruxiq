use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

/// The plugin API this host provides. A plugin built for another version is refused.
pub const PLUGIN_API_VERSION: u32 = 1;

/// A plugin's identity and needs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// The plugin's unique name.
    pub name: String,
    /// Its version (semantic versioning).
    pub version: String,
    /// What it does, for people.
    #[serde(default)]
    pub description: String,
    /// The plugin API version it was built for.
    #[serde(default = "api_default")]
    pub api_version: u32,
    /// Other plugins this one needs, with a version requirement (`>=1.2.0`, `^1.0.0`, `=2.1.0`).
    #[serde(default)]
    pub requires: std::collections::BTreeMap<String, String>,
    /// What the plugin says it will use: `network`, `filesystem`, `process`... Shown to whoever installs it.
    #[serde(default)]
    pub permissions: Vec<String>,
}

fn api_default() -> u32 {
    PLUGIN_API_VERSION
}

impl Manifest {
    /// A manifest for the plugin `name` at `version`, built for this host's plugin API.
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            description: String::new(),
            api_version: PLUGIN_API_VERSION,
            requires: Default::default(),
            permissions: vec![],
        }
    }

    /// What the plugin does.
    pub fn description(mut self, d: impl Into<String>) -> Self {
        self.description = d.into();
        self
    }

    /// Needs the plugin `plugin` at a version matching `requirement` (`>=1.2.0`, `^1.0.0`, …).
    pub fn requires(mut self, plugin: impl Into<String>, requirement: impl Into<String>) -> Self {
        self.requires.insert(plugin.into(), requirement.into());
        self
    }

    /// Declares something the plugin will use (`network`, `filesystem`, `process`, …).
    pub fn permission(mut self, p: impl Into<String>) -> Self {
        self.permissions.push(p.into());
        self
    }

    /// Names must work as prefixes of tool names.
    pub fn valid_name(&self) -> bool {
        !self.name.is_empty()
            && self.name.len() <= 32
            && self
                .name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    }
}

/// `major.minor.patch`, with missing parts as zero.
pub fn parse_version(s: &str) -> Option<(u64, u64, u64)> {
    let core = s.trim().trim_start_matches('v').split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let mut next = || parts.next().map(|p| p.parse::<u64>()).unwrap_or(Ok(0)).ok();
    let v = (next()?, next()?, next()?);
    parts.next().is_none().then_some(v)
}

/// Whether `version` meets `requirement`: `>=1.2`, `>1`, `=1.2.3`, `^1.2` (same major, at least 1.2), or a bare version (same as `^`).
pub fn satisfies(version: &str, requirement: &str) -> Result<bool, String> {
    let have = parse_version(version).ok_or_else(|| format!("`{version}` is not a version"))?;
    let req = requirement.trim();
    let (op, rest) = ["^", ">=", "=", ">"]
        .iter()
        .find_map(|op| req.strip_prefix(op).map(|r| (*op, r)))
        .unwrap_or(("^", req));
    let want = parse_version(rest)
        .ok_or_else(|| format!("`{requirement}` is not a version requirement"))?;
    let ord = have.cmp(&want);
    Ok(match op {
        ">=" => ord != Ordering::Less,
        ">" => ord == Ordering::Greater,
        "=" => ord == Ordering::Equal,
        _ => have.0 == want.0 && ord != Ordering::Less,
    })
}
