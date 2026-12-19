# `ruxiq-plugin` — extending Ruxiq with plugins

A plugin is a bundle of **tools, models, observers and guards** with a name, a version and declared requirements, loaded and unloaded at runtime without recompiling the host.
Two kinds:

- **In-process plugins** — Rust types implementing `Plugin`. Fast, same trust level as your code.
- **Process plugins** — a directory with a `plugin.toml` and *any program* that speaks MCP over stdio (Python, Node, Go…), run in a **bubblewrap sandbox** with a cleared environment and no network by default.

- Crate: `ruxiq-plugin` · umbrella feature: `plugin`
- Depends on: `ruxiq-agent`, `ruxiq-tools`, `ruxiq-mcp`, `ruxiq-models`
- Config: `plugins: { dirs, namespaced, allow_unsandboxed }` (see `config.md`); CLI: `ruxiq plugins`

## Contents

1. [The manager](#the-manager)
2. [In-process plugins](#in-process-plugins)
3. [Process plugins](#process-plugins)
4. [Versions and requirements](#versions-and-requirements)
5. [Lifecycle: enable, unload, shutdown](#lifecycle-enable-unload-shutdown)
6. [Using what plugins provide](#using-what-plugins-provide)
7. [Errors](#errors)
8. [Security model](#security-model)

## The manager

`PluginManager` loads plugins, checks they fit together, and tracks what each provides. **Loading is atomic**: everything is validated (API version, duplicate names, requirements, name conflicts) before anything is kept; a failure leaves the host unchanged.

| Method | |
|---|---|
| `PluginManager::new().namespaced(bool)` | When on, every plugin tool is prefixed `{plugin}__{tool}`; process plugins are always namespaced. |
| `load(plugin)` / `load_all(vec)` | `load_all` orders by requirements (a plugin loads after what it requires; cycles are errors). |
| `unload(name)` | Removes what it provided. Refused while another loaded plugin requires it. |
| `set_enabled(name, bool)` | Switch tools/models off or on without unloading (e.g. an incident kill-switch). |
| `shutdown()` | Stops every plugin, newest first. |
| `info()` | `Vec<PluginInfo { manifest, tools, models, enabled }>` |
| `registry()` | A `ToolRegistry` of every enabled plugin tool (cheap to clone). |
| `tools()`, `models()`, `observers()`, `guards()` | What plugins provide, to wire into agents. |

## In-process plugins

```rust,items
use std::sync::Arc;
use async_trait::async_trait;
use ruxiq_plugin::{Manifest, Plugin, Registrar};
use ruxiq_tools::{FnTool, NoArgs, ToolError};

pub struct ClockPlugin;

#[async_trait]
impl Plugin for ClockPlugin {
    fn manifest(&self) -> Manifest {
        Manifest::new("clock", "1.0.0")
            .description("Tells the time")
            .permission("time:read")                 // documentation of what it needs; hosts may display or enforce it
    }

    async fn register(&self, registrar: &mut Registrar) -> Result<(), String> {
        // Fail with a reason if you cannot start (missing credential, unreachable service): nothing registered is kept.
        registrar.tool(Arc::new(FnTool::new("now", "Current UTC time.", |_: NoArgs| async move { Ok::<_, ToolError>("12:00 UTC") }).read_only()));
        // also: registrar.model("name", llm), registrar.observer(o), registrar.guard(g);
        Ok(())
    }

    async fn shutdown(&self) { /* close connections */ }
}
```

```rust,ignore
use std::sync::Arc;
use ruxiq_plugin::PluginManager;
use ruxiq_agent::Agent;
use ruxiq_testkit::ScriptedLlm;

let mut plugins = PluginManager::new().namespaced(true);
plugins.load(Arc::new(ClockPlugin)).await?;                     // tool is now `clock__now`
for info in plugins.info() { println!("{} {}: tools {:?}", info.manifest.name, info.manifest.version, info.tools); }

let agent = Agent::builder(Arc::new(ScriptedLlm::new(vec![]))).registry(plugins.registry()).build()?;
```

(`ClockPlugin` is the type defined above.) `Manifest::new(name, version)` also has `.requires(plugin, requirement)`; names must be usable as tool-name prefixes (`valid_name()`).

## Process plugins

A directory with a `plugin.toml` and a program:

```toml,plugin
name = "weather"
version = "0.2.0"
description = "Forecasts"
permissions = ["network"]            # what it needs, for review
# api_version = 1                    # refused if the host provides another version

[requires]
geocoder = ">=1.0"

[process]
command = "python3"
args = ["-u", "./server.py"]         # paths starting ./ are relative to the plugin's directory
env = { API_URL = "https://api.example.com" }

[sandbox]
enabled = true                       # default; `false` needs the host's allow_unsandboxed
network = true                       # default false; needs the host's grant_network
memory_mb = 512
read_paths = []                      # extra host paths made visible read-only; must be inside the host's grant_read_paths
```

The program is an ordinary **MCP server over stdio** (see `mcp.md`) — in any language. Loading:

```rust
use std::sync::Arc;
use ruxiq_plugin::{PluginManager, ProcessOptions, ProcessPlugin};

let found = ProcessPlugin::discover("./plugins", ProcessOptions::default())?;     // every subdirectory with a plugin.toml, in name order
let mut manager = PluginManager::new();
manager.load_all(found.into_iter().map(|p| Arc::new(p) as Arc<dyn ruxiq_plugin::Plugin>).collect()).await?;
println!("{:?}", manager.registry().list().iter().map(|s| s.name.clone()).collect::<Vec<_>>());   // e.g. weather__forecast
```

`ProcessPlugin::from_dir(dir, options)` loads one. Tools are the MCP tools of the program: `Sensitive` unless they declare `readOnlyHint` / `destructiveHint`, named `{plugin}__{tool}`, and subject to the same validation, timeouts, approvals and guards as any tool.

**Sandbox**: with bubblewrap available, the program sees only system directories and its own directory (read-only), a private scratch dir, a **cleared environment** (only what `[process].env` provides), and **no network**, with memory limits.

**The manifest asks; the host grants.** A third-party `plugin.toml` cannot give itself more than the host allowed — a plugin asking for
more is refused before it starts:

| Manifest asks for | Host grant (`ProcessOptions` / config `plugins.…`) |
|---|---|
| `network = true` | its name in `grant_network` |
| `read_paths = [...]` | every path inside one of `grant_read_paths` (resolved, so `..` and symlinks cannot escape) |
| `enabled = false` (no sandbox) | `allow_unsandboxed = true` |

```rust
use ruxiq_plugin::ProcessOptions;

let mut options = ProcessOptions::default();
options.grant_network = vec!["weather".into()];                 // only this plugin may use the network
options.grant_read_paths = vec!["/srv/shared/reference".into()]; // plugins may ask to read inside here
```

If the machine cannot provide a sandbox, the plugin is **refused** unless the host sets `allow_unsandboxed` (config:
`plugins.allow_unsandboxed`), in which case the plugin has the host's full privileges — do that only for plugins you built yourself.

## Versions and requirements

`PLUGIN_API_VERSION` (currently 1) is the plugin API the host provides; a plugin built for another is refused with `PluginError::ApiVersion`. Requirements between plugins use `Manifest::requires("geocoder", ">=1.0")`:

| Form | Meaning |
|---|---|
| `>=1.2`, `>1`, `=1.2.3` | Comparisons on `major.minor.patch` (missing parts are zero). There is no `<` / `<=`. |
| `^1.2` | Same major, at least 1.2. A bare version (`1.2`) means the same as `^1.2`. |

```rust
use ruxiq_plugin::satisfies;

assert_eq!(satisfies("1.4.0", "^1.2"), Ok(true));
assert_eq!(satisfies("2.0.0", "^1.2"), Ok(false));
assert_eq!(satisfies("1.0.0", ">=1.2"), Ok(false));
```

## Lifecycle: enable, unload, shutdown

```rust
use ruxiq_plugin::PluginManager;

let mut manager = PluginManager::new();
// ... load plugins ...
let _ = manager.set_enabled("weather", false);   // kill switch: tools and models vanish from registries built from `manager.registry()`
let _ = manager.unload("weather").await;         // refused with an explanation while another plugin requires it
manager.shutdown().await;                        // on process exit; calls each plugin's shutdown, newest first
```

## Using what plugins provide

- **Tools**: `manager.registry()` or `manager.tools()` → agent builder (`registry(..)` / `tool(..)`).
- **Models**: `manager.models()` → a `Catalog` for config (`provider: catalog`, `model: <name>`).
- **Observers / guards**: add to agent builders (`observer(..)`, `guard(..)`).
- With `ruxiq-config`, `plugins.dirs` does all of this at build time: process plugins found under the directories load into the catalog before agents are built.

## Errors

`PluginError`: `Manifest{path,message}` (unreadable/invalid `plugin.toml`, missing `[process]`), `ApiVersion{plugin,wanted,have}`, `Duplicate(name)`, `Requirement{plugin,requirement,why}`, `Conflict{plugin,kind,name}` (two plugins offer the same tool/model name), plus start-up failures carrying the plugin's own reason.

## Security model

- In-process plugins are your code: full trust.
- Process plugins are **third-party code with controlled blast radius**: sandboxed, no inherited environment (no ambient credentials), no network by default, tools default to `Sensitive`. Review the manifest's `permissions`, `network`, `read_paths` and `env` like a dependency update; grant network and paths per plugin, never wholesale.
- A plugin's tool output is untrusted data for the model — keep guards on.
- Pin plugin versions and checksums in deployment; a plugin directory is executable code on your host.
