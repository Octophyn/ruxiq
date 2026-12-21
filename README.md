<p align="center"><img src="docs/assets/ruxiq-logo.png" alt="Ruxiq logo" width="360"></p>

# Ruxiq

*Pronounced "rux-IQ": **Ru**st + **x** + **IQ**, intelligence built on Rust.*

A platform for building agentic AI applications in Rust: model providers, tools with a security pipeline, a durable agent runtime, sessions and artifacts, retrieval, memory, workflows, stateful graphs, multi-agent patterns, guardrails, observability, evaluation, HTTP/gRPC/A2A serving, identity and a job queue, as small crates that compose.

> **Status:** version 0.1. Until 1.0 a minor release (`0.2.0`) may change the API; patch releases will not. See [CHANGELOG.md](CHANGELOG.md).

## Requirements

- Rust 1.90 or newer
- A model: [Ollama](https://ollama.com) locally, or an OpenAI-compatible, Anthropic or Gemini API key (or Gemini on Vertex AI)
- Optional: PostgreSQL for deployments with more than one host; `bubblewrap` for sandboxed code and plugins; `git` for repository indexing

## Use it as a library

```toml
[dependencies]
ruxiq = { version = "0.1", features = ["agent", "tools", "anthropic"] }
tokio = { version = "1", features = ["full"] }

[dev-dependencies]
ruxiq-testkit = "0.1"
```

```rust
use std::sync::Arc;
use ruxiq_agent::Agent;
use ruxiq_models::llm::{Anthropic, AnthropicConfig};

let llm = Arc::new(Anthropic::new(AnthropicConfig::from_env("claude-sonnet-5-5")?)?);
let agent = Agent::builder(llm).system_prompt("Be concise.").build()?;
let report = agent.run("What is a borrow checker?").await?;
println!("{}", report.text().unwrap_or("(no answer)"));
```

With the umbrella crate, `use ruxiq::prelude::*;` brings in the common types and the `#[tool]`, `#[derive(ToolArgs)]`
and `#[derive(GraphState)]` macros:

```rust
use ruxiq::prelude::*;

/// Current weather for a city.
///
/// # Arguments
/// * `city` - City name, e.g. "Oslo".
#[tool(read_only)]
async fn weather(city: String) -> String {
    format!("7°C and cloudy in {city}")
}

let llm = Arc::new(Anthropic::new(AnthropicConfig::from_env("claude-sonnet-5-5")?)?);
let agent = Agent::builder(llm).tool(Arc::new(weather_tool())).build()?;
```

`crates/ruxiq/examples/` has a runnable program per feature (providers, tools, RAG, memory, graphs,
sessions and artifacts, hooks and guards, evaluation, workflows, multi-agent, serving, workers, configuration); none needs a model
service or API key.

## Or use the command line

```sh
cargo install --locked ruxiq-cli                  # installs `ruxiq` (from a checkout: --path crates/ruxiq-cli)
ruxiq init my-agents && cd my-agents
ruxiq check --build
ruxiq run assistant "hello"
RUXIQ_API_KEY="$(openssl rand -hex 32)" ruxiq serve
```

## Documentation

| | |
|---|---|
| [Quickstart](docs/guides/quickstart.md) | A first agent, step by step |
| [Production guide](docs/guides/production-guide.md) | Security, deployment, scaling and operations |
| [Integration recipes](docs/guides/integration-recipes.md) | Combining crates: agent + RAG + memory + MCP + server + queue + Postgres |
| [Testing](docs/guides/testing.md) | Testing agents, tools, workflows and graphs without a model |
| [Extending](docs/guides/extending.md) | Your own providers, tools, guards and stores, with conformance suites |
| [Troubleshooting](docs/guides/troubleshooting.md) | Common errors and FAQ |
| [Module docs](docs/README.md) | Every crate in depth |
| [Known limits](docs/guides/known-limits.md) | What to design around |

## Before you deploy

- Use `--no-auth` and `--yes` only on a trusted machine.
- The API key given to `ruxiq serve` is a superuser credential. Use OIDC and `--require-permission` for people.
- Serve TLS: `ruxiq serve --tls-cert tls.crt --tls-key tls.key` (optionally `--tls-client-ca` for mutual TLS), or terminate TLS in front and pass `--insecure-plaintext`. Plaintext is refused on non-loopback addresses otherwise.
- Save runs (`[store]`, or `run_store` in code) wherever approvals matter; use PostgreSQL with `sslmode=require` for more than one host.

## Developing

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
scripts/test-postgres.sh                             # PostgreSQL and TLS tests (podman or docker)
scripts/run-examples.sh                              # every example of the umbrella crate
python3 docs/tools/check_samples.py                  # the documentation's code samples
python3 docs/tools/check_samples.py --claims         # and the behaviour it states
cargo deny check                                     # advisories, licences, sources
```

## Contributing

Ruxiq is designed and maintained by a single developer. It is published for anyone to use under the licences below, but it
is **not open to code contributions for now: pull requests are not accepted.** Bug reports and feature requests are welcome
as [issues](https://github.com/Octophyn/ruxiq/issues), and questions in
[discussions](https://github.com/Octophyn/ruxiq/discussions). Security problems go through [`SECURITY.md`](SECURITY.md),
never a public issue.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option.
