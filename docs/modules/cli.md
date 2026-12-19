# `ruxiq-cli` — the `ruxiq` command line

Everything configuration-driven, without writing Rust: scaffold a project, check it, run and chat with agents, run workflows and graphs, serve HTTP/gRPC/A2A, and operate the job queue.
It is a thin shell over `ruxiq-config`, `ruxiq-serve`, `ruxiq-grpc`, `ruxiq-a2a`, `ruxiq-auth` and `ruxiq-worker`.

- Crate/binary: `ruxiq-cli` → `ruxiq` · install: `cargo install --locked ruxiq-cli` (from a checkout: `--path crates/ruxiq-cli`, or `cargo run -p ruxiq-cli -- …`)
- Model providers built in: `ollama`, `openai` (and compatible servers through `base_url`), `anthropic`, `gemini` (Gemini API or Vertex AI).
- Configuration discovery: `-c/--config <file>` or `RUXIQ_CONFIG`, else `ruxiq.toml`, `ruxiq.yaml`, `ruxiq.yml`, `ruxiq.json` in the current directory.
- Exit codes: `0` success (and the run completed), `1` the run did not complete (failed, limit reached, cancelled…; a tool call that nobody approves is declined and the model told, which still completes), `2` error (bad config, cannot start).

## Contents

1. [Getting started in five minutes](#getting-started-in-five-minutes)
2. [Command reference](#command-reference)
3. [Serving: auth, permissions, protocols](#serving-auth-permissions-protocols)
4. [Saving runs: the `store` section](#saving-runs-the-store-section)
5. [Queue commands](#queue-commands)
6. [Logs and shutting down](#logs-and-shutting-down)
7. [Scripting and CI](#scripting-and-ci)
8. [Production notes](#production-notes)

## Getting started in five minutes

The starting configuration uses a local [Ollama](https://ollama.com) model; edit `[agents.assistant.model]` to use a hosted one.

```sh
ruxiq init my-agents && cd my-agents       # writes ruxiq.toml with an example agent
ruxiq check                                # validate the schema and cross-references
ruxiq check --build                        # also construct everything: opens files and databases, starts MCP servers, probes sandboxes
ruxiq agents                               # list agents with their model and tools
ollama pull qwen3:4b                       # or set RUXIQ_MODEL to one you have
ruxiq run assistant "Explain the borrow checker in two sentences"
ruxiq chat assistant                       # conversation; /reset starts over, /exit quits
ruxiq new agent researcher --model qwen3:4b          # append an agent block (validated before saving)
ruxiq new workflow triage --agent assistant          # append a workflow skeleton
ruxiq new graph post --agent assistant               # append a graph that writes, asks you, and writes again
ruxiq graph run post --input '{"task": "a haiku about rust"}'
```

## Command reference

| Command | Purpose |
|---|---|
| `init [DIR] [--force]` | Create `ruxiq.toml` (existing files are kept unless `--force`). |
| `new agent <NAME> [--model M]` / `new workflow <NAME> [--agent A]` / `new graph <NAME> [--agent A]` | Append a block to the config after checking the result is valid. |
| `check [--build]` | Validate (and with `--build`, construct everything). Use in CI. |
| `agents` | List agents, models and tools. |
| `run <AGENT> [INPUT]` | One-shot run; input from stdin when omitted. `-v` show tool calls on stderr, `--stream` print as produced, `--yes` approve every would-ask tool call, `--json` full report. |
| `chat <AGENT>` | Interactive conversation with approvals prompted on the terminal. `-v`, `--yes`. |
| `dev` | Like `chat`, but re-reads the configuration between messages — edit prompts, limits and tools and see the effect immediately. |
| `workflow run <NAME> [--input JSON] [--yes]` / `workflow list` | Run or list configured workflows. State is kept in `store.workflows` or PostgreSQL when configured. |
| `knowledge sync <NAME>` / `knowledge list` | Bring a knowledge base up to date with its `sources` (ingest new and changed documents, remove deleted ones), or list knowledge bases. Exits with 1 when a document failed. |
| `graph run <NAME> [--input JSON] [--thread ID] [-v]` | Run a graph and answer its questions at the terminal (text or JSON). Prints `{"status", "state", …}`. `--thread` starts or continues a saved thread (needs `store.threads` or `store.postgres`); then `--resume JSON` answers the question it stopped at and `--continue` carries on after a pause or a failure. |
| `graph list` / `graph mermaid <NAME>` | List graphs; draw one. |
| `eval run <SET> --agent A [--judge A] [--repeats N] [--concurrency N] [--out FILE] [--baseline FILE] [--json]` | Run an eval set (YAML or JSON, see [eval](eval.md#eval-sets-cases-in-a-file)) against an agent. Exits with 1 when a case fails, or with `--baseline` when a case regresses. |
| global `--log-format text\|json` | How log lines are written to standard error (also `RUXIQ_LOG_FORMAT`). |
| `serve [options]` | HTTP (SSE/NDJSON/WebSocket), optionally A2A and gRPC. See below. |
| `plugins` | List plugins found in the configured directories **without starting them**. |
| `worker [--exit-when-idle SECS]` | Run queued jobs and configured schedules until stopped. Needs a `queue` section. |
| `enqueue <AGENT> <INPUT> [--priority N] [--tenant T] [--max-attempts N] [--idempotency-key K]` | Put a job on the queue. |
| `jobs [ID] [--status S]` | List jobs (`queued|running|completed|dead|cancelled`) or show one. |

Approvals in `run`/`chat`/`workflow run`: tool calls that need a person prompt on the terminal (`y`/`n`), or are all approved with `--yes` — **use `--yes` only for trusted, sandboxed experiments**.

## Serving: auth, permissions, protocols

```sh
export RUXIQ_API_KEY="$(openssl rand -hex 32)"
ruxiq serve --addr 0.0.0.0:8080 --require-permission 'agents:{agent}:run'
```

| Flag | Meaning |
|---|---|
| `--addr` | Bind address (default `127.0.0.1:8080`). |
| `--api-key-env NAME` | Environment variable holding the API key clients send (default `RUXIQ_API_KEY`; set but empty is an error). The key maps to a **superuser** principal — it can use every agent and tool; treat it like a root credential. |
| `--oidc-issuer URL --audience AUD [--tenant-claim C]` | Accept OpenID Connect access tokens (keys discovered from the issuer); audience is required. Can be combined with an API key (either is accepted). Scopes in the token are permissions. |
| `--require-permission TEMPLATE` | Permission needed per agent, e.g. `agents:{agent}:run`, and per graph with its name for `{agent}`. With API-key-only auth the key is superuser, so this matters for OIDC callers. |
| `--no-auth` | **No authentication** (anonymous principal). Trusted machines only; a warning is printed. |
| `--a2a` | Also serve each agent over A2A at `/a2a/<name>` (card at `/a2a/<name>/.well-known/agent-card.json`), with the same authentication. |
| `--public-url URL` | The externally reachable base URL published in A2A cards (default `http://<addr>`). |
| `--grpc-addr ADDR` | Also serve gRPC on this address with the same authenticator and permission template. |
| `--tls-cert FILE --tls-key FILE` | Serve HTTPS (and gRPC over TLS) with this PEM certificate chain and key; also `RUXIQ_TLS_CERT` / `RUXIQ_TLS_KEY`. Files are checked at startup and reloaded when they change. |
| `--tls-client-ca FILE` | Mutual TLS: clients must present a certificate signed by this CA (`RUXIQ_TLS_CLIENT_CA`). |
| `--insecure-plaintext` | Allow plaintext on a non-loopback address, for TLS terminated in front (load balancer, mesh sidecar). Without TLS and without this flag, `serve` refuses to listen anywhere but loopback. |
| `--shutdown-grace-secs N` | After Ctrl-C or SIGTERM, how long requests in flight get to finish before connections are closed (default 30). |

Configured graphs are served next to the agents, at `/v1/graphs` and over gRPC. Metrics are exposed at `/metrics`; `/healthz` for probes.

Example with OIDC and everything on:

```sh
ruxiq serve --addr 0.0.0.0:8080 --grpc-addr 0.0.0.0:50051 --a2a --public-url https://agents.example.com \
  --oidc-issuer https://idp.example.com/realms/acme --audience ruxiq-api --tenant-claim org_id \
  --require-permission 'agents:{agent}:run'
```

## Saving runs: the `store` section

Without it runs live only as long as the call that started them: a tool call that needs approval cannot be answered over HTTP or gRPC, and `GET …/runs/{id}` answers 501. Add one of:

```toml
[store]
runs_dir = "runs"                 # one file per run; every process on this host shares them
threads = "threads.db"            # the threads of graphs; in memory without it
```

```toml
[store]
postgres = "${DATABASE_URL}"      # runs, the job queue, graph threads, workflow state and every services section, shared by any number of hosts
schema = "ruxiq"                  # optional
```

With `postgres`, omit `queue.path`: the queue is in the database, and so are `[memory]`, `[knowledge]` (pgvector and full text), `[cache]`, `[sessions]`, `[artifacts]` and `limits.shared` (see [config](config.md#services-memory-knowledge-cache-sessions-artifacts)). TLS and certificate settings go in the URL (see `store-postgres.md`). `ruxiq serve` processes sharing a store can look up, approve and cancel each other's runs.

## Queue commands

With a `queue` section in the config (see `config.md`), run one or more workers: on one host against the SQLite file, or on any number of hosts with `store.postgres`.

```sh
ruxiq worker                                    # runs jobs + configured cron schedules until Ctrl-C or SIGTERM
ruxiq enqueue support "Summarise ticket 4711" --tenant acme --idempotency-key ticket-4711-summary
ruxiq jobs --status dead                        # dead letters
ruxiq jobs job_01abc                            # one job: status, attempts, result/error
ruxiq worker --exit-when-idle 30                # batch mode: drain the queue then exit (good for CI and cron-driven runs)
```

A stopping worker lets running jobs finish for up to 30 seconds, then hands the rest back to the queue.

## Logs and shutting down

- Log lines go to standard error. `RUXIQ_LOG` (or `RUST_LOG`) chooses what is shown, for example `info` or `warn,ruxiq_serve=debug`; the default is `warn`. Use `--log-format json` for a log collector.
- `serve` and `worker` stop cleanly on Ctrl-C and on SIGTERM, which is what systemd, Docker and Kubernetes send. Give them a termination grace period longer than the 30-second default drain.

## Scripting and CI

```sh
# Gate a deploy on configuration validity (starts MCP servers, probes sandboxes):
ruxiq check --build || exit 1

# One-shot agent in a pipeline, JSON out, non-zero exit if the run didn't complete:
git diff main | ruxiq run reviewer --json > review.json || echo "review did not complete"

# Gate a release on the agent's eval set, against the last good report:
ruxiq eval run evals/support.yaml --agent support --baseline baseline.json --out report.json || exit 1

# Smoke-test a running server:
curl -fsS localhost:8080/healthz
```

## Production notes

- The CLI is a *runtime* over the libraries: `ruxiq serve` is the same `Server` described in `serve.md`. For custom authentication, custom tools in Rust, memory, retrieval or extra routes, write your own binary (see the production guide) — the config crate still builds the agents.
- **Save runs** (`[store]`) wherever approvals matter; use `postgres` for more than one host.
- **Serve TLS** with `--tls-cert`/`--tls-key` (keys mounted from a secret store), or terminate it in front and pass `--insecure-plaintext` only when the hop to Ruxiq is on a private network.
- **Don't leave `--yes` or `--no-auth` in service definitions.** They are for laptops.
- **Secrets via environment** (`api_key_env`, `${VAR}`), never in the config file; the API key for `serve` is read from the environment variable named by `--api-key-env`.
- Run `ruxiq check --build` in CI against the production config (with stub secrets) and `ruxiq serve`/`worker` under a supervisor (systemd, Kubernetes) with a graceful-termination period longer than your longest tool call.
