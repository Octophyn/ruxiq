mod graph;
mod runtime;
mod scaffold;
mod session;

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::SystemTime;

use clap::{Parser, Subcommand};
use ruxiq_agent::{Agent, RunState};
use ruxiq_config::{App, Catalog, Config, EnvSource, FileSource};
use ruxiq_obs::Metrics;
use ruxiq_store_postgres::PostgresStore;
use ruxiq_workflow::{ApprovalDecision, NodeStatus, WorkflowControl, WorkflowStatus};
use session::{Approvals, Show};

#[derive(Parser)]
#[command(
    name = "ruxiq",
    version,
    about = "Build, run and serve agents from configuration files"
)]
struct Cli {
    /// Configuration file (default: ruxiq.toml, ruxiq.yaml, ruxiq.yml or ruxiq.json in this directory).
    #[arg(short, long, global = true, env = "RUXIQ_CONFIG")]
    config: Option<PathBuf>,
    /// How log lines are written (to standard error). Set RUXIQ_LOG to choose what is logged (default `warn`).
    #[arg(long, global = true, env = "RUXIQ_LOG_FORMAT", default_value = "text")]
    log_format: runtime::LogFormat,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Create ruxiq.toml with an example agent.
    Init {
        #[arg(default_value = ".")]
        dir: PathBuf,
        #[arg(long)]
        force: bool,
    },
    /// Add an agent, workflow or graph to ruxiq.toml.
    New {
        #[command(subcommand)]
        what: New,
    },
    /// Check the configuration; with --build also construct everything (starts MCP servers).
    Check {
        #[arg(long)]
        build: bool,
    },
    /// List agents with their model and tools.
    Agents,
    /// Run an agent once and print the answer.
    Run {
        agent: String,
        /// The task. Read from standard input when omitted.
        input: Option<String>,
        /// Show tool calls and results on stderr.
        #[arg(short, long)]
        verbose: bool,
        /// Print the answer as it is produced.
        #[arg(long)]
        stream: bool,
        /// Approve every tool call that would ask first.
        #[arg(long)]
        yes: bool,
        /// Print the full report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Talk to an agent, keeping the conversation.
    Chat {
        agent: String,
        #[arg(short, long)]
        verbose: bool,
        #[arg(long)]
        yes: bool,
    },
    /// Like chat, and picks up edits to the configuration between messages.
    Dev {
        agent: String,
        #[arg(short, long)]
        verbose: bool,
        #[arg(long)]
        yes: bool,
    },
    /// Serve the agents and graphs over HTTP (SSE, NDJSON, WebSocket).
    Serve {
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// Environment variable holding the API key clients must send.
        #[arg(long, default_value = "RUXIQ_API_KEY")]
        api_key_env: String,
        /// Serve without authentication (only on a trusted machine).
        #[arg(long)]
        no_auth: bool,
        /// Accept OpenID Connect access tokens from this issuer (its keys are discovered). Needs --audience.
        #[arg(long)]
        oidc_issuer: Option<String>,
        /// The audience tokens must be issued for.
        #[arg(long)]
        audience: Option<String>,
        /// The token claim that names the caller's tenant.
        #[arg(long)]
        tenant_claim: Option<String>,
        /// Permission a caller needs per agent, e.g. "agents:{agent}:run" (scopes in the token are permissions).
        /// Graphs need it too, with their name for {agent}.
        #[arg(long)]
        require_permission: Option<String>,
        /// Also serve each agent over A2A at /a2a/<name> (agent card at /a2a/<name>/.well-known/agent-card.json).
        #[arg(long)]
        a2a: bool,
        /// The URL clients reach this server at, published in the A2A agent cards (default: http://<addr>).
        #[arg(long)]
        public_url: Option<String>,
        /// Also serve gRPC on this address (for example 127.0.0.1:50051), with the same authentication.
        #[arg(long)]
        grpc_addr: Option<String>,
        /// After Ctrl-C or SIGTERM, how long requests in flight get to finish.
        #[arg(long, default_value_t = 30)]
        shutdown_grace_secs: u64,
        /// PEM certificate chain to serve HTTPS (and gRPC over TLS) with. Needs --tls-key.
        #[arg(long, env = "RUXIQ_TLS_CERT")]
        tls_cert: Option<std::path::PathBuf>,
        /// PEM private key for --tls-cert. Mount it from a secret store; it is reloaded when the file changes.
        #[arg(long, env = "RUXIQ_TLS_KEY")]
        tls_key: Option<std::path::PathBuf>,
        /// PEM CA bundle: clients must present a certificate it signed (mutual TLS).
        #[arg(long, env = "RUXIQ_TLS_CLIENT_CA")]
        tls_client_ca: Option<std::path::PathBuf>,
        /// Serve plaintext on a non-loopback address, for when TLS is terminated in front of Ruxiq (a load balancer
        /// or a service-mesh sidecar). Without TLS and without this flag only loopback addresses are allowed.
        #[arg(long)]
        insecure_plaintext: bool,
    },
    /// Run queued jobs (and the configured schedules) until stopped (Ctrl-C or SIGTERM). Needs a `[queue]` section.
    Worker {
        /// Stop after the queue has been empty this long (seconds); run until Ctrl-C if omitted.
        #[arg(long)]
        exit_when_idle: Option<u64>,
    },
    /// Put a job on the queue for the workers.
    Enqueue {
        agent: String,
        input: String,
        #[arg(long, default_value_t = 0)]
        priority: i32,
        #[arg(long)]
        tenant: Option<String>,
        #[arg(long, default_value_t = 3)]
        max_attempts: u32,
        #[arg(long)]
        idempotency_key: Option<String>,
    },
    /// Show jobs in the queue, or one job by id.
    Jobs {
        /// queued, running, completed, dead or cancelled
        #[arg(long)]
        status: Option<String>,
        id: Option<String>,
    },
    /// List the plugins found in the configured plugin directories, without starting them.
    Plugins,
    /// Run workflows.
    Workflow {
        #[command(subcommand)]
        what: WorkflowCmd,
    },
    /// Keep knowledge bases up to date with their sources.
    Knowledge {
        #[command(subcommand)]
        what: KnowledgeCmd,
    },
    /// Run and draw graphs.
    Graph {
        #[command(subcommand)]
        what: GraphCmd,
    },
    /// Evaluate agents against eval sets.
    Eval {
        #[command(subcommand)]
        what: EvalCmd,
    },
}

#[derive(Subcommand)]
enum EvalCmd {
    /// Run an eval set (YAML or JSON) against an agent and print the results. Exits with 1 when a case fails, or,
    /// with --baseline, when a case does worse than in the baseline report.
    Run {
        /// The eval set file.
        set: PathBuf,
        /// The agent to evaluate.
        #[arg(long)]
        agent: String,
        /// Grade model-graded checks with this agent's model (default: the evaluated agent's model).
        #[arg(long)]
        judge: Option<String>,
        /// Run each case this many times, to measure how reliable the agent is.
        #[arg(long, default_value_t = 1)]
        repeats: usize,
        /// Cases run at the same time.
        #[arg(long, default_value_t = 4)]
        concurrency: usize,
        /// Write the report as JSON to this file (use it as a later run's baseline).
        #[arg(long)]
        out: Option<PathBuf>,
        /// An earlier report: fail only on regressions against it.
        #[arg(long)]
        baseline: Option<PathBuf>,
        /// Print the report as JSON instead of text.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum New {
    Agent {
        name: String,
        #[arg(long, default_value = "qwen3:4b")]
        model: String,
    },
    Workflow {
        name: String,
        /// The agent that does the work.
        #[arg(long, default_value = "assistant")]
        agent: String,
    },
    /// A graph that writes, asks you, and writes again until you accept.
    Graph {
        name: String,
        /// The agent that does the work.
        #[arg(long, default_value = "assistant")]
        agent: String,
    },
}

#[derive(Subcommand)]
enum GraphCmd {
    /// Run a graph, answering its questions at the terminal. Prints the final state as JSON.
    Run {
        name: String,
        /// The state fields to set, as JSON.
        #[arg(long, conflicts_with_all = ["resume", "continue_"])]
        input: Option<String>,
        /// Start or continue this thread. Needs `store.threads` or `store.postgres`.
        #[arg(long)]
        thread: Option<String>,
        /// Answer (JSON) the question the thread stopped at.
        #[arg(long, conflicts_with = "continue_")]
        resume: Option<String>,
        /// Carry on where the thread stopped: after a pause, a failure or a crash.
        #[arg(long = "continue")]
        continue_: bool,
        /// Show what each node changes on stderr.
        #[arg(short, long)]
        verbose: bool,
    },
    /// List graphs and their nodes.
    List,
    /// Print a graph as a Mermaid diagram.
    Mermaid { name: String },
}

#[derive(Subcommand)]
enum KnowledgeCmd {
    /// Ingest new and changed documents from the knowledge base's `sources` and remove deleted ones.
    Sync { name: String },
    /// List knowledge bases with their sources.
    List,
}

#[derive(Subcommand)]
enum WorkflowCmd {
    /// Run a workflow with JSON inputs.
    Run {
        name: String,
        #[arg(long, default_value = "{}")]
        input: String,
        #[arg(long)]
        yes: bool,
    },
    /// List workflows and their nodes.
    List,
}

/// The TLS settings from the serve flags, loaded and checked now so a bad file fails at startup.
fn serve_tls(
    cert: Option<PathBuf>,
    key: Option<PathBuf>,
    client_ca: Option<PathBuf>,
) -> Result<Option<ruxiq_serve::TlsConfig>, String> {
    let (cert, key) = match (cert, key) {
        (None, None) if client_ca.is_some() => {
            return Err("--tls-client-ca needs --tls-cert and --tls-key".into());
        }
        (None, None) => return Ok(None),
        (Some(c), Some(k)) => (c, k),
        _ => return Err("--tls-cert and --tls-key go together".into()),
    };
    let mut tls = ruxiq_serve::TlsConfig::from_pem_files(cert, key);
    if let Some(ca) = client_ca {
        tls = tls.client_ca(ca);
    }
    tls.validate().map_err(|e| e.to_string())?;
    Ok(Some(tls))
}

/// Plaintext is fine on loopback; anywhere else it needs --insecure-plaintext (TLS terminated in front).
fn plaintext_allowed(addr: &str, insecure_plaintext: bool) -> Result<(), String> {
    let host = addr
        .rsplit_once(':')
        .map_or(addr, |(h, _)| h)
        .trim_matches(['[', ']']);
    let loopback = host == "localhost"
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    if loopback {
        return Ok(());
    }
    if insecure_plaintext {
        eprintln!(
            "warning: serving plaintext on {addr}; TLS must be terminated in front of this server"
        );
        return Ok(());
    }
    Err(format!(
        "refusing to serve plaintext on {addr}: pass --tls-cert and --tls-key, or --insecure-plaintext if TLS is terminated in front (load balancer, sidecar)"
    ))
}

fn find_config(given: &Option<PathBuf>) -> Result<PathBuf, String> {
    if let Some(p) = given {
        return Ok(p.clone());
    }
    ["ruxiq.toml", "ruxiq.yaml", "ruxiq.yml", "ruxiq.json"]
        .iter()
        .map(PathBuf::from)
        .find(|p| p.exists())
        .ok_or_else(|| "no configuration found (looked for ruxiq.toml, ruxiq.yaml, ruxiq.yml, ruxiq.json). Run `ruxiq init`.".to_string())
}

fn local_path(path: &Path) -> PathBuf {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("ruxiq");
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("toml");
    path.with_file_name(format!("{stem}.local.{ext}"))
}

async fn load(path: &Path) -> Result<Config, String> {
    Config::load(&[
        &FileSource::new(path),
        &FileSource::new(local_path(path)).optional(),
        &EnvSource::prefix("RUXIQ"),
    ])
    .await
    .map_err(|e| e.to_string())
}

/// The database named by `store.postgres`, if there is one.
async fn database(cfg: &Config) -> Result<Option<Arc<PostgresStore>>, String> {
    let Some(store) = &cfg.store else {
        return Ok(None);
    };
    let Some(url) = &store.postgres else {
        return Ok(None);
    };
    let db = match &store.schema {
        Some(schema) => PostgresStore::with_schema(url, schema).await,
        None => PostgresStore::connect(url).await,
    }
    .map_err(|e| format!("cannot use the PostgreSQL store: {e}"))?;
    Ok(Some(Arc::new(db)))
}

/// Builds everything in `cfg`, connecting to the database first if one is configured.
async fn assemble(cfg: &Config, mut catalog: Catalog) -> Result<App, String> {
    if let Some(db) = database(cfg).await? {
        catalog = catalog
            .run_store(db.clone())
            .checkpoints(db.clone())
            .workflow_store(db.clone())
            .limits(db.clone())
            .cache(db.clone())
            .memory_store(db.clone())
            .sessions(db.clone())
            .artifacts(db.clone());
        for (name, k) in &cfg.knowledge {
            let what = |e: ruxiq_store_postgres::PgError| {
                format!("cannot use the PostgreSQL store for knowledge base `{name}`: {e}")
            };
            catalog = catalog.vector_store(
                name.clone(),
                Arc::new(db.vectors(name).await.map_err(what)?),
            );
            if k.hybrid {
                catalog =
                    catalog.keyword_index(name.clone(), Arc::new(db.keywords(name).map_err(what)?));
            }
        }
    }
    cfg.build(&catalog).await.map_err(|e| e.to_string())
}

async fn build(
    path: &Path,
    tweak: impl FnOnce(&mut Config),
    catalog: Catalog,
) -> Result<App, String> {
    let mut cfg = load(path).await?;
    tweak(&mut cfg);
    assemble(&cfg, catalog).await
}

fn mtimes(path: &Path) -> Vec<Option<SystemTime>> {
    [path.to_path_buf(), local_path(path)]
        .iter()
        .map(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
        .collect()
}

fn pick(app: &App, name: &str) -> Result<Arc<Agent>, String> {
    app.agent(name).ok_or_else(|| {
        format!(
            "there is no agent `{name}`; the configuration defines: {}",
            app.agents.keys().cloned().collect::<Vec<_>>().join(", ")
        )
    })
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli).await {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

async fn run(cli: Cli) -> Result<ExitCode, String> {
    runtime::init_logging(cli.log_format)?;
    match cli.command {
        Command::Init { dir, force } => {
            for f in scaffold::init(&dir, force)? {
                println!("wrote {}", f.display());
            }
            println!("next: ruxiq check   then   ruxiq run assistant \"hello\"");
            Ok(ExitCode::SUCCESS)
        }
        Command::New { what } => {
            let path = find_config(&cli.config)?;
            let (kind, name, block) = match what {
                New::Agent { name, model } => {
                    ("agent", name.clone(), scaffold::agent_block(&name, &model))
                }
                New::Workflow { name, agent } => (
                    "workflow",
                    name.clone(),
                    scaffold::workflow_block(&name, &agent),
                ),
                New::Graph { name, agent } => {
                    ("graph", name.clone(), scaffold::graph_block(&name, &agent))
                }
            };
            scaffold::append(&path, kind, &name, &block).await?;
            println!("added {kind} `{name}` to {}", path.display());
            Ok(ExitCode::SUCCESS)
        }
        Command::Check { build: full } => {
            let path = find_config(&cli.config)?;
            let cfg = load(&path).await?;
            println!(
                "{}: ok — {} agent(s), {} workflow(s), {} graph(s)",
                path.display(),
                cfg.agents.len(),
                cfg.workflows.len(),
                cfg.graphs.len()
            );
            for (n, a) in &cfg.agents {
                let uses: Vec<&str> = a.tools.use_.iter().map(String::as_str).collect();
                println!(
                    "  agent {n}: {}/{}{}",
                    a.model.provider,
                    a.model.model,
                    if uses.is_empty() {
                        String::new()
                    } else {
                        format!("  (tools from your code: {})", uses.join(", "))
                    }
                );
            }
            for (n, w) in &cfg.workflows {
                println!("  workflow {n}: {} node(s)", w.nodes.len());
            }
            for (n, g) in &cfg.graphs {
                println!("  graph {n}: {} node(s)", g.nodes.len());
            }
            if full {
                let app = assemble(&cfg, Catalog::new()).await?;
                println!(
                    "built {} agent(s), {} workflow(s) and {} graph(s)",
                    app.agents.len(),
                    app.workflows.len(),
                    app.graphs.len()
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Agents => {
            let path = find_config(&cli.config)?;
            let cfg = load(&path).await?;
            let app = assemble(&cfg, Catalog::new()).await?;
            for (name, agent) in &app.agents {
                let spec = &cfg.agents[name];
                let tools: Vec<String> = agent.tools().list().into_iter().map(|t| t.name).collect();
                println!(
                    "{name}\n  model: {}/{}\n  tools: {}",
                    spec.model.provider,
                    spec.model.model,
                    if tools.is_empty() {
                        "none".into()
                    } else {
                        tools.join(", ")
                    }
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Run {
            agent,
            input,
            verbose,
            stream,
            yes,
            json,
        } => {
            let path = find_config(&cli.config)?;
            let name = agent.clone();
            let app = build(
                &path,
                |c| {
                    if stream && let Some(a) = c.agents.get_mut(&name) {
                        a.limits.stream = Some(true);
                    }
                },
                Catalog::new(),
            )
            .await?;
            let agent = pick(&app, &agent)?;
            let task = match input {
                Some(t) => t,
                None => {
                    let mut s = String::new();
                    std::io::Read::read_to_string(&mut std::io::stdin(), &mut s)
                        .map_err(|e| e.to_string())?;
                    s.trim().to_string()
                }
            };
            if task.is_empty() {
                return Err("no task given".into());
            }
            let stdin = std::io::stdin();
            let mut lock = stdin.lock();
            let mut approvals = Approvals::new(&mut lock, yes);
            let report = session::turn(
                &agent,
                None,
                task,
                Show {
                    verbose,
                    quiet: json,
                },
                &mut approvals,
            )
            .await?;
            if json {
                println!(
                    "{}",
                    serde_json::json!({"run_id": report.run_id, "status": report.status, "output": report.output, "usage": report.usage, "steps": report.steps})
                );
            }
            Ok(if report.is_completed() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            })
        }
        Command::Chat {
            agent,
            verbose,
            yes,
        } => chat(&cli.config, &agent, verbose, yes, false).await,
        Command::Dev {
            agent,
            verbose,
            yes,
        } => chat(&cli.config, &agent, verbose, yes, true).await,
        Command::Serve {
            addr,
            api_key_env,
            no_auth,
            oidc_issuer,
            audience,
            tenant_claim,
            require_permission,
            a2a,
            public_url,
            grpc_addr,
            shutdown_grace_secs,
            tls_cert,
            tls_key,
            tls_client_ca,
            insecure_plaintext,
        } => {
            let tls = serve_tls(tls_cert, tls_key, tls_client_ca)?;
            if tls.is_none() {
                for a in std::iter::once(&addr).chain(grpc_addr.as_ref()) {
                    plaintext_allowed(a, insecure_plaintext)?;
                }
            } else if insecure_plaintext {
                return Err(
                    "--insecure-plaintext contradicts --tls-cert; pass one or the other".into(),
                );
            }
            let scheme = if tls.is_some() { "https" } else { "http" };
            let path = find_config(&cli.config)?;
            let metrics = Arc::new(Metrics::new());
            let app = build(&path, |_| {}, Catalog::new().observer(metrics.clone())).await?;
            let auth: Arc<dyn ruxiq_serve::Authenticator> = if no_auth {
                eprintln!("warning: serving without authentication");
                Arc::new(ruxiq_serve::NoAuth(
                    ruxiq_tools::Principal::anonymous().subject("anonymous"),
                ))
            } else {
                let mut accepted: Vec<Arc<dyn ruxiq_serve::Authenticator>> = vec![];
                if let Some(issuer) = &oidc_issuer {
                    let audience = audience.clone().ok_or(
                        "--oidc-issuer needs --audience (the audience your tokens are issued for)",
                    )?;
                    let mut mapping = ruxiq_auth::ClaimMapping::new();
                    if let Some(t) = &tenant_claim {
                        mapping = mapping.tenant_claim(t);
                    }
                    let jwt = ruxiq_auth::JwtAuthenticator::oidc(issuer)
                        .await
                        .map_err(|e| {
                            format!("cannot use the OIDC provider {issuer}: {}", e.message)
                        })?
                        .audience([audience])
                        .mapping(mapping);
                    accepted.push(Arc::new(jwt));
                }
                match std::env::var(&api_key_env) {
                    Ok(key) if key.trim().is_empty() => {
                        return Err(format!("{api_key_env} is set but empty"));
                    }
                    Ok(key) => accepted.push(Arc::new(
                        ruxiq_serve::ApiKeys::new()
                            .key(key, ruxiq_tools::Principal::superuser().subject("api-key")),
                    )),
                    Err(_) if oidc_issuer.is_some() => {}
                    Err(_) => {
                        return Err(format!(
                            "set {api_key_env} to the API key clients must send (or use --oidc-issuer, or pass --no-auth)"
                        ));
                    }
                }
                if accepted.len() == 1 {
                    accepted.remove(0)
                } else {
                    Arc::new(ruxiq_auth::AnyOf::new(accepted))
                }
            };
            let mut server = ruxiq_serve::Server::new(auth.clone()).metrics(metrics);
            if let Some(t) = &require_permission {
                server = server.require_permission(t.clone());
            }
            for (n, a) in &app.agents {
                server = server.agent(n.clone(), a.clone());
                if a2a {
                    let public = public_url
                        .clone()
                        .unwrap_or_else(|| format!("{scheme}://{addr}"));
                    let description = cfg_description(&path, n).await;
                    let a2a_server = ruxiq_a2a::A2aServer::new(
                        a.clone(),
                        n.clone(),
                        description,
                        format!("{}/a2a/{n}", public.trim_end_matches('/')),
                    )
                    .authenticator(auth.clone());
                    server = server.mount(format!("/a2a/{n}"), a2a_server.router());
                }
            }
            for g in app.graphs.values() {
                server = server.graph(g.clone());
            }
            let listener = tokio::net::TcpListener::bind(&addr)
                .await
                .map_err(|e| format!("cannot listen on {addr}: {e}"))?;
            eprintln!(
                "serving {} agent(s) and {} graph(s) on {scheme}://{addr}  (Ctrl-C to stop)",
                app.agents.len(),
                app.graphs.len()
            );
            // one signal stops both listeners
            let (stop, stopping) = tokio::sync::watch::channel(false);
            let signal = runtime::shutdown_signal()?;
            tokio::spawn(async move {
                signal.await;
                eprintln!(
                    "stopping: letting requests in flight finish (up to {shutdown_grace_secs} s)…"
                );
                let _ = stop.send(true);
            });
            let stopped = |mut rx: tokio::sync::watch::Receiver<bool>| async move {
                // an error means the sender is gone, which also means stop
                let _ = rx.wait_for(|s| *s).await;
            };
            let grpc = match &grpc_addr {
                Some(a) => {
                    let mut g = ruxiq_grpc::GrpcServer::new(auth.clone());
                    for (n, ag) in &app.agents {
                        g = g.agent(n.clone(), ag.clone());
                    }
                    for graph in app.graphs.values() {
                        g = g.graph(graph.clone());
                    }
                    if let Some(t) = &require_permission {
                        g = g.require_permission(t.clone());
                    }
                    let l = tokio::net::TcpListener::bind(a)
                        .await
                        .map_err(|e| format!("cannot listen on {a}: {e}"))?;
                    eprintln!("gRPC on {a}{}", if tls.is_some() { " (TLS)" } else { "" });
                    let stop = stopped(stopping.clone());
                    let tls = tls.clone();
                    Some(tokio::spawn(async move {
                        match tls {
                            Some(tls) => g
                                .serve_tls_with_shutdown(l, &tls, stop)
                                .await
                                .map_err(|e| e.to_string()),
                            None => g
                                .serve_with_shutdown(l, stop)
                                .await
                                .map_err(|e| e.to_string()),
                        }
                    }))
                }
                None => None,
            };
            let serving = async {
                match &tls {
                    Some(tls) => {
                        server
                            .serve_tls_with_shutdown(listener, tls, stopped(stopping.clone()))
                            .await
                    }
                    None => {
                        server
                            .serve_with_shutdown(listener, stopped(stopping.clone()))
                            .await
                    }
                }
                .map_err(|e| e.to_string())?;
                if let Some(g) = grpc {
                    g.await
                        .map_err(|e| e.to_string())?
                        .map_err(|e| format!("gRPC server: {e}"))?;
                }
                Ok::<_, String>(())
            };
            // long streams must not keep the process alive for ever
            let deadline = async {
                stopped(stopping.clone()).await;
                tokio::time::sleep(std::time::Duration::from_secs(shutdown_grace_secs)).await;
            };
            tokio::select! {
                result = serving => result?,
                _ = deadline => eprintln!("grace period over: closing the remaining connections"),
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Worker { exit_when_idle } => worker(&cli.config, exit_when_idle).await,
        Command::Enqueue {
            agent,
            input,
            priority,
            tenant,
            max_attempts,
            idempotency_key,
        } => {
            let path = find_config(&cli.config)?;
            let cfg = load(&path).await?;
            if !cfg.agents.contains_key(&agent) {
                return Err(format!(
                    "there is no agent `{agent}`; defined: {}",
                    cfg.agents.keys().cloned().collect::<Vec<_>>().join(", ")
                ));
            }
            let store = open_queue(&cfg).await?;
            let mut job = ruxiq_worker::NewJob::new(agent, input)
                .priority(priority)
                .max_attempts(max_attempts);
            job.tenant = tenant;
            job.idempotency_key = idempotency_key;
            let job = store
                .enqueue(job, ruxiq_worker::Clock::now_ms(&ruxiq_worker::SystemClock))
                .await
                .map_err(|e| e.to_string())?;
            println!("{}", job.id);
            Ok(ExitCode::SUCCESS)
        }
        Command::Jobs { status, id } => {
            let path = find_config(&cli.config)?;
            let cfg = load(&path).await?;
            let store = open_queue(&cfg).await?;
            if let Some(id) = id {
                let job = store
                    .get(&id)
                    .await
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| format!("there is no job `{id}`"))?;
                println!("{}", serde_json::to_string_pretty(&job).unwrap_or_default());
                return Ok(ExitCode::SUCCESS);
            }
            let filter = match status.as_deref() {
                None => None,
                Some("queued") => Some(ruxiq_worker::JobStatus::Queued),
                Some("running") => Some(ruxiq_worker::JobStatus::Running),
                Some("completed") => Some(ruxiq_worker::JobStatus::Completed),
                Some("dead") => Some(ruxiq_worker::JobStatus::Dead),
                Some("cancelled") => Some(ruxiq_worker::JobStatus::Cancelled),
                Some(other) => {
                    return Err(format!(
                        "`{other}` is not a status; use queued, running, completed, dead or cancelled"
                    ));
                }
            };
            let c = store.counts().await.map_err(|e| e.to_string())?;
            println!(
                "queued {}  running {}  completed {}  dead {}  cancelled {}",
                c.queued, c.running, c.completed, c.dead, c.cancelled
            );
            for j in store.list(filter, 200).await.map_err(|e| e.to_string())? {
                let detail = j
                    .result
                    .as_ref()
                    .and_then(|r| r.output.clone())
                    .or(j.error.clone())
                    .unwrap_or_default();
                println!(
                    "{}  {:?}  {}  attempts {}  {}",
                    j.id,
                    j.status,
                    j.agent,
                    j.attempts,
                    detail
                        .chars()
                        .take(80)
                        .collect::<String>()
                        .replace('\n', " ")
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Plugins => {
            let path = find_config(&cli.config)?;
            let cfg = load(&path).await?;
            let spec = cfg.plugins.clone().unwrap_or_default();
            if spec.dirs.is_empty() {
                println!(
                    "no plugin directories are configured (add `[plugins] dirs = [\"plugins\"]`)"
                );
                return Ok(ExitCode::SUCCESS);
            }
            for dir in &spec.dirs {
                let found = ruxiq_plugin::ProcessPlugin::discover(
                    dir,
                    ruxiq_plugin::ProcessOptions::default(),
                )
                .map_err(|e| e.to_string())?;
                println!("{dir}: {} plugin(s)", found.len());
                for p in found {
                    let m = ruxiq_plugin::Plugin::manifest(&p);
                    let needs = if m.requires.is_empty() {
                        String::new()
                    } else {
                        format!(
                            "  requires {}",
                            m.requires
                                .iter()
                                .map(|(k, v)| format!("{k} {v}"))
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    };
                    println!(
                        "  {} {}  {}{needs}{}",
                        m.name,
                        m.version,
                        m.description,
                        if m.permissions.is_empty() {
                            String::new()
                        } else {
                            format!("  [permissions: {}]", m.permissions.join(", "))
                        }
                    );
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Workflow { what } => workflow(&cli.config, what).await,
        Command::Knowledge { what } => knowledge(&cli.config, what).await,
        Command::Graph { what } => graphs(&cli.config, what).await,
        Command::Eval { what } => eval(&cli.config, what).await,
    }
}

async fn eval(config: &Option<PathBuf>, cmd: EvalCmd) -> Result<ExitCode, String> {
    let EvalCmd::Run {
        set,
        agent,
        judge,
        repeats,
        concurrency,
        out,
        baseline,
        json,
    } = cmd;
    let eval_set = ruxiq_eval::EvalSet::from_file(&set).map_err(|e| e.to_string())?;
    // read the baseline first, so a typo in its path fails before any model is called
    let baseline = match &baseline {
        Some(p) => {
            let text = std::fs::read_to_string(p)
                .map_err(|e| format!("cannot read {}: {e}", p.display()))?;
            Some(
                ruxiq_eval::EvalReport::from_json(&text)
                    .map_err(|e| format!("{}: not an eval report: {e}", p.display()))?,
            )
        }
        None => None,
    };
    let path = find_config(config)?;
    let app = build(&path, |_| {}, Catalog::new()).await?;
    let target = pick(&app, &agent)?;
    let judge_llm = if eval_set.needs_judge() {
        Some(match &judge {
            Some(name) => pick(&app, name)?.llm().clone(),
            None => target.llm().clone(),
        })
    } else {
        None
    };
    let cases = eval_set.cases(judge_llm).map_err(|e| e.to_string())?;
    let report = ruxiq_eval::Evaluator::new(target)
        .repeats(repeats.max(1))
        .concurrency(concurrency.max(1))
        .evaluate(&cases)
        .await;
    if let Some(p) = &out {
        std::fs::write(p, report.to_json())
            .map_err(|e| format!("cannot write {}: {e}", p.display()))?;
    }
    if json {
        println!("{}", report.to_json());
    } else {
        print!("{}", report.render());
    }
    let ok = match &baseline {
        Some(b) => {
            let cmp = report.compare(b);
            if !json {
                println!(
                    "\nAgainst the baseline: pass rate {:+.1} points; regressions: {}; improvements: {}; new: {}",
                    cmp.pass_rate_delta * 100.0,
                    list_or_none(&cmp.regressions),
                    list_or_none(&cmp.improvements),
                    list_or_none(&cmp.new_cases),
                );
            }
            !cmp.has_regressions()
        }
        None => report.all_passed(),
    };
    Ok(if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn list_or_none(items: &[String]) -> String {
    if items.is_empty() {
        "none".into()
    } else {
        items.join(", ")
    }
}

/// The agent's system prompt, shortened, as its public description.
async fn cfg_description(path: &Path, agent: &str) -> String {
    let text = load(path)
        .await
        .ok()
        .and_then(|c| c.agents.get(agent).and_then(|a| a.system_prompt.clone()))
        .unwrap_or_default();
    let line: String = text
        .lines()
        .next()
        .unwrap_or("")
        .chars()
        .take(200)
        .collect();
    if line.is_empty() {
        format!("The `{agent}` agent.")
    } else {
        line
    }
}

const NO_QUEUE: &str = "add a `[queue]` section to the configuration";

/// The job queue: in PostgreSQL if `store.postgres` is set, otherwise a SQLite file.
async fn open_queue(cfg: &Config) -> Result<Arc<dyn ruxiq_worker::JobStore>, String> {
    let q = cfg.queue.as_ref().ok_or(NO_QUEUE)?;
    Ok(match database(cfg).await? {
        Some(db) => db,
        None => sqlite_queue(q.sqlite_path())?,
    })
}

fn sqlite_queue(path: &str) -> Result<Arc<dyn ruxiq_worker::JobStore>, String> {
    Ok(Arc::new(ruxiq_worker::SqliteJobStore::open(path).map_err(
        |e| format!("cannot open the queue {path}: {e}"),
    )?))
}

async fn worker(config: &Option<PathBuf>, exit_when_idle: Option<u64>) -> Result<ExitCode, String> {
    use ruxiq_worker::{Backoff, Schedule, Scheduler, WorkerPool};
    let path = find_config(config)?;
    let cfg = load(&path).await?;
    let q = cfg.queue.clone().ok_or(NO_QUEUE)?;
    // installed first, so a signal during start-up still stops the worker cleanly
    let signal = runtime::shutdown_signal()?;
    // one connection pool serves both the runs and the queue
    let db = database(&cfg).await?;
    let mut catalog = Catalog::new().observer(Arc::new(Metrics::new()));
    if let Some(db) = &db {
        catalog = catalog.run_store(db.clone()).checkpoints(db.clone());
    }
    let app = cfg.build(&catalog).await.map_err(|e| e.to_string())?;
    let (store, queue_name): (Arc<dyn ruxiq_worker::JobStore>, String) = match db {
        Some(db) => (db, "PostgreSQL".into()),
        None => (sqlite_queue(q.sqlite_path())?, q.sqlite_path().into()),
    };
    let mut builder = WorkerPool::builder(store.clone())
        .workers(q.workers)
        .backoff(Backoff::default())
        .on_dead(|j| {
            eprintln!(
                "job {} is dead: {}",
                j.id,
                j.error.clone().unwrap_or_default()
            )
        });
    for (name, agent) in &app.agents {
        builder = builder.agent(name.clone(), agent.clone());
    }
    if let Some(s) = q.lease_secs {
        builder = builder.lease(std::time::Duration::from_secs(s));
    }
    if let Some(n) = q.per_tenant_limit {
        builder = builder.per_tenant_limit(n);
    }
    if let Some(n) = q.breaker_threshold {
        builder = builder.circuit_breaker(
            n,
            std::time::Duration::from_secs(q.breaker_cooldown_secs.unwrap_or(30)),
        );
    }
    if let Some(s) = q.default_timeout_secs {
        builder = builder.default_timeout(std::time::Duration::from_secs(s));
    }
    for (primary, fallback) in &q.fallbacks {
        builder = builder.fallback(primary.clone(), fallback.clone());
    }
    let pool = builder.start().map_err(|e| e.to_string())?;
    let mut scheduler = Scheduler::new(store.clone());
    for s in &q.schedules {
        let schedule = match (&s.cron, s.every_secs) {
            (Some(c), _) => Schedule::cron(c),
            (None, Some(n)) => Schedule::every(std::time::Duration::from_secs(n)),
            (None, None) => unreachable!("validated"),
        }
        .map_err(|e| format!("schedule `{}`: {e}", s.name))?;
        let mut job = ruxiq_worker::NewJob::new(s.agent.clone(), s.input.clone())
            .priority(s.priority)
            .max_attempts(s.max_attempts.unwrap_or(3));
        job.tenant = s.tenant.clone();
        scheduler = if s.no_overlap {
            scheduler.add_no_overlap(s.name.clone(), schedule, job)
        } else {
            scheduler.add(s.name.clone(), schedule, job)
        };
    }
    let schedules = scheduler.start();
    eprintln!(
        "working: {} worker(s), {} agent(s), {} schedule(s) — queue {queue_name}  (Ctrl-C to stop)",
        q.workers,
        app.agents.len(),
        q.schedules.len(),
    );
    let mut idle_since: Option<std::time::Instant> = None;
    tokio::pin!(signal);
    loop {
        tokio::select! {
            _ = &mut signal => break,
            _ = tokio::time::sleep(std::time::Duration::from_millis(250)) => {}
        }
        if let Some(limit) = exit_when_idle {
            let c = store.counts().await.map_err(|e| e.to_string())?;
            if c.queued == 0 && c.running == 0 {
                let since = *idle_since.get_or_insert_with(std::time::Instant::now);
                if since.elapsed().as_secs() >= limit {
                    break;
                }
            } else {
                idle_since = None;
            }
        }
    }
    eprintln!("stopping: letting running jobs finish (up to 30 s)…");
    schedules.stop().await;
    let r = pool.shutdown(std::time::Duration::from_secs(30)).await;
    let s = pool.stats();
    eprintln!(
        "done: {} completed, {} retried, {} dead; {} finished while stopping, {} handed back",
        s.completed, s.retried, s.dead, r.finished, r.released
    );
    Ok(ExitCode::SUCCESS)
}

async fn chat(
    config: &Option<PathBuf>,
    name: &str,
    verbose: bool,
    yes: bool,
    reload: bool,
) -> Result<ExitCode, String> {
    let path = find_config(config)?;
    let tweak = |c: &mut Config| {
        if let Some(a) = c.agents.get_mut(name) {
            a.limits.stream = Some(true);
        }
    };
    let mut agent = pick(&build(&path, tweak, Catalog::new()).await?, name)?;
    let mut seen = mtimes(&path);
    let interactive = std::io::stdin().is_terminal();
    if interactive {
        eprintln!(
            "chatting with `{name}`{} — /exit to quit, /reset to start over",
            if reload {
                " (config edits are picked up)"
            } else {
                ""
            }
        );
    }
    let stdin = std::io::stdin();
    let mut lock = stdin.lock();
    let mut state: Option<RunState> = None;
    loop {
        if interactive {
            eprint!("> ");
            let _ = std::io::stderr().flush();
        }
        let mut line = String::new();
        if lock.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let line = line.trim();
        match line {
            "" => continue,
            "/exit" | "/quit" => break,
            "/reset" => {
                state = None;
                eprintln!("(conversation cleared)");
                continue;
            }
            _ => {}
        }
        if reload && mtimes(&path) != seen {
            seen = mtimes(&path);
            match build(&path, tweak, Catalog::new())
                .await
                .and_then(|a| pick(&a, name))
            {
                Ok(a) => {
                    agent = a;
                    eprintln!("(configuration reloaded)");
                }
                Err(e) => eprintln!("(configuration not reloaded: {e})"),
            }
        }
        let mut approvals = Approvals::new(&mut lock, yes);
        match session::turn(
            &agent,
            state.take(),
            line.to_string(),
            Show {
                verbose,
                quiet: false,
            },
            &mut approvals,
        )
        .await
        {
            Ok(report) => state = Some(report.state),
            Err(e) => eprintln!("error: {e}"),
        }
    }
    Ok(ExitCode::SUCCESS)
}

async fn graphs(config: &Option<PathBuf>, what: GraphCmd) -> Result<ExitCode, String> {
    let path = find_config(config)?;
    let cfg = load(&path).await?;
    match what {
        GraphCmd::List => {
            for (n, g) in &cfg.graphs {
                let nodes: Vec<&str> = g.nodes.iter().map(|x| x.id.as_str()).collect();
                println!("{n}: {}", nodes.join(", "));
            }
        }
        GraphCmd::Mermaid { name } => {
            let app = assemble(&cfg, Catalog::new()).await?;
            print!("{}", graph::pick(&app, &name)?.mermaid());
        }
        GraphCmd::Run {
            name,
            input,
            thread,
            resume,
            continue_,
            verbose,
        } => {
            let app = assemble(&cfg, Catalog::new()).await?;
            let args = graph::Run {
                input,
                thread,
                resume,
                continue_,
                verbose,
            };
            if !graph::run(&cfg, graph::pick(&app, &name)?, args).await? {
                return Ok(ExitCode::from(1));
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

async fn knowledge(config: &Option<PathBuf>, what: KnowledgeCmd) -> Result<ExitCode, String> {
    let path = find_config(config)?;
    match what {
        KnowledgeCmd::List => {
            let cfg = load(&path).await?;
            for (n, k) in &cfg.knowledge {
                println!(
                    "{n}  ({}/{}{})  sources: {}",
                    k.embedding.provider,
                    k.embedding.model,
                    if k.hybrid { ", hybrid" } else { "" },
                    if k.sources.is_empty() {
                        "(none)".to_string()
                    } else {
                        k.sources.join(", ")
                    }
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        KnowledgeCmd::Sync { name } => {
            let app = build(&path, |_| {}, Catalog::new()).await?;
            let mut failed = false;
            for (source, r) in app.sync_knowledge(&name).await.map_err(|e| e.to_string())? {
                println!(
                    "{source}: {} documents, {} chunks added, {} unchanged, {} removed",
                    r.ingest.documents,
                    r.ingest.chunks_added,
                    r.ingest.chunks_unchanged,
                    r.removed.len()
                );
                if let Some(why) = &r.removals_skipped {
                    println!("  removals skipped: {why}");
                }
                for f in &r.ingest.failures {
                    failed = true;
                    eprintln!("  failed: {}: {}", f.target, f.error);
                }
            }
            Ok(if failed {
                ExitCode::from(1)
            } else {
                ExitCode::SUCCESS
            })
        }
    }
}

async fn workflow(config: &Option<PathBuf>, what: WorkflowCmd) -> Result<ExitCode, String> {
    let path = find_config(config)?;
    match what {
        WorkflowCmd::List => {
            let cfg = load(&path).await?;
            for (n, w) in &cfg.workflows {
                println!(
                    "{n}: {}",
                    w.nodes
                        .iter()
                        .map(|x| x.id.as_str())
                        .collect::<Vec<_>>()
                        .join(" → ")
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        WorkflowCmd::Run { name, input, yes } => {
            let app = build(&path, |_| {}, Catalog::new()).await?;
            let wf = app.workflow(&name).ok_or_else(|| {
                format!(
                    "there is no workflow `{name}`; defined: {}",
                    app.workflows.keys().cloned().collect::<Vec<_>>().join(", ")
                )
            })?;
            let inputs: serde_json::Value = serde_json::from_str(&input)
                .map_err(|e| format!("--input is not valid JSON: {e}"))?;
            let engine = app.engine();
            let mut state = engine.run(&wf, inputs).await.map_err(|e| e.to_string())?;
            let stdin = std::io::stdin();
            let mut lock = stdin.lock();
            while state.status == WorkflowStatus::WaitingApproval {
                for (node, prompt) in state
                    .waiting_approval()
                    .into_iter()
                    .map(|(n, p)| (n.to_string(), p.to_string()))
                    .collect::<Vec<_>>()
                {
                    let ok = yes || {
                        eprint!("\n{prompt}\nApprove `{node}`? [y/N] ");
                        let _ = std::io::stderr().flush();
                        let mut l = String::new();
                        lock.read_line(&mut l)
                            .map(|n| {
                                n > 0
                                    && matches!(l.trim().to_ascii_lowercase().as_str(), "y" | "yes")
                            })
                            .unwrap_or(false)
                    };
                    let decision = if ok {
                        ApprovalDecision::Approve { note: None }
                    } else {
                        ApprovalDecision::Reject {
                            reason: "declined at the terminal".into(),
                        }
                    };
                    engine
                        .resolve_approval(&mut state, &node, decision)
                        .await
                        .map_err(|e| e.to_string())?;
                }
                state = engine
                    .resume(&wf, state, WorkflowControl::new())
                    .await
                    .map_err(|e| e.to_string())?;
            }
            let failed: Vec<String> = state
                .nodes
                .iter()
                .filter(|(_, n)| matches!(n.status, NodeStatus::Failed { .. }))
                .map(|(k, _)| k.clone())
                .collect();
            println!(
                "{}",
                serde_json::json!({"status": state.status, "outputs": state.outputs(), "failed": failed})
            );
            Ok(if state.status == WorkflowStatus::Completed {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            })
        }
    }
}
