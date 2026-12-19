//! Serve Ruxiq agents over HTTP.
//!
//! * `POST /v1/agents/{name}/run` — run and return the result.
//! * `POST /v1/agents/{name}/stream` — stream events as Server-Sent Events, or as NDJSON with
//!   `Accept: application/x-ndjson`. The last frame is the run's report.
//! * `GET  /v1/agents/{name}/ws` — a WebSocket conversation: send `{"input": "..."}`, receive events and a
//!   report; send more input to continue, `{"decisions": [...]}` to answer approvals, `{"cancel": true}` to stop.
//! * `GET  /v1/agents/{name}/runs/{id}` and `POST .../approvals`, `POST .../cancel` — inspect, approve, stop
//!   (state lookups need the agent to have a run store).
//! * `/v1/graphs/...` — conversations (threads) with `ruxiq-graph` graphs: run, stream, inspect, resume, go back in
//!   time (feature `graph`, see [`Server::graph`]).
//! * `GET /metrics` (Prometheus), `GET /healthz`.
//!
//! Requests are authenticated by an [`Authenticator`]; the principal it returns is who the agent's tools act
//! for. A `traceparent` header joins the run to the caller's distributed trace (see `ruxiq-obs`'s OTLP exporter).
//! A streaming client that disconnects cancels its run unless you turn that off.
#![warn(missing_docs)]

mod auth;
#[cfg(feature = "graph")]
mod graphs;
mod server;
#[cfg(feature = "tls")]
pub mod tls;

#[cfg(feature = "tls")]
pub use tls::{ClientAuth, TlsConfig, TlsError, TlsListener, TlsStream};

pub use auth::{ApiKeys, AuthError, Authenticator, NoAuth};

/// Whether a principal says who is calling: it has a subject or a tenant. Runs started by a principal without either have
/// no owner, so servers refuse such callers unless told to allow them.
pub fn has_identity(principal: &ruxiq_tools::Principal) -> bool {
    principal.subject.is_some() || principal.tenant.is_some()
}

/// The message servers answer to a caller with no identity.
pub const NO_IDENTITY: &str = "these credentials carry no identity (no subject and no tenant), so the run could not be owned; give the API key or token a subject, or allow anonymous callers explicitly";
pub use server::Server;
