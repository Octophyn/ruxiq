//! Ruxiq agents over gRPC.
//!
//! One service, [`pb::agent_service_server::AgentService`], with unary `Run`, server-streaming `Stream`, a
//! bidirectional `Chat` conversation, `Approve` and `Cancel`. Callers authenticate with `authorization: Bearer
//! <token>` metadata through the same [`Authenticator`](ruxiq_serve::Authenticator)s as the HTTP server, so API keys
//! and OIDC tokens both work, and `require_permission` gives each agent its own permission.
//!
//! With the feature `graph` a second service, `pb::graph_service_server::GraphService`, serves `ruxiq-graph` graphs:
//! threads to run, stream, resume, inspect and go back in (`GrpcServer::graph`).
//!
//! The protocol definition is `proto/ruxiq.proto`; generate clients for any language from it.
#![warn(missing_docs)]

/// The messages and service stubs generated from `proto/ruxiq.proto` (see that file for their documentation).
#[allow(missing_docs)]
pub mod pb {
    tonic::include_proto!("ruxiq.v1");
}

#[cfg(feature = "graph")]
mod graphs;
mod server;
#[cfg(feature = "tls")]
mod tls;

#[cfg(feature = "graph")]
pub use graphs::GraphApi;
pub use server::GrpcServer;
#[cfg(feature = "tls")]
pub use tls::TlsConnectInfo;
