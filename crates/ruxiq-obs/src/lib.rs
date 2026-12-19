//! Observability for Ruxiq agents: metrics, cost estimates and an event log, fed by the
//! agent's [`Observer`](ruxiq_agent::Observer) hook.
//!
//! ```ignore
//! let metrics = Arc::new(Metrics::new().pricing(Pricing::new(0.25, 1.25)));
//! let agent = Agent::builder(llm).observer(metrics.clone()).build()?;
//! // later: metrics.render_prometheus()
//! ```
#![warn(missing_docs)]

mod histogram;
mod log;
mod metrics;
#[cfg(feature = "otlp")]
mod otlp;

pub use histogram::Histogram;
pub use log::JsonlLog;
pub use metrics::{AgentStats, Metrics, Pricing, ToolStats};
#[cfg(feature = "otlp")]
pub use otlp::{OtlpExporter, TraceContext};
