//! The types most applications use, for one glob import: `use ruxiq::prelude::*;`.
//!
//! What is included depends on the enabled features; everything else stays in its module (`ruxiq::rag::…`).
//! Traits are included so their methods can be called, and `Arc`, because every shared component is passed as
//! one, and `async_trait`, which implementing Ruxiq's traits needs.
//!
//! ```
//! use ruxiq::prelude::*;
//! # #[cfg(feature = "tools")] {
//!
//! /// Adds two numbers.
//! #[tool(read_only)]
//! async fn add(a: f64, b: f64) -> f64 {
//!     a + b
//! }
//!
//! let tools: Vec<Arc<dyn Tool>> = vec![Arc::new(add_tool())];
//! # assert_eq!(tools[0].spec().name, "add");
//! # }
//! ```

pub use std::sync::Arc;

pub use async_trait::async_trait;

#[cfg(feature = "models")]
pub use ruxiq_models::{
    embedding::EmbeddingModel,
    llm::{LLM, Ollama, OllamaConfig},
    prompt::{Message, Role},
};

#[cfg(feature = "openai")]
pub use ruxiq_models::{embedding::OpenAiEmbedding, llm::OpenAI, llm::OpenAIConfig};

#[cfg(feature = "anthropic")]
pub use ruxiq_models::llm::{Anthropic, AnthropicConfig};

#[cfg(feature = "gemini")]
pub use ruxiq_models::{embedding::GeminiEmbedding, llm::Gemini, llm::GeminiConfig};

#[cfg(feature = "models")]
pub use ruxiq_models::embedding::OllamaEmbedding;

#[cfg(feature = "tools")]
pub use ruxiq_tools::{
    FnTool, NoArgs, Principal, Risk, Tool, ToolArgs, ToolContext, ToolError, ToolOutput,
    ToolRegistry, ToolSpec, tool,
};

#[cfg(feature = "agent")]
pub use ruxiq_agent::{
    Agent, AgentConfig, AgentError, AgentEvent, Decision, Guard, Hook, RunOptions, RunReport,
    RunStatus,
};

#[cfg(feature = "graph")]
pub use ruxiq_graph::{
    AgentNode, Command, END, Graph, GraphError, GraphInput, GraphState, GraphStatus, HasMessages,
    InMemoryCheckpoints, Next, NodeCtx, RunConfig, START, StateGraph, ToolsNode,
};

#[cfg(feature = "rag")]
pub use ruxiq_rag::{
    InMemoryVectorStore, KnowledgeBase, Query, RagError, Retriever, VectorStore,
    model::{Document, Source, SourceKind},
};

#[cfg(feature = "memory")]
pub use ruxiq_memory::{
    Caller, InMemoryStore, MemoryManager, MemoryStore, NewMemory, RecallQuery, Scope,
};

#[cfg(feature = "session")]
pub use ruxiq_session::{
    ArtifactStore, InMemoryArtifacts, InMemorySessions, Runner, SessionError, SessionStore,
};

#[cfg(feature = "workflow")]
pub use ruxiq_workflow::{Engine, Workflow, WorkflowError};

#[cfg(feature = "multi")]
pub use ruxiq_multi::{AgentTool, Swarm};

#[cfg(feature = "serve")]
pub use ruxiq_serve::{ApiKeys, Server};

#[cfg(feature = "config")]
pub use ruxiq_config::{App, Catalog, Config, ConfigError};
