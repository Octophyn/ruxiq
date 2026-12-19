//! Sessions for Ruxiq agents: a conversation that continues across turns, state in four
//! scopes, versioned artifacts, and a [`Runner`] that ties them to an [`Agent`](ruxiq_agent::Agent).
//!
//! ```ignore
//! let mut builder = Agent::builder(llm)
//!     .system_prompt("You help {user:name}. Their plan: {artifact.user:plan.md?}")
//!     .output_key("last_answer");
//! for tool in artifact_tools() {
//!     builder = builder.tool(tool);
//! }
//! let agent = Arc::new(builder.build()?);
//! let runner = Runner::new("support", agent, Arc::new(SqliteSessions::open("sessions.db")?))
//!     .artifacts(Arc::new(LimitedArtifacts::new(Arc::new(FsArtifacts::new("artifacts"))).max_bytes(1 << 20)));
//! let turn = runner.run("ada", "chat-1", "Where were we?", RunOptions::new().principal(caller)).await?;
//! ```
//!
//! State scopes (by key prefix)
//!
//! | Prefix | Shared by | Saved |
//! |---|---|---|
//! | none | this session | yes |
//! | `user:` | every session of the user in the app | yes |
//! | `app:` | every session of every user in the app | yes |
//! | `temp:` | this turn | no |
//!
//! Tools and hooks reach the session through [`SessionHandle`] (`ctx.extension::<SessionHandle>()`); their changes are
//! saved with the turn. Artifact names starting with `user:` belong to the user, others to the session.
//!
//! Your own parts fit in through traits, each with a behaviour suite in `ruxiq_testkit::conformance`:
//!
//! | Trait | Built in | Suite |
//! |---|---|---|
//! | [`SessionStore`] | [`InMemorySessions`], `SqliteSessions` (feature `sqlite`), PostgreSQL in `ruxiq-store-postgres` | `session_store` |
//! | [`ArtifactStore`] | [`InMemoryArtifacts`], [`FsArtifacts`], `ObjectStoreArtifacts` (S3, GCS, Azure; feature `object-store`/`s3`), PostgreSQL | `artifact_store` |
//!
//! Features: `sqlite`, `object-store`, `s3`, `memory` ([`ingest_session`] saves a session as a
//! long-term memory).
#![warn(missing_docs)]

mod artifact;
mod error;
mod fs;
mod handle;
#[cfg(feature = "memory")]
mod memory;
#[cfg(feature = "object-store")]
mod object;
mod runner;
mod session;
#[cfg(feature = "sqlite")]
mod sqlite;
mod store;
mod tools;

pub use artifact::{
    Artifact, ArtifactInfo, ArtifactScope, ArtifactStore, InMemoryArtifacts, LimitedArtifacts,
    MAX_NAME_LEN, is_user_artifact, validate_name,
};
pub use error::{Result, SessionError};
pub use fs::FsArtifacts;
pub use handle::SessionHandle;
#[cfg(feature = "memory")]
pub use memory::ingest_session;
#[cfg(feature = "object-store")]
pub use object::ObjectStoreArtifacts;
#[cfg(feature = "s3")]
pub use object::S3Artifacts;
#[cfg(feature = "object-store")]
pub use object_store;
pub use runner::{Runner, Turn};
pub use session::{
    APP_PREFIX, Commit, EventKind, ScopedDelta, Session, SessionEvent, SessionInfo, SessionKey,
    SessionOwner, TEMP_PREFIX, USER_PREFIX, apply_delta, merged_state, new_id,
};
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteSessions;
pub use store::{InMemorySessions, SessionStore};
pub use tools::artifact_tools;
