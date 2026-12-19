//! Prompt templates: text with `{placeholders}`, chat message templates, and few-shot examples.
//!
//! * [`PromptTemplate`] — one string with `{name}` placeholders, parsed once and rendered many times.
//! * [`TypedTemplate`] — a `PromptTemplate` checked once against a Rust type, then rendered from values of it.
//! * [`ChatTemplate`] — an ordered list of system / user / assistant templates and `history` slots,
//!   rendered into `Vec<Message>` or straight into a [`Prompt`](crate::prompt::Prompt).
//! * [`FewShot`] — a set of [`Example`]s, an example format and an [`ExampleSelector`]
//!   ([`FirstK`], [`SemanticSelector`], [`MaxChars`]).
//!
//! Values are always inserted verbatim: a value that itself contains `{x}` is never parsed again, so user input
//! cannot inject placeholders.
//!
//! ```
//! use ruxiq_models::template::{PromptTemplate, Vars};
//!
//! let t = PromptTemplate::new("Hello {user.name}, you have {count} new messages. {{literal}}")?;
//! let vars = Vars::from_json(serde_json::json!({"user": {"name": "Ada"}, "count": 3}))?;
//! assert_eq!(t.render(&vars)?, "Hello Ada, you have 3 new messages. {literal}");
//! # Ok::<(), ruxiq_models::template::TemplateError>(())
//! ```

mod chat;
mod few_shot;
mod text;
mod typed;

pub use chat::{ChatTemplate, Histories, IntoTemplate};
pub use few_shot::{Example, ExampleSelector, FewShot, FirstK, MaxChars, SemanticSelector};
pub use text::{PromptTemplate, Vars};
pub use typed::TypedTemplate;

use crate::error::ModelError;

/// Everything that can go wrong while parsing or rendering a template.
///
/// ```
/// use ruxiq_models::template::{PromptTemplate, TemplateError};
///
/// assert!(matches!(PromptTemplate::new("Hi {name"), Err(TemplateError::UnclosedBrace { .. })));
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TemplateError {
    /// A `{` without a matching `}`. `position` is the byte offset of the `{`.
    #[error("unclosed '{{' at byte {position}")]
    UnclosedBrace {
        /// Byte offset in the template.
        position: usize,
    },
    /// A lone `}` (write `}}` for a literal brace). `position` is its byte offset.
    #[error("unmatched '}}' at byte {position} (use '}}}}' for a literal brace)")]
    UnmatchedBrace {
        /// Byte offset in the template.
        position: usize,
    },
    /// A placeholder whose name is empty or not `[A-Za-z_][A-Za-z0-9_]*` segments joined by `.`.
    #[error("invalid placeholder name {name:?} at byte {position}")]
    InvalidName {
        /// The name.
        name: String,
        /// Byte offset in the template.
        position: usize,
    },
    /// No value was supplied for this variable.
    #[error("missing template variable {0:?}")]
    Missing(String),
    /// Variables (or histories) that the template does not use; only reported by strict templates and by
    /// [`PromptTemplate::partial`] for a name the template does not contain.
    #[error("unused template variables: {}", .0.join(", "))]
    Unused(Vec<String>),
    /// A [`ChatTemplate`] history slot had no messages supplied.
    #[error("missing history {0:?}")]
    MissingHistory(String),
    /// [`Vars::from_json`] was given something other than a JSON object.
    #[error("template variables must be a JSON object")]
    NotAnObject,
    /// An [`ExampleSelector`] returned an index outside the example list.
    #[error("example selector returned index {index} but there are only {len} examples")]
    InvalidSelection {
        /// The index returned.
        index: usize,
        /// Number of examples.
        len: usize,
    },
    /// A placeholder that is not a field of the type a [`TypedTemplate`] renders.
    #[error("{name:?} is not a field of {type_name}")]
    NotAField {
        /// The name.
        name: String,
        /// The type rendered.
        type_name: String,
    },
    /// The value given to a [`TypedTemplate`] did not serialise to a JSON object.
    #[error("the values could not be used: {0}")]
    Values(String),
    /// Embedding the examples or the input failed (semantic selection).
    #[error("embedding failed: {0}")]
    Embedding(#[from] ModelError),
}
