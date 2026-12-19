#[cfg(feature = "api")]
mod api;
mod fs;
#[cfg(feature = "git")]
mod git;
#[cfg(feature = "object-store")]
mod object;
#[cfg(feature = "web")]
mod robots;
#[cfg(feature = "sqlite")]
mod sql;
#[cfg(feature = "web")]
mod web;

#[cfg(feature = "api")]
pub use api::{ApiLoader, Pagination};
pub use fs::FileSystemLoader;
#[cfg(feature = "git")]
pub use git::GitLoader;
#[cfg(feature = "object-store")]
pub use object::ObjectStoreLoader;
#[cfg(feature = "s3")]
pub use object::S3Loader;
/// The `object_store` crate, for building any backend [`ObjectStoreLoader`] can read.
#[cfg(feature = "object-store")]
pub use object_store;
#[cfg(feature = "sqlite")]
pub use sql::SqliteLoader;
#[cfg(feature = "web")]
pub use web::{WebLoader, WebLoaderConfig};

use futures_util::stream::{self, BoxStream};

use crate::error::Result;
use crate::model::{Document, Source, SourceKind};

/// The slice of the knowledge base a loader is responsible for: documents of
/// one kind whose uri starts with a prefix (or equals it exactly).
///
/// [`Ingestor::sync`](crate::Ingestor::sync) uses it to decide which stored
/// documents may be removed when they no longer appear in the source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceScope {
    /// The kind of source.
    pub kind: SourceKind,
    /// The uri prefix, or the exact uri.
    pub uri_prefix: String,
    /// Whether `uri_prefix` must match exactly.
    pub exact: bool,
}

impl SourceScope {
    /// Documents of `kind` whose uri starts with `uri_prefix`.
    pub fn prefix(kind: SourceKind, uri_prefix: impl Into<String>) -> Self {
        Self {
            kind,
            uri_prefix: uri_prefix.into(),
            exact: false,
        }
    }

    /// The one document of `kind` at `uri`.
    pub fn exact(kind: SourceKind, uri: impl Into<String>) -> Self {
        Self {
            kind,
            uri_prefix: uri.into(),
            exact: true,
        }
    }

    /// Whether `source` is in scope.
    pub fn contains(&self, source: &Source) -> bool {
        source.kind == self.kind
            && if self.exact {
                source.uri == self.uri_prefix
            } else {
                source.uri.starts_with(&self.uri_prefix)
            }
    }
}

/// Produces documents from some source. Errors are per document, so one
/// unreadable file does not end the stream.
///
/// Implementors must guarantee that each `load` call starts a fresh, finite pass over the source, that a source's
/// URI (from which the document id is derived) is the same on every pass, and, when `scope` is given, that one
/// complete pass yields every document inside it: [`Ingestor::sync`](crate::Ingestor::sync) removes stored
/// documents in scope that were not yielded. Dropping the stream stops loading.
///
/// `scope` defaults to `None` (cannot be synced).
///
/// Check an implementation with `ruxiq_testkit::conformance::loader`.
pub trait Loader: Send + Sync {
    /// Yields the documents.
    fn load(&self) -> BoxStream<'_, Result<Document>>;

    /// Which stored documents this loader owns, for syncing deletions.
    /// `None` (the default) means the loader cannot be synced.
    fn scope(&self) -> Option<SourceScope> {
        None
    }
}

/// Serves documents that are already in memory.
pub struct MemoryLoader {
    documents: Vec<Document>,
    scope: Option<SourceScope>,
}

impl MemoryLoader {
    /// Yields `documents`.
    pub fn new(documents: Vec<Document>) -> Self {
        Self {
            documents,
            scope: None,
        }
    }

    /// Makes the loader syncable over `scope`.
    pub fn scoped(mut self, scope: SourceScope) -> Self {
        self.scope = Some(scope);
        self
    }
}

impl Loader for MemoryLoader {
    fn load(&self) -> BoxStream<'_, Result<Document>> {
        Box::pin(stream::iter(self.documents.iter().cloned().map(Ok)))
    }

    fn scope(&self) -> Option<SourceScope> {
        self.scope.clone()
    }
}
