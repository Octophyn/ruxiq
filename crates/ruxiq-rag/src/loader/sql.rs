use std::path::PathBuf;

use async_stream::stream;
use futures_util::stream::BoxStream;
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags};
use serde_json::Value;

use super::{Loader, SourceScope};
use crate::error::{RagError, Result};
use crate::model::{Document, Source, SourceKind};

/// Turns the rows of a SQLite query into documents, one per row.
///
/// The database is opened read-only and the statement must not write, so a
/// misconfigured query cannot damage the data. Rows are read into memory in
/// one go (up to `max_rows`); page large tables by narrowing the query.
#[derive(Debug, Clone)]
pub struct SqliteLoader {
    path: PathBuf,
    query: String,
    name: String,
    id_column: String,
    text_columns: Vec<String>,
    metadata_columns: Vec<String>,
    max_rows: usize,
}

impl SqliteLoader {
    /// `name` labels this dataset inside document uris (e.g. the table name).
    pub fn new(
        path: impl Into<PathBuf>,
        query: impl Into<String>,
        name: impl Into<String>,
        id_column: impl Into<String>,
    ) -> Self {
        Self {
            path: path.into(),
            query: query.into(),
            name: name.into(),
            id_column: id_column.into(),
            text_columns: vec![],
            metadata_columns: vec![],
            max_rows: 1_000_000,
        }
    }

    /// Column whose value becomes part of the document text (`column: value` lines). Repeatable.
    pub fn text_column(mut self, column: impl Into<String>) -> Self {
        self.text_columns.push(column.into());
        self
    }

    /// Column copied into the document metadata. Repeatable.
    pub fn metadata_column(mut self, column: impl Into<String>) -> Self {
        self.metadata_columns.push(column.into());
        self
    }

    /// Most rows loaded (default 1 000 000).
    pub fn max_rows(mut self, n: usize) -> Self {
        self.max_rows = n;
        self
    }

    fn uri_prefix(&self) -> String {
        let path = std::fs::canonicalize(&self.path).unwrap_or_else(|_| self.path.clone());
        format!("sqlite:{}#{}/", path.display(), self.name)
    }

    fn read_all(&self) -> Result<Vec<Result<Document>>> {
        let db = |e: rusqlite::Error| RagError::Store(format!("sqlite loader: {e}"));
        let conn = Connection::open_with_flags(
            &self.path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(db)?;
        let mut stmt = conn.prepare(&self.query).map_err(db)?;
        if !stmt.readonly() {
            return Err(RagError::Config(
                "the loader query must be read-only".into(),
            ));
        }
        let columns: Vec<String> = stmt.column_names().map(|c| c.to_string()).collect();
        let index_of = |name: &str| {
            columns
                .iter()
                .position(|c| c.eq_ignore_ascii_case(name))
                .ok_or_else(|| {
                    RagError::Config(format!(
                        "column `{name}` is not returned by the query (got {columns:?})"
                    ))
                })
        };
        let id_idx = index_of(&self.id_column)?;
        let text_idx: Vec<(usize, &String)> = self
            .text_columns
            .iter()
            .map(|c| index_of(c).map(|i| (i, c)))
            .collect::<Result<_>>()?;
        let meta_idx: Vec<(usize, &String)> = self
            .metadata_columns
            .iter()
            .map(|c| index_of(c).map(|i| (i, c)))
            .collect::<Result<_>>()?;

        let prefix = self.uri_prefix();
        let mut out = Vec::new();
        let mut rows = stmt.query([]).map_err(db)?;
        while let Some(row) = rows.next().map_err(db)? {
            if out.len() >= self.max_rows {
                break;
            }
            let cell = |i: usize| -> Option<String> {
                match row.get_ref(i).ok()? {
                    ValueRef::Null | ValueRef::Blob(_) => None,
                    ValueRef::Integer(n) => Some(n.to_string()),
                    ValueRef::Real(f) => Some(f.to_string()),
                    ValueRef::Text(t) => Some(String::from_utf8_lossy(t).into_owned()),
                }
            };
            let Some(id) = cell(id_idx) else {
                out.push(Err(RagError::InvalidInput(format!(
                    "row {} has no `{}` value",
                    out.len() + 1,
                    self.id_column
                ))));
                continue;
            };
            let text = text_idx
                .iter()
                .filter_map(|(i, name)| {
                    cell(*i)
                        .filter(|v| !v.trim().is_empty())
                        .map(|v| format!("{name}: {v}"))
                })
                .collect::<Vec<_>>()
                .join("\n");
            if text.is_empty() {
                continue;
            }
            let mut doc = Document::new(
                Source::new(SourceKind::Database, format!("{prefix}{id}")),
                text,
            )
            .metadata("id", id)
            .metadata("dataset", self.name.clone());
            for (i, name) in &meta_idx {
                let value = match row.get_ref(*i).map_err(db)? {
                    ValueRef::Integer(n) => Value::from(n),
                    ValueRef::Real(f) => Value::from(f),
                    ValueRef::Text(t) => Value::from(String::from_utf8_lossy(t).into_owned()),
                    _ => continue,
                };
                doc.metadata.insert((*name).clone(), value);
            }
            out.push(Ok(doc));
        }
        Ok(out)
    }
}

impl Loader for SqliteLoader {
    fn scope(&self) -> Option<SourceScope> {
        Some(SourceScope::prefix(SourceKind::Database, self.uri_prefix()))
    }

    fn load(&self) -> BoxStream<'_, Result<Document>> {
        Box::pin(stream! {
            let this = self.clone();
            match tokio::task::spawn_blocking(move || this.read_all()).await {
                Ok(Ok(docs)) => { for d in docs { yield d; } }
                Ok(Err(e)) => yield Err(e),
                Err(e) => yield Err(RagError::Store(format!("sqlite loader task failed: {e}"))),
            }
        })
    }
}
