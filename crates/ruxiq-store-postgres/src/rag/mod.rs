//! Retrieval stores (feature `rag`): pgvector vectors, full-text keyword search and the entity graph's chunks.
//!
//! Each store is scoped to a *collection* (one corpus) and a *tenant*: every query filters on both, so tenants
//! sharing a collection never see each other's chunks.

mod graph;
mod keyword;
mod vector;

pub use graph::PgGraphStore;
pub use keyword::PgKeywordIndex;
pub use vector::PgVectorStore;

use ruxiq_rag::{Filter, RagError};
use serde_json::Value;
use tokio_postgres::types::{Json, ToSql};

use crate::Describe;

pub(crate) type Param = Box<dyn ToSql + Sync + Send>;

pub(crate) fn refs(params: &[Param]) -> Vec<&(dyn ToSql + Sync)> {
    params
        .iter()
        .map(|p| p.as_ref() as &(dyn ToSql + Sync))
        .collect()
}

pub(crate) fn store_err(e: impl std::fmt::Display) -> RagError {
    RagError::Store(format!("postgres: {e}"))
}

pub(crate) fn pg_err(e: tokio_postgres::Error) -> RagError {
    RagError::Store(format!("postgres: {}", e.describe()))
}

/// A collection name: lowercase letters, digits and underscores, 1 to 48 characters (it becomes part of a table
/// name).
pub(crate) fn check_collection(name: &str) -> Result<(), crate::PgError> {
    let ok = !name.is_empty()
        && name.len() <= 48
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
    if ok {
        Ok(())
    } else {
        Err(crate::PgError::Config(format!(
            "`{name}` is not a usable collection name (lowercase letters, digits and underscores, at most 48)"
        )))
    }
}

/// PostgreSQL text cannot hold NUL characters; they are dropped from what is indexed (the stored chunk keeps them).
pub(crate) fn without_nul(s: &str) -> std::borrow::Cow<'_, str> {
    if s.contains('\0') {
        std::borrow::Cow::Owned(s.replace('\0', ""))
    } else {
        std::borrow::Cow::Borrowed(s)
    }
}

/// Metadata as `jsonb` accepts it: NUL characters removed from every string.
pub(crate) fn jsonb_safe(v: &Value) -> Value {
    match v {
        Value::String(s) => Value::String(without_nul(s).into_owned()),
        Value::Array(a) => Value::Array(a.iter().map(jsonb_safe).collect()),
        Value::Object(o) => Value::Object(
            o.iter()
                .map(|(k, v)| (without_nul(k).into_owned(), jsonb_safe(v)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Translates a [`Filter`] into SQL over the `jsonb` column `col`, with the same meaning as [`Filter::matches`]:
/// dotted paths, arrays matching any element, missing fields failing comparisons, `null` counting as absent.
/// Values travel as parameters, never as SQL text.
pub(crate) fn filter_sql(f: &Filter, col: &str, params: &mut Vec<Param>) -> String {
    let path = |params: &mut Vec<Param>, key: &str| {
        let parts: Vec<String> = key.split('.').map(str::to_owned).collect();
        params.push(Box::new(parts));
        format!("({col} #> ${}::text[])", params.len())
    };
    match f {
        Filter::Eq(k, v) => {
            let x = path(params, k);
            eq_sql(&x, v, params)
        }
        Filter::Ne(k, v) => {
            let x = path(params, k);
            format!("(NOT {})", eq_sql(&x, v, params))
        }
        Filter::In(k, vs) => {
            let x = path(params, k);
            if vs.is_empty() {
                return "FALSE".into();
            }
            let parts: Vec<String> = vs.iter().map(|v| eq_sql(&x, v, params)).collect();
            format!("({})", parts.join(" OR "))
        }
        Filter::Gt(k, n) | Filter::Gte(k, n) | Filter::Lt(k, n) | Filter::Lte(k, n) => {
            let op = match f {
                Filter::Gt(..) => ">",
                Filter::Gte(..) => ">=",
                Filter::Lt(..) => "<",
                _ => "<=",
            };
            let x = path(params, k);
            params.push(Box::new(*n));
            format!(
                "COALESCE(CASE WHEN jsonb_typeof({x}) = 'number' THEN ({x})::float8 {op} ${}::float8 END, FALSE)",
                params.len()
            )
        }
        Filter::Exists(k) => {
            let x = path(params, k);
            format!("COALESCE(jsonb_typeof({x}) <> 'null', FALSE)")
        }
        Filter::And(fs) if fs.is_empty() => "TRUE".into(),
        Filter::Or(fs) if fs.is_empty() => "FALSE".into(),
        Filter::And(fs) | Filter::Or(fs) => {
            let joiner = if matches!(f, Filter::And(_)) {
                " AND "
            } else {
                " OR "
            };
            let parts: Vec<String> = fs.iter().map(|g| filter_sql(g, col, params)).collect();
            format!("({})", parts.join(joiner))
        }
        Filter::Not(g) => format!("(NOT {})", filter_sql(g, col, params)),
    }
}

fn eq_sql(x: &str, v: &Value, params: &mut Vec<Param>) -> String {
    params.push(Box::new(Json(jsonb_safe(v))));
    let p = params.len();
    format!(
        "COALESCE(CASE WHEN jsonb_typeof({x}) = 'array' \
         THEN EXISTS (SELECT 1 FROM jsonb_array_elements({x}) e WHERE e = ${p}::jsonb) \
         ELSE {x} = ${p}::jsonb END, FALSE)"
    )
}

/// SQLSTATE 42P01: the table does not exist yet (nothing was stored in the collection).
pub(crate) fn is_missing_table(e: &tokio_postgres::Error) -> bool {
    e.code() == Some(&tokio_postgres::error::SqlState::UNDEFINED_TABLE)
}

/// A chunk read back from its `json` column.
pub(crate) fn chunk_from(text: &str) -> Result<ruxiq_rag::model::Chunk, RagError> {
    serde_json::from_str(text).map_err(|e| RagError::Store(format!("corrupt chunk: {e}")))
}
