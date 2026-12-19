use std::collections::BTreeSet;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{FnTool, Risk, Tool, ToolError};

#[derive(Deserialize, JsonSchema)]
struct QueryArgs {
    /// One SQL statement. Use `?` placeholders and pass values in `params` instead of writing them into the text.
    sql: String,
    /// Values for the `?` placeholders, in order.
    #[serde(default)]
    params: Vec<Value>,
}

/// A SQLite database an agent can query.
///
/// Least privilege is enforced by SQLite itself, not by inspecting the text: a read-only database is opened
/// read-only, `ATTACH` and `DETACH` are always denied (they can reach other files), extensions cannot be
/// loaded, only one statement runs per call, results are capped, a statement that runs too long is
/// interrupted, and no string or blob may grow past [`SqlTool::max_value_bytes`] (one expression such as
/// `printf('%.*c', 900000000, 'x')` would otherwise allocate a gigabyte before the time limit could act).
/// Optionally only listed tables can be read.
pub struct SqlTool {
    conn: Arc<Mutex<Connection>>,
    writable: bool,
    max_rows: usize,
    timeout: Duration,
    tables: Option<BTreeSet<String>>,
}

/// Default for [`SqlTool::max_value_bytes`]: 1 MiB.
const DEFAULT_MAX_VALUE_BYTES: usize = 1 << 20;

fn limit_value_bytes(conn: &Connection, bytes: usize) -> Result<(), ToolError> {
    let bytes = i32::try_from(bytes.max(1)).unwrap_or(i32::MAX);
    conn.set_limit(rusqlite::limits::Limit::SQLITE_LIMIT_LENGTH, bytes)
        .map(|_| ())
        .map_err(|e| ToolError::failed(format!("cannot limit value sizes: {e}")))
}

fn db_err(e: rusqlite::Error) -> ToolError {
    // SQL mistakes are for the model to fix, not transient faults
    ToolError::InvalidInput(format!("SQL error: {e}"))
}

impl SqlTool {
    /// Opens `path`; read-only unless `writable`.
    pub fn open(path: impl AsRef<Path>, writable: bool) -> Result<Self, ToolError> {
        let flags = if writable {
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE
        } else {
            OpenFlags::SQLITE_OPEN_READ_ONLY
        } | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(path, flags)
            .map_err(|e| ToolError::failed(format!("cannot open the database: {e}")))?;
        limit_value_bytes(&conn, DEFAULT_MAX_VALUE_BYTES)?;
        Ok(Self::wrap(conn, writable))
    }

    /// A fresh in-memory database (writable), for scratch work and tests.
    pub fn in_memory() -> Result<Self, ToolError> {
        let conn = Connection::open_in_memory().map_err(db_err)?;
        limit_value_bytes(&conn, DEFAULT_MAX_VALUE_BYTES)?;
        Ok(Self::wrap(conn, true))
    }

    fn wrap(conn: Connection, writable: bool) -> Self {
        let tool = Self {
            conn: Arc::new(Mutex::new(conn)),
            writable,
            max_rows: 200,
            timeout: Duration::from_secs(5),
            tables: None,
        };
        tool.install_authorizer();
        tool
    }

    /// Most rows returned (default 200).
    pub fn max_rows(mut self, n: usize) -> Self {
        self.max_rows = n.max(1);
        self
    }

    /// Largest string or blob a statement may produce or store, in bytes (default 1 MiB). Larger values fail
    /// with "string or blob too big" instead of being allocated.
    pub fn max_value_bytes(self, bytes: usize) -> Result<Self, ToolError> {
        limit_value_bytes(&self.conn.lock().unwrap_or_else(|e| e.into_inner()), bytes)?;
        Ok(self)
    }

    /// Longest a query may take (default 5 s).
    pub fn timeout(mut self, t: Duration) -> Self {
        self.timeout = t;
        self
    }

    /// Only these tables may be read (and, if writable, changed). Anything else is refused by SQLite.
    pub fn allow_tables(mut self, tables: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.tables = Some(tables.into_iter().map(Into::into).collect());
        self.install_authorizer();
        self
    }

    fn install_authorizer(&self) {
        let allowed = self.tables.clone();
        let writable = self.writable;
        // without the authorizer ATTACH would be possible, so failing to install it must not pass silently
        self.conn
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .authorizer(Some(move |ctx: AuthContext<'_>| {
                authorize(&ctx, allowed.as_ref(), writable)
            }))
            .expect("SQLite accepts an authorizer");
    }

    /// Runs one statement. Rows come back as `{columns, rows, truncated}`; statements that change data as `{rows_affected}`.
    pub fn execute(&self, sql: &str, params: &[Value]) -> Result<Value, ToolError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| ToolError::failed("the database lock is poisoned"))?;
        let mut stmt = conn.prepare(sql).map_err(db_err)?;
        let bound: Vec<rusqlite::types::Value> =
            params.iter().map(to_sql).collect::<Result<_, _>>()?;
        if stmt.column_count() == 0 {
            if !self.writable || stmt.readonly() {
                return Err(ToolError::InvalidInput("this database is read-only".into()));
            }
            let n = stmt
                .execute(rusqlite::params_from_iter(bound.iter()))
                .map_err(db_err)?;
            return Ok(json!({"rows_affected": n}));
        }
        let columns: Vec<String> = stmt.column_names().map(|c| c.to_string()).collect();
        let mut rows = stmt
            .query(rusqlite::params_from_iter(bound.iter()))
            .map_err(db_err)?;
        let mut out = vec![];
        let mut truncated = false;
        while let Some(row) = rows.next().map_err(db_err)? {
            if out.len() >= self.max_rows {
                truncated = true;
                break;
            }
            out.push(Value::Array(
                (0..columns.len())
                    .map(|i| from_sql(row.get_ref(i).unwrap_or(ValueRef::Null)))
                    .collect(),
            ));
        }
        Ok(json!({"columns": columns, "rows": out, "truncated": truncated}))
    }

    /// Tables and their columns (restricted to the allowed tables, if set).
    pub fn describe(&self) -> Result<Value, ToolError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| ToolError::failed("the database lock is poisoned"))?;
        let names: Vec<String> = if let Some(tables) = &self.tables {
            // the catalog is closed to a restricted connection; ask for each allowed table instead
            tables.iter().cloned().collect()
        } else {
            let mut stmt = conn.prepare("SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY name").map_err(db_err)?;
            stmt.query_map([], |r| r.get::<_, String>(0))
                .map_err(db_err)?
                .filter_map(Result::ok)
                .collect()
        };
        let mut out = serde_json::Map::new();
        for n in names
            .into_iter()
            .filter(|n| self.tables.as_ref().is_none_or(|t| t.contains(n)))
        {
            // the PRAGMA form is allowed by the authorizer; the `pragma_table_info()` table function is not
            let mut stmt = conn
                .prepare(&format!("PRAGMA table_info('{}')", n.replace('\'', "''")))
                .map_err(db_err)?;
            let cols: Vec<Value> = stmt
                .query_map([], |r| {
                    Ok(json!([r.get::<_, String>(1)?, r.get::<_, String>(2)?]))
                })
                .map_err(db_err)?
                .filter_map(Result::ok)
                .collect();
            if !cols.is_empty() {
                out.insert(n, Value::Array(cols));
            }
        }
        Ok(Value::Object(out))
    }
}

fn authorize(
    ctx: &AuthContext<'_>,
    tables: Option<&BTreeSet<String>>,
    writable: bool,
) -> Authorization {
    match ctx.action {
        // files outside the database, and anything that loads code
        AuthAction::Attach { .. } | AuthAction::Detach { .. } => Authorization::Deny,
        // with an allow-list, the schema of other tables is as private as their rows
        AuthAction::Pragma {
            pragma_name,
            pragma_value,
        } if tables.is_some()
            && (pragma_name == "table_list"
                || pragma_name == "index_info"
                || pragma_value.is_none_or(|table| !tables.is_some_and(|t| t.contains(table)))) =>
        {
            Authorization::Deny
        }
        AuthAction::Pragma { pragma_name, .. }
            if !matches!(
                pragma_name,
                "table_info"
                    | "table_xinfo"
                    | "table_list"
                    | "index_list"
                    | "index_info"
                    | "foreign_key_list"
            ) =>
        {
            Authorization::Deny
        }
        AuthAction::Read { table_name, .. } => match tables {
            Some(t) if !t.contains(table_name) => Authorization::Deny,
            _ => Authorization::Allow,
        },
        AuthAction::Insert { table_name }
        | AuthAction::Delete { table_name }
        | AuthAction::Update { table_name, .. } => match tables {
            Some(t) if !t.contains(table_name) => Authorization::Deny,
            _ if writable => Authorization::Allow,
            _ => Authorization::Deny,
        },
        AuthAction::CreateTable { .. }
        | AuthAction::DropTable { .. }
        | AuthAction::AlterTable { .. }
        | AuthAction::CreateIndex { .. }
        | AuthAction::DropIndex { .. }
        | AuthAction::CreateView { .. }
        | AuthAction::DropView { .. }
            if !writable =>
        {
            Authorization::Deny
        }
        _ => Authorization::Allow,
    }
}

fn to_sql(v: &Value) -> Result<rusqlite::types::Value, ToolError> {
    use rusqlite::types::Value as S;
    Ok(match v {
        Value::Null => S::Null,
        Value::Bool(b) => S::Integer(*b as i64),
        Value::Number(n) => n
            .as_i64()
            .map(S::Integer)
            .or_else(|| n.as_f64().map(S::Real))
            .ok_or_else(|| ToolError::InvalidInput("number out of range".into()))?,
        Value::String(s) => S::Text(s.clone()),
        other => {
            return Err(ToolError::InvalidInput(format!(
                "a parameter must be a string, number, boolean or null, not {other}"
            )));
        }
    })
}

fn from_sql(v: ValueRef<'_>) -> Value {
    match v {
        ValueRef::Null => Value::Null,
        ValueRef::Integer(i) => json!(i),
        ValueRef::Real(f) => json!(f),
        ValueRef::Text(t) => Value::String(String::from_utf8_lossy(t).into_owned()),
        ValueRef::Blob(b) => Value::String(format!("[blob, {} bytes]", b.len())),
    }
}

/// `run_sql` and `describe_database` for a database. The query tool is `Sensitive` when read-only and
/// `Dangerous` when it can write.
pub fn sql_tools(db: SqlTool) -> Vec<Arc<dyn Tool>> {
    let db = Arc::new(db);
    let timeout = db.timeout;
    let writable = db.writable;
    let d = db.clone();
    let mut query = FnTool::new(
        "run_sql",
        if writable {
            "Runs one SQL statement against the database (it can change data)."
        } else {
            "Runs one read-only SQL query against the database."
        },
        move |a: QueryArgs| {
            let d = d.clone();
            async move {
                let interrupt = d
                    .conn
                    .lock()
                    .map_err(|_| ToolError::failed("the database lock is poisoned"))?
                    .get_interrupt_handle();
                let limit = d.timeout;
                let work = tokio::task::spawn_blocking(move || d.execute(&a.sql, &a.params));
                match tokio::time::timeout(limit, work).await {
                    Ok(r) => {
                        r.map_err(|e| ToolError::failed(format!("the query task failed: {e}")))?
                    }
                    Err(_) => {
                        interrupt.interrupt();
                        Err(ToolError::Timeout(limit))
                    }
                }
            }
        },
    )
    .tag("sql")
    .tag("database")
    .timeout(timeout + Duration::from_secs(1))
    .risk(if writable {
        Risk::Dangerous
    } else {
        Risk::Sensitive
    });
    if !writable {
        query = query.read_only().idempotent();
    }
    let d = db;
    let describe = FnTool::new(
        "describe_database",
        "Lists the tables and columns of the database. Call this before writing queries.",
        move |_: crate::NoArgs| {
            let d = d.clone();
            async move {
                tokio::task::spawn_blocking(move || d.describe())
                    .await
                    .map_err(|e| ToolError::failed(e.to_string()))?
            }
        },
    )
    .tag("sql")
    .read_only()
    .idempotent();
    vec![Arc::new(query), Arc::new(describe)]
}
