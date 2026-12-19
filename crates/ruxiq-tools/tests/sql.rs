#![cfg(feature = "sql")]

use std::time::Duration;

use ruxiq_tools::builtin::{SqlTool, sql_tools};
use ruxiq_tools::{Risk, ToolContext, ToolError, ToolRegistry};
use serde_json::{Value, json};

fn seeded(path: &std::path::Path) {
    let c = rusqlite::Connection::open(path).unwrap();
    c.execute_batch(
        "CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
         INSERT INTO people (name, age) VALUES ('Ada', 36), ('Alan', 41), ('Grace', 45);
         CREATE TABLE secrets (id INTEGER PRIMARY KEY, token TEXT);
         INSERT INTO secrets (token) VALUES ('hunter2');",
    )
    .unwrap();
}

fn registry(tool: SqlTool) -> ToolRegistry {
    let r = ToolRegistry::new();
    r.register_all(sql_tools(tool)).unwrap();
    r
}

async fn sql(r: &ToolRegistry, q: &str, params: Value) -> Result<Value, ToolError> {
    r.execute(
        "run_sql",
        json!({"sql": q, "params": params}),
        &ToolContext::default(),
    )
    .await
    .map(|o| serde_json::from_str(&o.text).unwrap())
}

fn db_path(tag: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("ruxiq_sql_{tag}_{}.db", std::process::id()));
    let _ = std::fs::remove_file(&p);
    seeded(&p);
    p
}

#[tokio::test]
async fn read_only_databases_answer_queries_with_bound_parameters() {
    let path = db_path("ro");
    let r = registry(SqlTool::open(&path, false).unwrap());
    let out = sql(
        &r,
        "SELECT name, age FROM people WHERE age > ? ORDER BY age",
        json!([40]),
    )
    .await
    .unwrap();
    assert_eq!(out["columns"], json!(["name", "age"]));
    assert_eq!(out["rows"], json!([["Alan", 41], ["Grace", 45]]));
    assert_eq!(out["truncated"], false);
    // a hostile value is just a value
    let out = sql(
        &r,
        "SELECT count(*) FROM people WHERE name = ?",
        json!(["x' OR '1'='1"]),
    )
    .await
    .unwrap();
    assert_eq!(out["rows"], json!([[0]]));
    assert_eq!(r.spec("run_sql").unwrap().risk, Risk::Sensitive);
    assert!(r.spec("run_sql").unwrap().read_only);
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn read_only_means_read_only_whatever_the_sql_says() {
    let path = db_path("ro2");
    let r = registry(SqlTool::open(&path, false).unwrap());
    for q in [
        "DELETE FROM people",
        "DROP TABLE people",
        "INSERT INTO people (name) VALUES ('x')",
        "UPDATE people SET age = 0",
        "CREATE TABLE t (x)",
    ] {
        assert!(sql(&r, q, json!([])).await.is_err(), "{q} must fail");
    }
    let out = sql(&r, "SELECT count(*) FROM people", json!([]))
        .await
        .unwrap();
    assert_eq!(out["rows"], json!([[3]]));
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn files_and_extensions_are_out_of_reach() {
    let path = db_path("attach");
    let other = db_path("attach_other");
    let r = registry(SqlTool::open(&path, true).unwrap());
    for q in [
        format!("ATTACH DATABASE '{}' AS other", other.display()),
        "ATTACH DATABASE ':memory:' AS m".to_string(),
        "DETACH DATABASE main".to_string(),
        "PRAGMA journal_mode = DELETE".to_string(),
        "PRAGMA writable_schema = 1".to_string(),
    ] {
        assert!(sql(&r, &q, json!([])).await.is_err(), "{q} must be refused");
    }
    assert!(
        sql(&r, "SELECT load_extension('x')", json!([]))
            .await
            .is_err()
    );
    // two statements in one call are refused, so a trailing payload cannot ride along
    assert!(
        sql(&r, "SELECT 1; DROP TABLE people", json!([]))
            .await
            .is_err()
    );
    assert_eq!(
        sql(&r, "SELECT count(*) FROM people", json!([]))
            .await
            .unwrap()["rows"],
        json!([[3]])
    );
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&other);
}

#[tokio::test]
async fn writable_databases_can_change_data_and_say_how_much() {
    let path = db_path("rw");
    let r = registry(SqlTool::open(&path, true).unwrap());
    assert_eq!(r.spec("run_sql").unwrap().risk, Risk::Dangerous);
    let out = sql(
        &r,
        "UPDATE people SET age = age + 1 WHERE age > ?",
        json!([40]),
    )
    .await
    .unwrap();
    assert_eq!(out["rows_affected"], 2);
    assert_eq!(
        sql(&r, "SELECT age FROM people WHERE name = 'Grace'", json!([]))
            .await
            .unwrap()["rows"],
        json!([[46]])
    );
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn a_table_allow_list_hides_everything_else() {
    let path = db_path("allow");
    let r = registry(
        SqlTool::open(&path, false)
            .unwrap()
            .allow_tables(["people"]),
    );
    assert!(sql(&r, "SELECT name FROM people", json!([])).await.is_ok());
    let err = sql(&r, "SELECT token FROM secrets", json!([]))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("SQL error"), "{err}");
    assert!(
        sql(&r, "SELECT * FROM people, secrets", json!([]))
            .await
            .is_err(),
        "joins cannot sneak a table in"
    );
    assert!(
        sql(
            &r,
            "SELECT name FROM people WHERE id IN (SELECT id FROM secrets)",
            json!([])
        )
        .await
        .is_err(),
        "nor subqueries"
    );
    for leak in [
        "SELECT name, sql FROM sqlite_master",
        "SELECT name FROM sqlite_schema",
        "PRAGMA table_list",
        "PRAGMA table_info('secrets')",
        "SELECT * FROM pragma_table_info('secrets')",
    ] {
        assert!(
            sql(&r, leak, json!([])).await.is_err(),
            "the schema of other tables is private too: {leak}"
        );
    }
    assert!(
        sql(&r, "PRAGMA table_info('people')", json!([]))
            .await
            .is_ok()
    );
    let schema = r
        .execute("describe_database", json!({}), &ToolContext::default())
        .await
        .unwrap();
    let v: Value = serde_json::from_str(&schema.text).unwrap();
    assert!(
        v.get("people").is_some() && v.get("secrets").is_none(),
        "{v}"
    );
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn results_are_capped_and_blobs_summarised() {
    let tool = SqlTool::in_memory().unwrap().max_rows(3);
    let r = registry(tool);
    sql(&r, "CREATE TABLE n (v INTEGER, b BLOB)", json!([]))
        .await
        .unwrap();
    for i in 0..10 {
        sql(&r, "INSERT INTO n VALUES (?, x'0102')", json!([i]))
            .await
            .unwrap();
    }
    let out = sql(&r, "SELECT v, b FROM n ORDER BY v", json!([]))
        .await
        .unwrap();
    assert_eq!(out["rows"].as_array().unwrap().len(), 3);
    assert_eq!(out["truncated"], true);
    assert_eq!(out["rows"][0][1], "[blob, 2 bytes]");
}

#[tokio::test]
async fn sql_mistakes_come_back_as_input_errors_the_model_can_fix() {
    let r = registry(SqlTool::in_memory().unwrap());
    let err = sql(&r, "SELEC 1", json!([])).await.unwrap_err();
    assert!(matches!(err, ToolError::InvalidInput(m) if m.contains("SQL error")));
    assert!(matches!(
        sql(&r, "SELECT ?", json!([{"a": 1}])).await,
        Err(ToolError::InvalidInput(_))
    ));
}

#[tokio::test(flavor = "multi_thread")]
async fn runaway_queries_are_interrupted() {
    let r = registry(
        SqlTool::in_memory()
            .unwrap()
            .timeout(Duration::from_millis(300)),
    );
    let started = std::time::Instant::now();
    let err = sql(
        &r,
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c",
        json!([]),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, ToolError::Timeout(_)), "{err:?}");
    assert!(started.elapsed() < Duration::from_secs(5));
    // the database still works afterwards
    assert_eq!(
        sql(&r, "SELECT 1", json!([])).await.unwrap()["rows"],
        json!([[1]])
    );
}

#[tokio::test]
async fn one_expression_cannot_allocate_a_huge_value() {
    let path = db_path("huge");
    let r = registry(SqlTool::open(&path, false).unwrap());
    for q in [
        "SELECT length(printf('%.*c', 300000000, 'x'))",
        "SELECT length(zeroblob(300000000))",
        "SELECT length(replace(printf('%.*c', 900000, 'x'), 'x', 'xxxxxxxxxx'))",
    ] {
        let err = sql(&r, q, json!([])).await.unwrap_err();
        assert!(
            matches!(&err, ToolError::InvalidInput(m) if m.contains("too big")),
            "`{q}`: {err:?}"
        );
    }
    assert_eq!(
        sql(&r, "SELECT length(printf('%.*c', 1000, 'x'))", json!([]))
            .await
            .unwrap()["rows"],
        json!([[1000]])
    );
    // the cap can be raised for databases that store large values
    let roomy = registry(
        SqlTool::in_memory()
            .unwrap()
            .max_value_bytes(4 << 20)
            .unwrap(),
    );
    assert_eq!(
        sql(&roomy, "SELECT length(zeroblob(3000000))", json!([]))
            .await
            .unwrap()["rows"],
        json!([[3000000]])
    );
    let _ = std::fs::remove_file(path);
}
