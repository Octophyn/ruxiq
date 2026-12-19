//! TLS against a real server that only accepts encrypted connections. Needs:
//! `RUXIQ_TEST_POSTGRES_TLS=postgres://user:pw@127.0.0.1:port/db` and `RUXIQ_TEST_POSTGRES_CA=/path/ca.pem`
//! (the authority that signed the server's certificate, which must name 127.0.0.1).

use std::time::Duration;

use ruxiq_agent::RunStore;
use ruxiq_store_postgres::PostgresStore;

#[tokio::test]
async fn tls_is_used_and_the_certificate_is_checked() {
    let (Ok(url), Ok(ca)) = (
        std::env::var("RUXIQ_TEST_POSTGRES_TLS"),
        std::env::var("RUXIQ_TEST_POSTGRES_CA"),
    ) else {
        eprintln!("skipped: set RUXIQ_TEST_POSTGRES_TLS and RUXIQ_TEST_POSTGRES_CA to run");
        return;
    };
    let pem = std::fs::read(&ca).unwrap();
    let quick = |u: &str| PostgresStore::builder(u).timeout(Duration::from_secs(5));

    // with the authority, every sslmode that allows TLS works
    for mode in ["prefer", "require", "verify-full"] {
        let store = quick(&format!("{url}?sslmode={mode}"))
            .root_certificates(pem.clone())
            .schema("tls_test")
            .connect()
            .await
            .unwrap_or_else(|e| panic!("{mode}: {e}"));
        assert!(store.load("nothing").await.unwrap().is_none());
    }
    // the authority can come from the URL
    quick(&format!("{url}?sslmode=verify-full&sslrootcert={ca}"))
        .connect()
        .await
        .unwrap();
    // an unknown authority is refused
    let Err(refused) = quick(&format!("{url}?sslmode=require")).connect().await else {
        panic!("a certificate from an unknown authority was accepted");
    };
    assert!(
        refused.to_string().contains("certificate"),
        "unhelpful error: {refused}"
    );
    // so is a host name the certificate does not name
    let renamed = url.replace("127.0.0.1", "localhost.localdomain");
    assert!(
        quick(&format!("{renamed}?sslmode=require"))
            .root_certificates(pem.clone())
            .connect()
            .await
            .is_err()
    );
    // and the server really does insist on TLS, so the successes above were encrypted
    assert!(
        quick(&format!("{url}?sslmode=disable"))
            .connect()
            .await
            .is_err()
    );
}

#[tokio::test]
async fn an_unreachable_database_fails_within_the_timeout() {
    // a listener that accepts and then says nothing
    let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!(
        "postgres://u:p@{}/db?sslmode=disable",
        silent.local_addr().unwrap()
    );
    let started = std::time::Instant::now();
    let result = PostgresStore::builder(url)
        .timeout(Duration::from_millis(500))
        .connect()
        .await;
    assert!(result.is_err());
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
}
