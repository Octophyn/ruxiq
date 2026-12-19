#![cfg(feature = "tls")]

use std::sync::Arc;
use std::time::Duration;

use ruxiq_agent::Agent;
use ruxiq_serve::{ApiKeys, Server, TlsConfig};
use ruxiq_testkit::pki::TestPki;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::Principal;
use serde_json::json;

const KEY: &str = "k-alice";

fn server() -> Server {
    let auth = Arc::new(ApiKeys::new().key(KEY, Principal::superuser().subject("alice")));
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("hi over tls"); 4]));
    Server::new(auth).agent("a", Arc::new(Agent::builder(llm).build().unwrap()))
}

async fn start(tls: TlsConfig) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tls.validate().unwrap();
    tokio::spawn(async move { server().serve_tls(listener, &tls).await.unwrap() });
    format!("https://localhost:{port}")
}

fn client(pki: &TestPki) -> reqwest::ClientBuilder {
    reqwest::Client::builder()
        .tls_certs_only([reqwest::Certificate::from_pem(pki.ca_pem().as_bytes()).unwrap()])
        .timeout(Duration::from_secs(5))
}

#[tokio::test]
async fn serves_runs_over_https() {
    let dir = tempfile::tempdir().unwrap();
    let pki = TestPki::new(dir.path());
    let cert = pki.server("server", &["localhost"]);
    let base = start(TlsConfig::from_pem_files(&cert.cert, &cert.key)).await;

    let c = client(&pki).build().unwrap();
    let res = c
        .post(format!("{base}/v1/agents/a/run"))
        .bearer_auth(KEY)
        .json(&json!({"input": "hello"}))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), 200);
    let body: serde_json::Value = res.json().await.unwrap();
    assert_eq!(body["output"], "hi over tls");

    // HTTP/2 is negotiated through ALPN
    let res = c.get(format!("{base}/healthz")).send().await.unwrap();
    assert_eq!(res.version(), reqwest::Version::HTTP_2);
}

#[tokio::test]
async fn untrusted_clients_and_plaintext_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let pki = TestPki::new(dir.path());
    let cert = pki.server("server", &["localhost"]);
    let base = start(TlsConfig::from_pem_files(&cert.cert, &cert.key)).await;

    // a client that does not trust the CA
    let other_dir = tempfile::tempdir().unwrap();
    let other = TestPki::new(other_dir.path());
    assert!(
        client(&other)
            .build()
            .unwrap()
            .get(format!("{base}/healthz"))
            .send()
            .await
            .is_err()
    );
    // plaintext HTTP to the TLS port
    let plain = base.replace("https://", "http://");
    assert!(reqwest::get(format!("{plain}/healthz")).await.is_err());
}

#[tokio::test]
async fn mutual_tls_requires_a_client_certificate() {
    let dir = tempfile::tempdir().unwrap();
    let pki = TestPki::new(dir.path());
    let cert = pki.server("server", &["localhost"]);
    let base =
        start(TlsConfig::from_pem_files(&cert.cert, &cert.key).client_ca(pki.ca_file())).await;

    // no client certificate: the handshake fails
    assert!(
        client(&pki)
            .build()
            .unwrap()
            .get(format!("{base}/healthz"))
            .send()
            .await
            .is_err()
    );

    // a certificate from another CA: refused
    let other_dir = tempfile::tempdir().unwrap();
    let other = TestPki::new(other_dir.path()).client("mallory");
    let id = reqwest::Identity::from_pem(format!("{}{}", other.cert_pem, other.key_pem).as_bytes())
        .unwrap();
    assert!(
        client(&pki)
            .identity(id)
            .build()
            .unwrap()
            .get(format!("{base}/healthz"))
            .send()
            .await
            .is_err()
    );

    // a certificate from the trusted CA: accepted
    let alice = pki.client("alice");
    let id = reqwest::Identity::from_pem(format!("{}{}", alice.cert_pem, alice.key_pem).as_bytes())
        .unwrap();
    let res = client(&pki)
        .identity(id)
        .build()
        .unwrap()
        .get(format!("{base}/healthz"))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), 200);
}

#[tokio::test]
async fn reloads_a_rotated_certificate() {
    let dir = tempfile::tempdir().unwrap();
    let pki = TestPki::new(dir.path());
    let cert = pki.server("server", &["localhost"]);
    let tls = TlsConfig::from_pem_files(&cert.cert, &cert.key)
        .reload_interval(Some(Duration::from_millis(100)));
    let base = start(tls).await;
    let c = || client(&pki).build().unwrap();
    assert_eq!(
        c().get(format!("{base}/healthz"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );

    // rotate to a certificate from a new CA, written over the same files
    let new_dir = tempfile::tempdir().unwrap();
    let new_pki = TestPki::new(new_dir.path());
    let new = new_pki.server("server", &["localhost"]);
    // make sure the modification time moves even on coarse filesystems
    tokio::time::sleep(Duration::from_millis(20)).await;
    std::fs::write(&cert.cert, &new.cert_pem).unwrap();
    std::fs::write(&cert.key, &new.key_pem).unwrap();

    let mut switched = false;
    for _ in 0..50 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if client(&new_pki)
            .build()
            .unwrap()
            .get(format!("{base}/healthz"))
            .send()
            .await
            .is_ok()
        {
            switched = true;
            break;
        }
    }
    assert!(
        switched,
        "the server never picked up the rotated certificate"
    );
    assert!(c().get(format!("{base}/healthz")).send().await.is_err());
}

#[tokio::test]
async fn bad_files_fail_at_startup() {
    let dir = tempfile::tempdir().unwrap();
    let pki = TestPki::new(dir.path());
    let cert = pki.server("server", &["localhost"]);
    let missing = TlsConfig::from_pem_files(dir.path().join("nope.crt"), &cert.key);
    assert!(
        missing
            .validate()
            .unwrap_err()
            .to_string()
            .contains("nope.crt")
    );
    // a certificate where the key should be
    let swapped = TlsConfig::from_pem_files(&cert.cert, &cert.cert);
    assert!(swapped.validate().is_err());
    // the key does not match the certificate
    let other = pki.server("other", &["localhost"]);
    assert!(
        TlsConfig::from_pem_files(&cert.cert, &other.key)
            .validate()
            .is_err()
    );
}

#[tokio::test]
async fn a_stalled_handshake_does_not_block_others() {
    let dir = tempfile::tempdir().unwrap();
    let pki = TestPki::new(dir.path());
    let cert = pki.server("server", &["localhost"]);
    let base = start(TlsConfig::from_pem_files(&cert.cert, &cert.key)).await;
    let port: u16 = base.rsplit(':').next().unwrap().parse().unwrap();

    // open connections that never send a ClientHello
    let mut idle = vec![];
    for _ in 0..8 {
        idle.push(
            tokio::net::TcpStream::connect(("127.0.0.1", port))
                .await
                .unwrap(),
        );
    }
    let res = client(&pki)
        .build()
        .unwrap()
        .get(format!("{base}/healthz"))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), 200);
    drop(idle);
}
