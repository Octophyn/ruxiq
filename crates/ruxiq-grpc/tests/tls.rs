#![cfg(feature = "tls")]

use std::sync::Arc;

use ruxiq_agent::Agent;
use ruxiq_grpc::GrpcServer;
use ruxiq_grpc::pb::RunRequest;
use ruxiq_grpc::pb::agent_service_client::AgentServiceClient;
use ruxiq_serve::{ApiKeys, TlsConfig};
use ruxiq_testkit::pki::TestPki;
use ruxiq_testkit::{Reply, ScriptedLlm};
use ruxiq_tools::Principal;
use tonic::Request;
use tonic::transport::{Certificate, Channel, ClientTlsConfig, Identity};

const KEY: &str = "k-alice";

async fn start(tls: TlsConfig) -> u16 {
    let auth = Arc::new(ApiKeys::new().key(KEY, Principal::superuser().subject("alice")));
    let llm = Arc::new(ScriptedLlm::new(vec![Reply::text("secure hello"); 4]));
    let server = GrpcServer::new(auth).agent("bot", Arc::new(Agent::builder(llm).build().unwrap()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        server
            .serve_tls_with_shutdown(listener, &tls, std::future::pending())
            .await
            .unwrap()
    });
    port
}

async fn run(port: u16, tls: ClientTlsConfig) -> Result<String, String> {
    let channel = Channel::from_shared(format!("https://localhost:{port}"))
        .unwrap()
        .tls_config(tls)
        .map_err(|e| e.to_string())?
        .connect()
        .await
        .map_err(|e| e.to_string())?;
    let mut req = Request::new(RunRequest {
        agent: "bot".into(),
        input: "hi".into(),
        metadata: Default::default(),
    });
    req.metadata_mut()
        .insert("authorization", format!("Bearer {KEY}").parse().unwrap());
    AgentServiceClient::new(channel)
        .run(req)
        .await
        .map(|r| r.into_inner().output.unwrap_or_default())
        .map_err(|e| e.to_string())
}

fn trusting(pki: &TestPki) -> ClientTlsConfig {
    ClientTlsConfig::new()
        .domain_name("localhost")
        .ca_certificate(Certificate::from_pem(pki.ca_pem()))
}

#[tokio::test]
async fn runs_over_tls() {
    let dir = tempfile::tempdir().unwrap();
    let pki = TestPki::new(dir.path());
    let cert = pki.server("server", &["localhost"]);
    let port = start(TlsConfig::from_pem_files(&cert.cert, &cert.key)).await;
    assert_eq!(run(port, trusting(&pki)).await.unwrap(), "secure hello");

    let other_dir = tempfile::tempdir().unwrap();
    let other = TestPki::new(other_dir.path());
    assert!(run(port, trusting(&other)).await.is_err());
}

#[tokio::test]
async fn mutual_tls() {
    let dir = tempfile::tempdir().unwrap();
    let pki = TestPki::new(dir.path());
    let cert = pki.server("server", &["localhost"]);
    let port =
        start(TlsConfig::from_pem_files(&cert.cert, &cert.key).client_ca(pki.ca_file())).await;

    assert!(
        run(port, trusting(&pki)).await.is_err(),
        "no client certificate"
    );
    let alice = pki.client("alice");
    let tls = trusting(&pki).identity(Identity::from_pem(&alice.cert_pem, &alice.key_pem));
    assert_eq!(run(port, tls).await.unwrap(), "secure hello");
}
