//! The custom-provider example passes the same conformance suite as the built-in providers.
#![cfg(feature = "http")]

#[path = "../examples/custom_provider.rs"]
mod example;

#[tokio::test]
async fn the_custom_provider_example_conforms() {
    let server = ruxiq_testkit::ModelServer::start().unwrap();
    let gateway = example::Gateway::new(&server.base_url(), "test-key", "gateway-1").unwrap();
    // the model server answers by rule (so it is deterministic) and has no JSON mode
    ruxiq_testkit::conformance::llm(
        &gateway,
        ruxiq_testkit::conformance::LlmCapabilities::all()
            .json(false)
            .deterministic(true)
            .time_limit(std::time::Duration::from_secs(10)),
    )
    .await;
}
