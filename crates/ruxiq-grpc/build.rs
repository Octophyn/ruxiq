//! Generates the gRPC messages and service stubs from `proto/ruxiq.proto`.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // a bundled protoc, so building needs no system installation
    let mut config = tonic_prost_build::Config::new();
    config.protoc_executable(protoc_bin_vendored::protoc_bin_path()?);
    tonic_prost_build::configure().compile_with_config(
        config,
        &["proto/ruxiq.proto"],
        &["proto"],
    )?;
    println!("cargo:rerun-if-changed=proto/ruxiq.proto");
    Ok(())
}
