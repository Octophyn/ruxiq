# syntax=docker/dockerfile:1
#
# The `ruxiq` command line in a minimal, hardened image, for `ruxiq serve` and `ruxiq worker`.
#
#   docker build -t ruxiq .
#   docker run --rm -p 8443:8443 --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
#     -v "$PWD/ruxiq.yaml:/etc/ruxiq/ruxiq.yaml:ro" -v "$PWD/tls:/etc/ruxiq/tls:ro" -v ruxiq-data:/var/lib/ruxiq \
#     -e RUXIQ_API_KEY -e ANTHROPIC_API_KEY ruxiq
#
# - The runtime image is distroless: no shell, no package manager, only the binary, glibc and CA certificates.
# - It runs as an unprivileged user (uid 65532) and needs no writable root filesystem: configuration is mounted
#   read-only at /etc/ruxiq, state the configuration keeps in local files goes to the /var/lib/ruxiq volume, and
#   /tmp is the only scratch space. With `store.postgres` no volume is needed.
# - It serves HTTPS on 8443 with the certificate and key mounted at /etc/ruxiq/tls. Behind a load balancer or a
#   service mesh that terminates TLS, run `serve --addr 0.0.0.0:8080 --insecure-plaintext` instead.
# - Secrets (API keys, the database URL) come from environment variables filled by your secret manager, never from
#   the image or the configuration file.
# - Sandboxed code execution and process plugins need bubblewrap, which this image does not contain; leave those
#   features out of configurations run here, or build an image of your own on a distribution that has it.

ARG RUST_VERSION=1.90

FROM docker.io/library/rust:${RUST_VERSION}-bookworm AS build
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked -p ruxiq-cli \
    && install -D -m 0755 target/release/ruxiq /out/ruxiq \
    && install -d -m 0750 /out/data

FROM gcr.io/distroless/cc-debian12:nonroot
COPY --from=build /out/ruxiq /usr/local/bin/ruxiq
COPY --from=build --chown=65532:65532 /out/data /var/lib/ruxiq
WORKDIR /var/lib/ruxiq
ENV RUXIQ_CONFIG=/etc/ruxiq/ruxiq.yaml \
    RUXIQ_LOG_FORMAT=json
USER 65532:65532
VOLUME ["/var/lib/ruxiq"]
EXPOSE 8443
ENTRYPOINT ["/usr/local/bin/ruxiq"]
CMD ["serve", "--addr", "0.0.0.0:8443", "--tls-cert", "/etc/ruxiq/tls/tls.crt", "--tls-key", "/etc/ruxiq/tls/tls.key"]
