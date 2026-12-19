#!/usr/bin/env bash
# Runs the tests that need a real PostgreSQL: one plain server, and one that accepts only TLS connections.
# Needs podman or docker, openssl and cargo. Extra arguments go to `cargo test` (for example `--locked`).
set -euo pipefail

engine=${CONTAINER_ENGINE:-$(command -v podman || command -v docker)}
# PostgreSQL 17 with the pgvector extension, which the vector store tests need
image=${POSTGRES_IMAGE:-docker.io/pgvector/pgvector:pg17}
plain_port=${PLAIN_PORT:-55442}
tls_port=${TLS_PORT:-55443}
name="ruxiq-test-$$"
work=$(mktemp -d)
cd "$(dirname "$0")/.."

cleanup() {
    "$engine" rm -f "$name-plain" "$name-tls" >/dev/null 2>&1 || true
    rm -rf "$work"
}
trap cleanup EXIT

# a throw-away authority and a server certificate for 127.0.0.1
openssl req -x509 -newkey rsa:2048 -nodes -days 2 -subj "/CN=ruxiq test CA" \
    -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign" \
    -keyout "$work/ca.key" -out "$work/ca.pem" 2>/dev/null
openssl req -newkey rsa:2048 -nodes -subj "/CN=127.0.0.1" \
    -keyout "$work/server.key" -out "$work/server.csr" 2>/dev/null
printf 'subjectAltName=IP:127.0.0.1,DNS:localhost\nbasicConstraints=CA:FALSE\nextendedKeyUsage=serverAuth\n' >"$work/ext.cnf"
openssl x509 -req -in "$work/server.csr" -CA "$work/ca.pem" -CAkey "$work/ca.key" -CAcreateserial \
    -days 2 -extfile "$work/ext.cnf" -out "$work/server.pem" 2>/dev/null
printf 'local all all trust\nhostssl all all all scram-sha-256\n' >"$work/pg_hba.conf"
chmod 755 "$work"
chmod 644 "$work"/server.key "$work"/server.pem "$work"/pg_hba.conf

env_args=(-e POSTGRES_USER=ruxiq -e POSTGRES_PASSWORD=pw -e POSTGRES_DB=ruxiq)
"$engine" run -d --name "$name-plain" "${env_args[@]}" -p "127.0.0.1:$plain_port:5432" "$image" >/dev/null
# the key must belong to the postgres user and be private to it, so copy it inside the container
"$engine" run -d --name "$name-tls" "${env_args[@]}" -p "127.0.0.1:$tls_port:5432" -v "$work:/certs:ro,Z" \
    --entrypoint bash "$image" -c '
        mkdir -p /tls && cp /certs/server.pem /certs/server.key /certs/pg_hba.conf /tls/ &&
        chown -R postgres /tls && chmod 600 /tls/server.key &&
        exec docker-entrypoint.sh postgres -c ssl=on -c ssl_cert_file=/tls/server.pem \
            -c ssl_key_file=/tls/server.key -c hba_file=/tls/pg_hba.conf' >/dev/null

for container in "$name-plain" "$name-tls"; do
    # over TCP, so the temporary server used during initialisation does not count as ready
    "$engine" exec "$container" sh -c \
        'for i in $(seq 1 90); do pg_isready -q -h 127.0.0.1 -U ruxiq && exit 0; sleep 1; done; exit 1' ||
        { "$engine" logs "$container"; echo "$container never became ready" >&2; exit 1; }
done

export RUXIQ_TEST_POSTGRES="postgres://ruxiq:pw@127.0.0.1:$plain_port/ruxiq"
export RUXIQ_TEST_POSTGRES_TLS="postgres://ruxiq:pw@127.0.0.1:$tls_port/ruxiq"
export RUXIQ_TEST_POSTGRES_CA="$work/ca.pem"
cargo test -p ruxiq-store-postgres "$@"
cargo test -p ruxiq-cli "$@"
