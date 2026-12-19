#!/usr/bin/env bash
# Runs every example of the `ruxiq` crate with the features it declares. They need no model service or API key
# (scripted models and local test servers stand in), and each checks its own results, so a failure is a bug.
# The graph examples run as tests of `ruxiq-graph`; the HTTP provider example of `ruxiq-models` is checked by its
# conformance test. Extra arguments go to cargo, e.g. `scripts/run-examples.sh --locked`.
set -euo pipefail
cd "$(dirname "$0")/.."

examples=$(cargo metadata --format-version 1 --no-deps "$@" | python3 -c '
import json, sys
meta = json.load(sys.stdin)
pkg = next(p for p in meta["packages"] if p["name"] == "ruxiq")
for t in pkg["targets"]:
    if "example" in t["kind"]:
        print(t["name"], ",".join(t.get("required-features", [])))
')

failed=()
while read -r name features; do
    echo "=== example $name (features: ${features:-none})"
    if ! cargo run -q -p ruxiq --example "$name" --features "$features" "$@"; then
        failed+=("$name")
    fi
done <<< "$examples"

if [ ${#failed[@]} -gt 0 ]; then
    echo "failed examples: ${failed[*]}" >&2
    exit 1
fi
echo "all examples passed"
