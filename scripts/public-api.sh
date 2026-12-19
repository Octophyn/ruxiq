#!/usr/bin/env bash
# Compares each library crate's public API (all features on) with its snapshot in `api/<crate>.txt`.
#
#   scripts/public-api.sh           # fail if any public API differs from its snapshot
#   scripts/public-api.sh --update  # rewrite the snapshots (review the diff, then commit it)
#
# Needs `cargo-public-api` and the nightly toolchain it reads rustdoc JSON with (see PUBLIC_API_TOOLCHAIN).
# A change to a snapshot is a change to the public API: until 1.0 it belongs in a minor release
# (0.y.0) unless it only adds items, and it goes in CHANGELOG.md either way.
set -euo pipefail
cd "$(dirname "$0")/.."

toolchain=${PUBLIC_API_TOOLCHAIN:-nightly}
# nightly builds go to their own directory, so they do not evict the stable build cache
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-target/public-api}
update=false
case "${1:-}" in
    --update) update=true ;;
    "") ;;
    *) echo "usage: $0 [--update]" >&2; exit 2 ;;
esac

mkdir -p api
crates=$(cargo metadata --format-version 1 --no-deps | python3 -c '
import json, sys
for p in json.load(sys.stdin)["packages"]:
    if any("lib" in t["kind"] or "proc-macro" in t["kind"] for t in p["targets"]):
        print(p["name"])
' | sort)

failed=()
for c in $crates; do
    out=$(cargo +"$toolchain" public-api --package "$c" --all-features --simplified --color never 2>/dev/null) || {
        echo "could not read the public API of $c (run: cargo +$toolchain public-api -p $c --all-features)" >&2
        exit 1
    }
    if $update; then
        printf '%s\n' "$out" >"api/$c.txt"
    elif ! diff -u "api/$c.txt" <(printf '%s\n' "$out") >"/tmp/public-api-$c.diff" 2>&1; then
        echo "== $c: public API changed"
        cat "/tmp/public-api-$c.diff"
        failed+=("$c")
    fi
done

if $update; then
    echo "snapshots written to api/"
elif [ ${#failed[@]} -gt 0 ]; then
    echo "public API differs from api/ for: ${failed[*]}" >&2
    echo "if the change is intended, run $0 --update and commit the snapshots with a CHANGELOG entry" >&2
    exit 1
else
    echo "public API matches the snapshots"
fi
