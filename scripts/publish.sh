#!/usr/bin/env bash
# Publishes every crate in the workspace to crates.io, dependencies first.
#
#   scripts/publish.sh            # dry run: package and build every crate, upload nothing
#   scripts/publish.sh --execute  # really publish (needs CARGO_REGISTRY_TOKEN in the environment)
#
# `cargo publish --workspace` works out the order and waits for each crate to appear in the index before
# publishing the ones that depend on it, so an interrupted run can simply be started again: crates already
# published are reported and skipped by the `--execute` pre-check below.
set -euo pipefail
cd "$(dirname "$0")/.."

execute=false
case "${1:-}" in
    --execute) execute=true ;;
    "") ;;
    *) echo "usage: $0 [--execute]" >&2; exit 2 ;;
esac

# the publish order, for the record
order=$(cargo metadata --format-version 1 --no-deps | python3 -c '
import json, sys
m = json.load(sys.stdin)
pk = {p["name"]: p for p in m["packages"]}
deps = {n: {d["name"] for d in p["dependencies"] if d["name"] in pk and d["kind"] != "dev"} for n, p in pk.items()}
done, out = set(), []
def visit(n):
    if n in done: return
    done.add(n)
    for d in sorted(deps[n]): visit(d)
    out.append(n)
for n in sorted(pk): visit(n)
print(" ".join(out))
')
echo "publish order: $order"

if ! $execute; then
    cargo publish --workspace --locked --dry-run
    echo "dry run passed; publish with: $0 --execute"
    exit 0
fi

if [ -n "$(git status --porcelain)" ]; then
    echo "the working tree has uncommitted changes; commit or stash them first" >&2
    exit 1
fi
if [ -z "${CARGO_REGISTRY_TOKEN:-}" ]; then
    echo "set CARGO_REGISTRY_TOKEN (a crates.io API token with the publish-new and publish-update scopes)" >&2
    exit 1
fi
version=$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["packages"][0]["version"])')
if ! git tag --points-at HEAD | grep -qx "v$version"; then
    echo "HEAD is not tagged v$version; tag the release commit first" >&2
    exit 1
fi

# skip crates this version of which is already on crates.io (a re-run after an interruption)
args=()
for c in $order; do
    if curl -fsS -A "ruxiq-publish-script" "https://crates.io/api/v1/crates/$c/$version" >/dev/null 2>&1; then
        echo "$c $version is already published; skipping"
    else
        args+=(-p "$c")
    fi
done
if [ ${#args[@]} -eq 0 ]; then
    echo "everything is published"
    exit 0
fi
cargo publish --locked "${args[@]}"
