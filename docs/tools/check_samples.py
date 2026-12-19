#!/usr/bin/env python3
"""Compile-checks the Rust code samples in these docs against the real crates.

    python3 docs/tools/check_samples.py            # check every sample (these docs and the repository README)
    python3 docs/tools/check_samples.py modules/agent.md   # only some files
    python3 docs/tools/check_samples.py --claims [name…]   # run the executable claims in tools/claims/ (behaviour the prose asserts)

Fenced blocks are treated by their info string:

  ```rust          a function body: wrapped in `async fn() -> Result<(), Box<dyn Error>>` and compiled.
                   Start it with the `use` lines it needs. `?` works. It is NOT run.
  ```rust,items    top-level items (structs, impls, traits, fns): compiled in a module of their own.
  ```rust,ignore   shown but not compiled (fragments, pseudo-code, signatures).
  yaml,config      a complete ruxiq configuration: loaded and validated with ruxiq-config (unknown keys, cross references ...).
  yaml,config+     a continuation of the previous `yaml,config` block of the same file (validated together with it).
  toml,config      the same for TOML.
  toml,plugin      a plugin.toml: parsed by ruxiq-plugin.
  toml,cargo       a Cargo.toml snippet: valid TOML; every ruxiq-* dependency must be a crate of this workspace and every feature it asks for must be defined.
  yaml,valid       must parse as YAML.   json,valid  must parse as JSON.
  anything else    (sh, text, proto, js, python, plain yaml/json/toml ...) is not touched.

The samples are built in a scratch crate (default /tmp/ruxiq-doccheck) that depends on every
workspace crate with its optional features switched on, sharing the workspace `target/` directory.
"""
import os
import re
import subprocess
import sys

DOCS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(DOCS)
SCRATCH = os.environ.get("DOCCHECK_DIR", "/tmp/ruxiq-doccheck")

CARGO = """[package]
name = "doccheck"
version = "0.0.0"
edition = "2024"

[dependencies]
async-trait = "0.1"
axum = "0.8"
futures-util = "0.3"
schemars = "1"
serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"
tokio = {{ version = "1", features = ["full", "test-util"] }}
tokio-stream = "0.1"
tonic = "0.14"
reqwest = "0.13.4"
tokio-tungstenite = "0.30"
jsonwebtoken = "9"
ruxiq = {{ path = "{r}/crates/ruxiq", features = ["agent", "tools", "openai", "anthropic", "gemini", "graph", "rag", "memory", "session", "serve", "config"] }}
ruxiq-a2a = {{ path = "{r}/crates/ruxiq-a2a", features = ["sqlite"] }}
ruxiq-agent = {{ path = "{r}/crates/ruxiq-agent", features = ["memory"] }}
ruxiq-auth = {{ path = "{r}/crates/ruxiq-auth" }}
ruxiq-cache = {{ path = "{r}/crates/ruxiq-cache", features = ["rag"] }}
ruxiq-config = {{ path = "{r}/crates/ruxiq-config", features = ["s3"] }}
ruxiq-eval = {{ path = "{r}/crates/ruxiq-eval" }}
ruxiq-graph = {{ path = "{r}/crates/ruxiq-graph", features = ["sqlite", "memory"] }}
ruxiq-grpc = {{ path = "{r}/crates/ruxiq-grpc", features = ["graph"] }}
ruxiq-mcp = {{ path = "{r}/crates/ruxiq-mcp", features = ["http"] }}
ruxiq-memory = {{ path = "{r}/crates/ruxiq-memory", features = ["sqlite", "agent-tool"] }}
ruxiq-models = {{ path = "{r}/crates/ruxiq-models", features = ["openai", "anthropic", "gemini"] }}
ruxiq-multi = {{ path = "{r}/crates/ruxiq-multi" }}
ruxiq-obs = {{ path = "{r}/crates/ruxiq-obs", features = ["otlp"] }}
ruxiq-plan = {{ path = "{r}/crates/ruxiq-plan" }}
ruxiq-plugin = {{ path = "{r}/crates/ruxiq-plugin" }}
ruxiq-rag = {{ path = "{r}/crates/ruxiq-rag", features = ["sqlite", "agent-tool", "qdrant", "html", "s3"] }}
ruxiq-store-postgres = {{ path = "{r}/crates/ruxiq-store-postgres", features = ["a2a", "rag"] }}
ruxiq-session = {{ path = "{r}/crates/ruxiq-session", features = ["sqlite", "object-store", "memory"] }}
ruxiq-testkit = {{ path = "{r}/crates/ruxiq-testkit", features = ["runs", "memory", "jobs", "workflow", "cache", "graph", "sessions", "a2a", "tools"] }}
ruxiq-sec = {{ path = "{r}/crates/ruxiq-sec" }}
ruxiq-serve = {{ path = "{r}/crates/ruxiq-serve", features = ["graph"] }}
ruxiq-tools = {{ path = "{r}/crates/ruxiq-tools", features = ["builtin"] }}
ruxiq-worker = {{ path = "{r}/crates/ruxiq-worker" }}
ruxiq-workflow = {{ path = "{r}/crates/ruxiq-workflow" }}

[workspace]
"""

FENCE = re.compile(r"^```([^\n]*)$")
DATA_KINDS = {"yaml,config", "yaml,config+", "toml,config", "toml,plugin", "toml,cargo", "yaml,valid", "json,valid"}


def blocks(path):
    """Yield (kind, first_line_number, text) for each checked fence in a markdown file."""
    lines = open(path).read().split("\n")
    i = 0
    while i < len(lines):
        m = FENCE.match(lines[i])
        if m:
            info = m.group(1).strip()
            start = i + 1
            j = start
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            if info in ("rust", "rust,items") or info in DATA_KINDS:
                yield info, start + 1, "\n".join(lines[start:j])
            i = j
        i += 1


DOCDATA_RS = r"""
use ruxiq_config::{Config, Format, StringSource};
use serde_json::Value;

#[tokio::main]
async fn main() {
    let manifest: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap()).unwrap();
    let mut failed = 0;
    for e in manifest {
        let (id, kind, text) = (e["id"].as_u64().unwrap(), e["kind"].as_str().unwrap(), e["text"].as_str().unwrap());
        let result: Result<(), String> = match kind {
            "yaml,config" | "toml,config" => {
                let format = if kind.starts_with("yaml") { Format::Yaml } else { Format::Toml };
                // every ${VAR} resolves, so only the structure is judged
                let src = StringSource::new(text, format).with_env(|_| Some("x".to_string()));
                Config::load(&[&src]).await.map(|_| ()).map_err(|e| e.to_string())
            }
            "toml,plugin" => {
                let dir = std::env::temp_dir().join(format!("docdata-plugin-{}-{id}", std::process::id()));
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(dir.join("plugin.toml"), text).unwrap();
                let r = ruxiq_plugin::ProcessPlugin::from_dir(&dir, Default::default()).map(|_| ()).map_err(|e| e.to_string());
                let _ = std::fs::remove_dir_all(&dir);
                r
            }
            _ => Ok(()),
        };
        if let Err(msg) = result {
            failed += 1;
            println!("FAIL {id}: {msg}");
        }
    }
    std::process::exit(if failed > 0 { 1 } else { 0 });
}
"""


def check_data(data):
    """Validates the non-Rust blocks. Returns {(rel, line, kind): [messages]}."""
    import json, tomllib
    import yaml
    bad = {}

    def fail(entry, msg):
        bad.setdefault((entry[2], entry[3], entry[1]), []).append("  " + msg)

    manifest = []
    for entry in data:
        _id, kind, rel, line, text = entry
        if kind == "error":
            fail(entry, text)
            continue
        try:
            if kind.startswith("yaml"):
                yaml.safe_load(text)
            elif kind.startswith("toml"):
                parsed = tomllib.loads(text)
                if kind == "toml,cargo":
                    for name, spec in {**parsed.get("dependencies", {}), **parsed.get("dev-dependencies", {})}.items():
                        if not name.startswith("ruxiq"):
                            continue
                        path = spec.get("path", "") if isinstance(spec, dict) else ""
                        crate = os.path.basename(path.rstrip("/")) if path else name
                        manifest_path = os.path.join(REPO, "crates", crate, "Cargo.toml")
                        if not os.path.exists(manifest_path):
                            fail(entry, f"dependency `{name}` points at crates/{crate}, which does not exist")
                            continue
                        if crate != name:
                            fail(entry, f"dependency `{name}` has the path of crate `{crate}`")
                        defined = tomllib.load(open(manifest_path, "rb")).get("features", {})
                        for f in (spec.get("features", []) if isinstance(spec, dict) else []):
                            if f not in defined:
                                fail(entry, f"`{name}` has no feature `{f}` (it has: {', '.join(sorted(defined)) or 'none'})")
            elif kind == "json,valid":
                json.loads(text)
        except Exception as e:  # noqa: BLE001
            fail(entry, f"does not parse: {e}")
            continue
        if kind in ("yaml,config", "toml,config", "toml,plugin"):
            manifest.append({"id": _id, "kind": kind, "text": text})
    if manifest:
        os.makedirs(SCRATCH + "/src/bin", exist_ok=True)
        open(SCRATCH + "/src/bin/docdata.rs", "w").write(DOCDATA_RS)
        mpath = SCRATCH + "/manifest.json"
        open(mpath, "w").write(json.dumps(manifest))
        env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(REPO, "target", "doccheck"))
        r = subprocess.run(["cargo", "run", "-q", "--manifest-path", SCRATCH + "/Cargo.toml", "--bin", "docdata", mpath], capture_output=True, text=True, env=env)
        by_id = {e[0]: e for e in data}
        seen = False
        for l in r.stdout.split("\n"):
            m = re.match(r"FAIL (\d+): (.*)", l)
            if m:
                seen = True
                fail(by_id[int(m.group(1))], m.group(2))
        if r.returncode != 0 and not seen:
            bad.setdefault(("(docdata build)", 0, ""), []).append(r.stderr[-1500:])
    return bad


def run_claims(names):
    """Runs the executable claims in tools/claims/*.rs (one test target each) against the real crates."""
    import glob, shutil
    src = sorted(glob.glob(os.path.join(DOCS, "tools", "claims", "*.rs")))
    if names:
        src = [f for f in src if os.path.basename(f)[:-3] in names]
    os.makedirs(SCRATCH + "/tests", exist_ok=True)
    for old in glob.glob(SCRATCH + "/tests/*.rs"):
        os.remove(old)
    for f in src:
        shutil.copy(f, SCRATCH + "/tests/")
    open(SCRATCH + "/Cargo.toml", "w").write(CARGO.format(r=REPO))
    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(REPO, "target", "doccheck"), RUXIQ_REPO=REPO)
    if any(os.path.basename(f) == "cli.rs" for f in src):
        # the CLI claims drive the real binary
        subprocess.run(["cargo", "build", "-q", "-p", "ruxiq-cli"], cwd=REPO, check=True)
    cmd = ["cargo", "test", "-q", "--no-fail-fast", "--manifest-path", SCRATCH + "/Cargo.toml"]
    for f in src:
        cmd += ["--test", os.path.basename(f)[:-3]]
    print(f"running claims: {', '.join(os.path.basename(f)[:-3] for f in src)}", flush=True)
    r = subprocess.run(cmd, env=env)
    sys.exit(r.returncode)


def main():
    if sys.argv[1:2] == ["--claims"]:
        run_claims(sys.argv[2:])
    wanted = [os.path.normpath(os.path.join(DOCS, a)) for a in sys.argv[1:]]
    candidates = [os.path.join(REPO, "README.md")]
    for d, _, fs in os.walk(DOCS):
        candidates += [os.path.join(d, f) for f in sorted(fs) if f.endswith(".md")]
    files = [p for p in candidates if not wanted or p in wanted]
    if wanted and not files:
        sys.exit("no such documentation file")
    files.sort()

    out = ["#![allow(unused, dead_code, clippy::all)]"]
    index = []  # (start_line_in_lib, end_line_in_lib, doc_file, doc_line)
    n = 0
    data = []  # (id, kind, rel, line, text)
    for p in files:
        previous_config = None
        for kind, line, text in blocks(p):
            if kind in DATA_KINDS:
                rel = os.path.relpath(p, DOCS)
                if kind.endswith("config+"):
                    if previous_config is None:
                        data.append((len(data), "error", rel, line, "`config+` block with no `config` block before it"))
                        continue
                    previous_config = previous_config + "\n" + text
                    data[-1] = (data[-1][0], data[-1][1], data[-1][2], data[-1][3], previous_config)
                    continue
                data.append((len(data), kind, rel, line, text))
                previous_config = text if kind.endswith(",config") else None
                continue
            n += 1
            rel = os.path.relpath(p, DOCS)
            start = len(out) + 1
            if kind == "rust,items":
                out.append(f"mod b{n} {{ // {rel}:{line}")
                out.extend(text.split("\n"))
                out.append("}")
            else:
                out.append(f"mod b{n} {{ // {rel}:{line}")
                out.append("pub async fn run() -> Result<(), Box<dyn std::error::Error>> {")
                out.extend(text.split("\n"))
                out.append("#[allow(unreachable_code)] Ok(()) }")
                out.append("}")
            index.append((start, len(out), rel, line, kind))
    os.makedirs(SCRATCH + "/src", exist_ok=True)
    open(SCRATCH + "/Cargo.toml", "w").write(CARGO.format(r=REPO))
    open(SCRATCH + "/src/lib.rs", "w").write("\n".join(out) + "\n")
    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(REPO, "target", "doccheck"))
    print(f"checking {n} samples and {len(data)} data blocks from {len(files)} files …", flush=True)
    r = subprocess.run(["cargo", "check", "--message-format=short", "--manifest-path", SCRATCH + "/Cargo.toml"], capture_output=True, text=True, env=env)
    bad = {}
    for l in r.stderr.split("\n"):
        m = re.match(r"src/lib\.rs:(\d+):(\d+): (error.*)", l)
        if m:
            ln = int(m.group(1))
            for (a, b, rel, line, kind) in index:
                if a <= ln <= b:
                    bad.setdefault((rel, line, kind), []).append(f"  {m.group(3)}  (sample line {ln - a})")
                    break
            else:
                bad.setdefault(("?", 0, ""), []).append(l)
        elif l.startswith("error") and "could not compile" not in l and "aborting" not in l:
            bad.setdefault(("(build)", 0, ""), []).append("  " + l)
    if not bad and r.returncode != 0:
        print(r.stderr[-3000:])
        sys.exit(1)
    data_bad = check_data(data)
    n_data = len(data)
    for k, v in data_bad.items():
        bad.setdefault(k, []).extend(v)
    for (rel, line, kind), msgs in sorted(bad.items()):
        print(f"{rel}:{line} [{kind}]")
        for m in msgs[:6]:
            print(m)
    if bad:
        print(f"\n{len(bad)} sample(s) fail")
        sys.exit(1)
    print(f"all samples compile; {n_data} configuration/data blocks valid")


main()
