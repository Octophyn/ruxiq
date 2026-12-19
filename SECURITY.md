# Security policy

## Reporting a vulnerability

Please **do not open a public issue** for security problems.

Report them privately through GitHub: **Security → Report a vulnerability** on
[github.com/Octophyn/ruxiq](https://github.com/Octophyn/ruxiq/security/advisories/new).

Include what you found, how to reproduce it (a minimal program or request), which versions and features are affected, and
the impact you expect. You will get an acknowledgement within 3 working days and an assessment within 10. Fixes are
released as patch versions, with a GitHub security advisory and a RustSec advisory, crediting you unless you prefer
otherwise.

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | yes |

Before 1.0, only the latest minor release receives security fixes.

## Scope

In scope: the crates in this repository, the `ruxiq` CLI and the documented defaults. Examples:

- authentication or authorization bypass in `ruxiq-serve`, `ruxiq-grpc`, `ruxiq-a2a`, `ruxiq-auth`;
- cross-tenant or cross-owner access to runs, memories, jobs, sessions or cached results;
- sandbox escapes from the code and plugin sandboxes;
- tool-permission or approval bypass;
- SSRF through the HTTP tools or loaders despite the guards;
- crashes or unbounded resource use from untrusted documents, tool arguments or protocol messages.

Out of scope: prompt-injection outcomes that the documentation describes as heuristic (`ruxiq-sec` guards reduce but do
not eliminate risk), behaviour after the documented safety switches are turned off (`--no-auth`, `--yes`,
`allow_anonymous`, `--insecure-plaintext`), and vulnerabilities in model providers.

## How the project checks itself

- `cargo deny` (RustSec advisories, licences, sources) on every push and pull request.
- `unsafe` code is forbidden in every crate.
- Fuzz targets for document parsers and tool-argument validation (`fuzz/`), run in CI.
- Dependencies are updated when advisories are published; `Cargo.lock` is committed.
