# ruxiq-store-postgres

PostgreSQL backends for Ruxiq: run store, memory store, job queue, workflow state, graph checkpoints, sessions, artifacts, cache, vectors (pgvector), full-text search, shareable between many processes and hosts.

Part of [Ruxiq](https://crates.io/crates/ruxiq). Most applications use it through the umbrella crate:
`ruxiq = { version = "0.1", features = ["store-postgres"] }`, where it is `ruxiq::store_postgres`.

- API documentation: <https://docs.rs/ruxiq-store-postgres>
- Guides and module docs: <https://github.com/Octophyn/ruxiq/tree/master/docs>

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
