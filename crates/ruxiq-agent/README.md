# ruxiq-agent

The Ruxiq agent runtime: a tool-calling loop over serializable run state, with approvals, guards, limits and recovery.

Part of [Ruxiq](https://crates.io/crates/ruxiq). Most applications use it through the umbrella crate:
`ruxiq = { version = "0.1", features = ["agent"] }`, where it is `ruxiq::agent`.

- API documentation: <https://docs.rs/ruxiq-agent>
- Guides and module docs: <https://github.com/Octophyn/ruxiq/tree/master/docs>

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
