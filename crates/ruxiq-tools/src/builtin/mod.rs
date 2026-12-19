//! Ready-made tools. Each is off by default (cargo features `fs`, `shell`, `http`)
//! and confined by construction: files to a directory, programs to an allow-list,
//! web requests to public hosts.

#[cfg(feature = "http")]
mod api;
#[cfg(feature = "code")]
mod code;
#[cfg(feature = "http")]
mod egress;
#[cfg(feature = "fs")]
mod fs;
#[cfg(feature = "http")]
mod http;
#[cfg(feature = "openapi")]
mod openapi;
#[cfg(feature = "code")]
pub mod sandbox;
#[cfg(feature = "shell")]
mod shell;
#[cfg(feature = "sql")]
mod sql;

#[cfg(feature = "http")]
pub use api::{
    BrowserTool, GraphQlTool, ParamType, RestTool, SearchHit, SearchProvider, SearchTool,
    SearxngProvider, html_to_text,
};
#[cfg(feature = "code")]
pub use code::{CodeTool, ContainerTool};
#[cfg(feature = "fs")]
pub use fs::{file_tools, read_only_file_tools};
#[cfg(feature = "http")]
pub use http::HttpGetTool;
#[cfg(feature = "openapi")]
pub use openapi::OpenApiToolset;
/// The HTTP method of a [`RestTool`], re-exported so you need not depend on `reqwest` yourself.
#[cfg(feature = "http")]
pub use reqwest::Method;
#[cfg(feature = "shell")]
pub use shell::ShellTool;
#[cfg(feature = "sql")]
pub use sql::{SqlTool, sql_tools};

/// Cuts `s` to at most `max` bytes on a character boundary.
#[allow(dead_code)]
pub(crate) fn clip(s: &str, max: usize) -> (String, bool) {
    if s.len() <= max {
        return (s.to_string(), false);
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    (s[..end].to_string(), true)
}
