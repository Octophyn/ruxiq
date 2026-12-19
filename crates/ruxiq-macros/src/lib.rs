//! Procedural macros for Ruxiq. Use them through the crates that re-export them: `#[tool]` and
//! `#[derive(ToolArgs)]` from `ruxiq-tools`, `#[derive(GraphState)]` from `ruxiq-graph`, or all three from the
//! `ruxiq` umbrella crate and its prelude. The generated code refers to those crates, not to this one.
#![warn(missing_docs)]

use proc_macro::TokenStream;
use proc_macro_crate::{FoundCrate, crate_name};
use proc_macro2::{Span, TokenStream as Tokens};
use quote::quote;
use syn::{DeriveInput, Error, Ident, ItemFn, Path, parse_macro_input};

mod args;
mod graph;
mod tool;

/// Implements `GraphState` for a struct and generates its update type, `<Name>Update`.
///
/// Every field may say how updates are combined with the current value:
///
/// | Attribute | Effect |
/// |---|---|
/// | none, `#[reducer(replace)]` | the update replaces the value; two nodes writing it in one step is an error |
/// | `#[reducer(append)]` | adds to the end (`Vec`, `VecDeque`, `String`) |
/// | `#[reducer(merge)]` | adds or replaces entries (maps, sets, JSON objects, `Option`) |
/// | `#[reducer(add)]` | `+=` |
/// | `#[reducer(with = path)]` | calls `fn(&mut T, T)` |
/// | `#[reducer(with = path, update = U)]` | calls `fn(&mut T, U)` |
///
/// `#[graph(messages)]` on one `Vec<Message>` field (with `#[reducer(append)]`) also implements `HasMessages`, so the
/// built-in agent, model and tool nodes work on the state. `#[graph(crate = "path")]` on the struct sets the path of
/// the `ruxiq-graph` crate when it cannot be found by itself. `#[serde(rename)]` and `#[serde(rename_all)]` apply to
/// the update type too.
#[proc_macro_derive(GraphState, attributes(reducer, graph))]
pub fn derive_graph_state(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    graph::expand(input)
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

/// Turns an `async fn` into a tool: keeps the function and adds `<name>_tool()`, which returns a `FnTool`.
///
/// ```ignore
/// use ruxiq_tools::{tool, ToolError};
///
/// /// Current weather for a city.
/// ///
/// /// # Arguments
/// /// * `city` - City name, e.g. "Oslo".
/// /// * `unit` - "c" or "f".
/// #[tool(read_only, idempotent)]
/// async fn weather(city: String, #[arg(default = "c")] unit: String) -> Result<String, ToolError> {
///     Ok(format!("7°{unit} in {city}"))
/// }
///
/// let tool = weather_tool().timeout(std::time::Duration::from_secs(5)); // still a builder
/// ```
///
/// - The tool's name is the function's name; its description is the doc comment without the `# Arguments`
///   section, whose `` * `name` - text `` lines describe the parameters. A description is required.
/// - The parameters become a generated arguments type, `<Name>ToolArgs`, with the same rules as
///   [`ToolArgs`](derive@ToolArgs): `Option<T>` parameters are optional, unknown arguments are refused.
/// - A parameter of type `ToolContext` or `&ToolContext` receives the call's context instead of an argument.
/// - The function may return `Result<T, E>` with `E: Into<ToolError>`, or a plain `T` for tools that cannot fail.
///   `T` must implement `Serialize`. Non-async functions work too.
///
/// Options: `name = "..."`, `description = "..."`, `read_only`, `idempotent`, `long_running`,
/// `risk = Safe | Sensitive | Dangerous`, `permission = "..."`, `tag = "..."` (both repeatable),
/// `timeout_ms = 5000`, `crate = "path"` (where `ruxiq-tools` is, when it cannot be found by itself).
///
/// Parameters take `#[arg(default)]`, `#[arg(default = expr)]`, `#[arg(rename = "...")]` and
/// `#[arg(description = "...")]`.
#[proc_macro_attribute]
pub fn tool(attr: TokenStream, item: TokenStream) -> TokenStream {
    let func = parse_macro_input!(item as ItemFn);
    tool::expand(attr.into(), func)
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

/// Implements `Deserialize` and `JsonSchema` for a tool's arguments struct, so it works with `FnTool` without
/// depending on serde or schemars yourself.
///
/// ```ignore
/// use ruxiq_tools::ToolArgs;
///
/// /// Search the catalogue.
/// #[derive(ToolArgs)]
/// struct Search {
///     /// Words to look for.
///     query: String,
///     /// Most results to return.
///     #[arg(default = 5)]
///     limit: u32,
///     /// Only this category.
///     category: Option<String>,
/// }
/// ```
///
/// - Doc comments become the schema's descriptions; give every field one, since the model reads them.
/// - Fields are required unless they are `Option<T>` or have `#[arg(default)]` (uses `Default`) or
///   `#[arg(default = expr)]` (also shown to the model as the schema's `default`, so the type must be
///   `Serialize`).
/// - `#[arg(rename = "name")]` changes a field's argument name; `#[arg(description = "...")]` replaces its doc.
/// - Unknown arguments are refused, so a model's typo is reported back instead of ignored.
/// - Field types need `Deserialize` and `JsonSchema`; nested `ToolArgs` structs work.
/// - Only structs with named fields and no generic parameters. `#[tool_args(crate = "path")]` sets where
///   `ruxiq-tools` is.
#[proc_macro_derive(ToolArgs, attributes(arg, tool_args))]
pub fn derive_tool_args(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    args::expand_derive(input)
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

/// The path of `direct` (a crate name), or of `umbrella_module` inside the `ruxiq` crate.
pub(crate) fn find_crate(
    explicit: Option<Path>,
    direct: &str,
    umbrella_module: &str,
) -> Result<Tokens, Error> {
    if let Some(p) = explicit {
        return Ok(quote!(#p));
    }
    let module = Ident::new(umbrella_module, Span::call_site());
    if let Ok(found) = crate_name(direct) {
        return Ok(match found {
            FoundCrate::Itself => {
                let n = Ident::new(&direct.replace('-', "_"), Span::call_site());
                quote!(::#n)
            }
            FoundCrate::Name(n) => {
                let n = Ident::new(&n, Span::call_site());
                quote!(::#n)
            }
        });
    }
    if let Ok(found) = crate_name("ruxiq") {
        return Ok(match found {
            FoundCrate::Itself => quote!(::ruxiq::#module),
            FoundCrate::Name(n) => {
                let n = Ident::new(&n, Span::call_site());
                quote!(::#n::#module)
            }
        });
    }
    Err(Error::new(
        Span::call_site(),
        format!(
            "cannot find `{direct}` (or `ruxiq` with the `{umbrella_module}` feature) in Cargo.toml; say where it is with `crate = \"path\"`"
        ),
    ))
}

/// The text of `#[doc]` attributes, one entry per line, with the leading space rustdoc adds removed.
pub(crate) fn doc_lines(attrs: &[syn::Attribute]) -> Vec<String> {
    attrs
        .iter()
        .filter(|a| a.path().is_ident("doc"))
        .filter_map(|a| match &a.meta {
            syn::Meta::NameValue(syn::MetaNameValue {
                value:
                    syn::Expr::Lit(syn::ExprLit {
                        lit: syn::Lit::Str(s),
                        ..
                    }),
                ..
            }) => Some(s.value()),
            _ => None,
        })
        .flat_map(|s| {
            // `lines` yields nothing for an empty string, but a blank doc line separates paragraphs
            let lines: Vec<String> = s
                .lines()
                .map(|l| l.strip_prefix(' ').unwrap_or(l).to_owned())
                .collect();
            if lines.is_empty() {
                vec![String::new()]
            } else {
                lines
            }
        })
        .collect()
}

/// Doc lines joined into one description: paragraphs kept, trailing blank lines dropped.
pub(crate) fn join_doc(lines: &[String]) -> String {
    lines.join("\n").trim().to_owned()
}
