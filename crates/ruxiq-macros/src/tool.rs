//! `#[tool]`.

use proc_macro2::{Span, TokenStream as Tokens};
use quote::{format_ident, quote};
use syn::spanned::Spanned;
use syn::{Error, FnArg, Ident, ItemFn, LitInt, LitStr, Pat, Path, ReturnType, Type};

use crate::args::{ArgField, arg_field, impls};
use crate::{doc_lines, find_crate, join_doc};

#[derive(Default)]
struct Options {
    name: Option<String>,
    description: Option<String>,
    read_only: bool,
    idempotent: bool,
    long_running: bool,
    risk: Option<Ident>,
    permissions: Vec<String>,
    tags: Vec<String>,
    timeout_ms: Option<u64>,
    krate: Option<Path>,
}

fn options(attr: Tokens) -> Result<Options, Error> {
    let mut o = Options::default();
    let parser = syn::meta::parser(|m| {
        let string = |m: &syn::meta::ParseNestedMeta| -> Result<String, Error> {
            Ok(m.value()?.parse::<LitStr>()?.value())
        };
        if m.path.is_ident("name") {
            o.name = Some(string(&m)?);
        } else if m.path.is_ident("description") {
            o.description = Some(string(&m)?);
        } else if m.path.is_ident("read_only") {
            o.read_only = true;
        } else if m.path.is_ident("idempotent") {
            o.idempotent = true;
        } else if m.path.is_ident("long_running") {
            o.long_running = true;
        } else if m.path.is_ident("risk") {
            let risk: Ident = m.value()?.parse()?;
            if !["Safe", "Sensitive", "Dangerous"].contains(&risk.to_string().as_str()) {
                return Err(Error::new(
                    risk.span(),
                    "expected `Safe`, `Sensitive` or `Dangerous`",
                ));
            }
            o.risk = Some(risk);
        } else if m.path.is_ident("permission") {
            o.permissions.push(string(&m)?);
        } else if m.path.is_ident("tag") {
            o.tags.push(string(&m)?);
        } else if m.path.is_ident("timeout_ms") {
            o.timeout_ms = Some(m.value()?.parse::<LitInt>()?.base10_parse()?);
        } else if m.path.is_ident("crate") {
            o.krate = Some(m.value()?.parse::<LitStr>()?.parse()?);
        } else {
            return Err(m.error(
                "expected `name`, `description`, `read_only`, `idempotent`, `long_running`, `risk`, `permission`, `tag`, `timeout_ms` or `crate`",
            ));
        }
        Ok(())
    });
    syn::parse::Parser::parse2(parser, attr)?;
    Ok(o)
}

/// Splits a doc comment into the description and the `# Arguments` entries (`` * `name` - text ``).
fn split_doc(lines: &[String]) -> (String, Vec<(String, String)>) {
    let mut description = Vec::new();
    let mut args: Vec<(String, String)> = Vec::new();
    let mut in_args = false;
    for line in lines {
        let t = line.trim();
        if t.starts_with('#') {
            in_args = t
                .trim_start_matches('#')
                .trim()
                .eq_ignore_ascii_case("arguments");
            if in_args {
                continue;
            }
        }
        if !in_args {
            description.push(line.clone());
            continue;
        }
        let item = t.strip_prefix("* ").or_else(|| t.strip_prefix("- "));
        let parsed = item.and_then(|i| i.strip_prefix('`')).and_then(|i| {
            let (name, rest) = i.split_once('`')?;
            let rest = rest.trim_start();
            let rest = rest
                .strip_prefix("- ")
                .or_else(|| rest.strip_prefix(':'))
                .or_else(|| rest.strip_prefix("– "))
                .unwrap_or(rest);
            Some((
                name.trim_start_matches("r#").to_owned(),
                rest.trim().to_owned(),
            ))
        });
        match (parsed, args.last_mut()) {
            (Some(entry), _) => args.push(entry),
            // a continuation line of the previous entry
            (None, Some(last)) if !t.is_empty() => {
                last.1.push(' ');
                last.1.push_str(t);
            }
            _ => {}
        }
    }
    (join_doc(&description), args)
}

/// `ToolContext` or `&ToolContext` (by the type's last path segment).
fn context_param(ty: &Type) -> Option<bool> {
    let (inner, by_ref) = match ty {
        Type::Reference(r) => (&*r.elem, true),
        t => (t, false),
    };
    match inner {
        Type::Path(p)
            if p.path
                .segments
                .last()
                .is_some_and(|s| s.ident == "ToolContext") =>
        {
            Some(by_ref)
        }
        _ => None,
    }
}

/// The success type and whether the function returns a `Result`.
fn output(ret: &ReturnType) -> (Type, bool) {
    let ty = match ret {
        ReturnType::Default => return (syn::parse_quote!(()), false),
        ReturnType::Type(_, ty) => &**ty,
    };
    if let Type::Path(p) = ty
        && let Some(last) = p.path.segments.last()
        && last.ident == "Result"
        && let syn::PathArguments::AngleBracketed(a) = &last.arguments
        && let Some(syn::GenericArgument::Type(ok)) = a.args.first()
    {
        return (ok.clone(), true);
    }
    (ty.clone(), false)
}

fn pascal(name: &str) -> String {
    name.split('_')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let mut c = p.chars();
            c.next()
                .map(|f| f.to_uppercase().chain(c).collect::<String>())
                .unwrap_or_default()
        })
        .collect()
}

pub(crate) fn expand(attr: Tokens, mut func: ItemFn) -> Result<Tokens, Error> {
    let opts = options(attr)?;
    let sig = &func.sig;
    if !sig.generics.params.is_empty() {
        return Err(Error::new(
            sig.generics.span(),
            "#[tool] functions cannot be generic: the arguments schema needs concrete types",
        ));
    }
    if let Some(v) = &sig.variadic {
        return Err(Error::new(v.span(), "#[tool] functions cannot be variadic"));
    }
    let fn_ident = sig.ident.clone();
    let fn_name = fn_ident.to_string().trim_start_matches("r#").to_owned();
    let (doc, arg_docs) = split_doc(&doc_lines(&func.attrs));
    let description = opts.description.clone().unwrap_or(doc);
    if description.is_empty() {
        return Err(Error::new(
            fn_ident.span(),
            "a tool needs a description for the model: add a doc comment or `#[tool(description = \"...\")]`",
        ));
    }

    let mut fields: Vec<ArgField> = Vec::new();
    let mut call_args: Vec<Tokens> = Vec::new();
    let mut context_seen = false;
    for input in func.sig.inputs.iter_mut() {
        let pt = match input {
            FnArg::Receiver(r) => {
                return Err(Error::new(
                    r.span(),
                    "#[tool] works on free functions; for a method, implement `Tool` or wrap it in `FnTool`",
                ));
            }
            FnArg::Typed(pt) => pt,
        };
        let ident = match &*pt.pat {
            Pat::Ident(p) if p.subpat.is_none() => p.ident.clone(),
            other => {
                return Err(Error::new(
                    other.span(),
                    "#[tool] parameters must be plain names, e.g. `city: String`",
                ));
            }
        };
        let arg_attrs: Vec<_> = pt
            .attrs
            .iter()
            .filter(|a| a.path().is_ident("arg"))
            .cloned()
            .collect();
        pt.attrs.retain(|a| !a.path().is_ident("arg"));
        if let Some(by_ref) = context_param(&pt.ty) {
            if context_seen {
                return Err(Error::new(
                    pt.span(),
                    "only one parameter can take the `ToolContext`",
                ));
            }
            if let Some(a) = arg_attrs.first() {
                return Err(Error::new(
                    a.span(),
                    "the `ToolContext` parameter is not an argument",
                ));
            }
            context_seen = true;
            call_args.push(if by_ref {
                quote!(&__ctx)
            } else {
                quote!(__ctx)
            });
            continue;
        }
        let key = ident.to_string();
        let key = key.trim_start_matches("r#");
        // `_reason` is the argument `reason`: the underscore only silences the unused-variable lint
        let key = key.trim_start_matches('_');
        let doc = arg_docs
            .iter()
            .find(|(n, _)| n == key)
            .map(|(_, d)| d.clone());
        let mut field = arg_field(ident.clone(), (*pt.ty).clone(), &arg_attrs, doc)?;
        if field.name == ident.to_string().trim_start_matches("r#") {
            field.name = key.to_owned();
        }
        call_args.push(quote!(__args.#ident));
        fields.push(field);
    }
    for (name, _) in &arg_docs {
        if !fields.iter().any(|f| {
            f.ident
                .to_string()
                .trim_start_matches("r#")
                .trim_start_matches('_')
                == name
        }) {
            return Err(Error::new(
                fn_ident.span(),
                format!("the doc comment describes `{name}`, which is not a parameter"),
            ));
        }
    }

    let krate = find_crate(opts.krate.clone(), "ruxiq-tools", "tools")?;
    let vis = &func.vis;
    let args_ident = Ident::new(&format!("{}ToolArgs", pascal(&fn_name)), fn_ident.span());
    let tool_fn = format_ident!("{}_tool", fn_name, span = fn_ident.span());
    let field_decls = fields.iter().map(|f| {
        let (id, ty) = (&f.ident, &f.ty);
        let doc = f.description.as_deref().unwrap_or_default();
        quote!(#[doc = #doc] #id: #ty)
    });
    let args_doc = format!("The arguments of the [`{fn_name}`] tool, generated by `#[tool]`.");
    let args_impls = impls(&krate, &args_ident, "", &fields);
    let (out, fallible) = output(&func.sig.output);
    let call = if func.sig.asyncness.is_some() {
        quote!(#fn_ident(#(#call_args),*).await)
    } else {
        quote!(#fn_ident(#(#call_args),*))
    };
    let result = if fallible {
        let span = match &func.sig.output {
            ReturnType::Type(_, ty) => ty.span(),
            ReturnType::Default => Span::call_site(),
        };
        quote::quote_spanned!(span=> __result.map_err(::core::convert::Into::<#krate::ToolError>::into))
    } else {
        quote!(::core::result::Result::<_, #krate::ToolError>::Ok(__result))
    };
    let tool_name = opts.name.clone().unwrap_or(fn_name.clone());
    let mut builder = Vec::new();
    if opts.read_only {
        builder.push(quote!(.read_only()));
    }
    if opts.idempotent {
        builder.push(quote!(.idempotent()));
    }
    if opts.long_running {
        builder.push(quote!(.long_running()));
    }
    if let Some(r) = &opts.risk {
        builder.push(quote!(.risk(#krate::Risk::#r)));
    }
    for p in &opts.permissions {
        builder.push(quote!(.permission(#p)));
    }
    for t in &opts.tags {
        builder.push(quote!(.tag(#t)));
    }
    if let Some(ms) = opts.timeout_ms {
        builder.push(quote!(.timeout(::core::time::Duration::from_millis(#ms))));
    }
    let tool_doc = format!(
        "The [`{fn_name}`] function as a tool named `{tool_name}` (generated by `#[tool]`)."
    );
    let unused_ctx = (!context_seen).then(|| quote!(let _ = &__ctx;));
    let args_span = Span::call_site();
    let args_struct = quote::quote_spanned! {args_span=>
        #[doc = #args_doc]
        #[allow(dead_code)]
        #vis struct #args_ident { #(#field_decls),* }
    };

    Ok(quote! {
        #func

        #args_struct

        #args_impls

        #[doc = #tool_doc]
        #[allow(clippy::useless_conversion)]
        #vis fn #tool_fn() -> #krate::FnTool<#args_ident, #out> {
            #krate::FnTool::with_context(#tool_name, #description, |__ctx: #krate::ToolContext, __args: #args_ident| async move {
                #unused_ctx
                let __result = #call;
                #result
            })
            #(#builder)*
        }
    })
}
