//! `#[derive(GraphState)]`.

use proc_macro_crate::{FoundCrate, crate_name};
use proc_macro2::{Span, TokenStream as Tokens};
use quote::{format_ident, quote};
use syn::spanned::Spanned;
use syn::{Data, DeriveInput, Error, Fields, Ident, LitStr, Path, Type};

enum Reducer {
    Replace,
    Append,
    Merge,
    Add,
    With {
        path: Path,
        update: Option<Box<Type>>,
    },
}

struct Field {
    ident: Ident,
    ty: Type,
    doc: Vec<syn::Attribute>,
    rename: Option<LitStr>,
    reducer: Reducer,
    messages: bool,
}

fn graph_crate(explicit: Option<Path>) -> Result<Tokens, Error> {
    if let Some(p) = explicit {
        return Ok(quote!(#p));
    }
    if let Ok(found) = crate_name("ruxiq-graph") {
        return Ok(match found {
            FoundCrate::Itself => quote!(::ruxiq_graph),
            FoundCrate::Name(n) => {
                let n = Ident::new(&n, Span::call_site());
                quote!(::#n)
            }
        });
    }
    if let Ok(found) = crate_name("ruxiq") {
        return Ok(match found {
            FoundCrate::Itself => quote!(::ruxiq::graph),
            FoundCrate::Name(n) => {
                let n = Ident::new(&n, Span::call_site());
                quote!(::#n::graph)
            }
        });
    }
    Err(Error::new(
        Span::call_site(),
        "cannot find `ruxiq-graph` (or `ruxiq` with the `graph` feature) in Cargo.toml; say where it is with #[graph(crate = \"path\")]",
    ))
}

/// The value of `key = "..."` in this item's `#[serde(...)]` attributes; other serde options are skipped.
fn serde_value(attrs: &[syn::Attribute], key: &str) -> Result<Option<LitStr>, Error> {
    let mut found = None;
    for a in attrs.iter().filter(|a| a.path().is_ident("serde")) {
        a.parse_nested_meta(|m| {
            let wanted = m.path.is_ident(key);
            if m.input.peek(syn::Token![=]) {
                let v: syn::Expr = m.value()?.parse()?;
                if let (
                    true,
                    syn::Expr::Lit(syn::ExprLit {
                        lit: syn::Lit::Str(s),
                        ..
                    }),
                ) = (wanted, v)
                {
                    found = Some(s);
                }
            } else if m.input.peek(syn::token::Paren) {
                if wanted {
                    return Err(m.error(format!(
                        "GraphState needs one `{key}` name for both directions"
                    )));
                }
                let content;
                syn::parenthesized!(content in m.input);
                content.parse::<Tokens>()?;
            }
            Ok(())
        })?;
    }
    Ok(found)
}

fn parse_field(f: syn::Field) -> Result<Field, Error> {
    let span = f.span();
    let ident = f
        .ident
        .ok_or_else(|| Error::new(span, "GraphState needs named fields"))?;
    let mut reducer = None;
    let mut messages = false;
    for a in &f.attrs {
        if a.path().is_ident("reducer") {
            if reducer.is_some() {
                return Err(Error::new(a.span(), "a field has one reducer"));
            }
            let (mut with, mut update, mut simple) = (None, None, None);
            a.parse_nested_meta(|m| {
                if m.path.is_ident("with") {
                    with = Some(m.value()?.parse::<Path>()?);
                } else if m.path.is_ident("update") {
                    update = Some(m.value()?.parse::<Type>()?);
                } else if simple.is_some() {
                    return Err(m.error("a field has one reducer"));
                } else if m.path.is_ident("replace") {
                    simple = Some(Reducer::Replace);
                } else if m.path.is_ident("append") {
                    simple = Some(Reducer::Append);
                } else if m.path.is_ident("merge") {
                    simple = Some(Reducer::Merge);
                } else if m.path.is_ident("add") {
                    simple = Some(Reducer::Add);
                } else {
                    return Err(m.error(
                        "expected `replace`, `append`, `merge`, `add` or `with = function`",
                    ));
                }
                Ok(())
            })?;
            reducer = Some(match (with, simple, update) {
                (Some(path), None, update) => Reducer::With {
                    path,
                    update: update.map(Box::new),
                },
                (None, Some(s), None) => s,
                (None, _, Some(_)) => {
                    return Err(Error::new(
                        a.span(),
                        "`update = Type` goes with `with = function`",
                    ));
                }
                _ => return Err(Error::new(a.span(), "a field has one reducer")),
            });
        } else if a.path().is_ident("graph") {
            a.parse_nested_meta(|m| {
                if m.path.is_ident("messages") {
                    messages = true;
                    Ok(())
                } else {
                    Err(m.error("expected `messages`"))
                }
            })?;
        }
    }
    let reducer = reducer.unwrap_or(Reducer::Replace);
    if messages && !matches!(reducer, Reducer::Append) {
        return Err(Error::new(
            ident.span(),
            "the `messages` field needs #[reducer(append)]",
        ));
    }
    Ok(Field {
        doc: f
            .attrs
            .iter()
            .filter(|a| a.path().is_ident("doc"))
            .cloned()
            .collect(),
        rename: serde_value(&f.attrs, "rename")?,
        ident,
        ty: f.ty,
        reducer,
        messages,
    })
}

pub(crate) fn expand(input: DeriveInput) -> Result<Tokens, Error> {
    if !input.generics.params.is_empty() {
        return Err(Error::new(
            input.generics.span(),
            "GraphState cannot be derived for generic structs",
        ));
    }
    let Data::Struct(data) = input.data else {
        return Err(Error::new(
            input.ident.span(),
            "GraphState can only be derived for structs",
        ));
    };
    let Fields::Named(named) = data.fields else {
        return Err(Error::new(
            input.ident.span(),
            "GraphState needs named fields",
        ));
    };
    let mut explicit = None;
    for a in input.attrs.iter().filter(|a| a.path().is_ident("graph")) {
        a.parse_nested_meta(|m| {
            if m.path.is_ident("crate") {
                explicit = Some(m.value()?.parse::<LitStr>()?.parse::<Path>()?);
                Ok(())
            } else {
                Err(m.error("expected `crate = \"path\"`"))
            }
        })?;
    }
    let krate = graph_crate(explicit)?;
    let fields = named
        .named
        .into_iter()
        .map(parse_field)
        .collect::<Result<Vec<_>, _>>()?;
    if fields.iter().filter(|f| f.messages).count() > 1 {
        return Err(Error::new(
            input.ident.span(),
            "only one field can be the `messages` field",
        ));
    }

    let state = &input.ident;
    let vis = &input.vis;
    let update = format_ident!("{state}Update");
    let p = quote!(#krate::__private);
    let serde_path = format!("{p}::serde").replace(' ', "");
    let present = format!("{p}::present").replace(' ', "");
    let rename_all = serde_value(&input.attrs, "rename_all")?.map(|r| quote!(, rename_all = #r));

    let (mut defs, mut setters, mut applies, mut exclusives, mut overwrites) =
        (vec![], vec![], vec![], vec![], vec![]);
    let mut has_messages = None;
    for f in &fields {
        let (id, ty) = (&f.ident, &f.ty);
        let bare = id.to_string().trim_start_matches("r#").to_string();
        // Undocumented state fields still get documented update fields and setters, so a crate using
        // `missing_docs` does not warn about code it did not write.
        let fallback: syn::Attribute = {
            let text = format!("Changes `{bare}`.");
            syn::parse_quote!(#[doc = #text])
        };
        let doc: &[syn::Attribute] = if f.doc.is_empty() {
            std::slice::from_ref(&fallback)
        } else {
            &f.doc
        };
        let rename = f.rename.as_ref().map(|r| quote!(, rename = #r));
        let serde = quote!(#[serde(default, skip_serializing_if = "::core::option::Option::is_none", deserialize_with = #present #rename)]);
        if matches!(f.reducer, Reducer::Replace) {
            defs.push(quote!(#(#doc)* #serde pub #id: ::core::option::Option<#ty>,));
            setters.push(quote! {
                #(#doc)*
                #vis fn #id(mut self, value: impl ::core::convert::Into<#ty>) -> Self {
                    self.#id = ::core::option::Option::Some(value.into());
                    self
                }
            });
            applies.push(
                quote!(if let ::core::option::Option::Some(v) = update.#id { self.#id = v; }),
            );
            exclusives.push(
                quote!(if update.#id.is_some() { names.push(::std::string::String::from(#bare)); }),
            );
            overwrites.push(quote!(#id: ::core::option::Option::Some(self.#id),));
            continue;
        }
        let up = match &f.reducer {
            Reducer::With {
                update: Some(u), ..
            } => quote!(#u),
            _ => quote!(#ty),
        };
        let reduce = match &f.reducer {
            Reducer::Append => quote!(#krate::Append::append(&mut self.#id, v)),
            Reducer::Merge => quote!(#krate::Merge::merge(&mut self.#id, v)),
            Reducer::Add => quote!(self.#id += v),
            Reducer::With { path, .. } => quote!(#path(&mut self.#id, v)),
            Reducer::Replace => quote!(),
        };
        defs.push(
            quote!(#(#doc)* #serde pub #id: ::core::option::Option<#krate::Change<#up, #ty>>,),
        );
        let over = format_ident!("overwrite_{bare}");
        let over_doc = format!("Replaces `{bare}` instead of combining with it.");
        setters.push(quote! {
            #(#doc)*
            #vis fn #id(mut self, value: impl ::core::convert::Into<#up>) -> Self {
                self.#id = ::core::option::Option::Some(#krate::Change::Reduce(value.into()));
                self
            }
            #[doc = #over_doc]
            #[allow(dead_code)]
            #vis fn #over(mut self, value: impl ::core::convert::Into<#ty>) -> Self {
                self.#id = ::core::option::Option::Some(#krate::Change::Overwrite(value.into()));
                self
            }
        });
        applies.push(quote! {
            match update.#id {
                ::core::option::Option::Some(#krate::Change::Reduce(v)) => { #reduce; }
                ::core::option::Option::Some(#krate::Change::Overwrite(v)) => self.#id = v,
                ::core::option::Option::None => {}
            }
        });
        exclusives.push(quote! {
            if ::core::matches!(update.#id, ::core::option::Option::Some(#krate::Change::Overwrite(_))) {
                names.push(::std::string::String::from(#bare));
            }
        });
        overwrites
            .push(quote!(#id: ::core::option::Option::Some(#krate::Change::Overwrite(self.#id)),));
        if f.messages {
            has_messages = Some(quote! {
                impl #krate::HasMessages for #state {
                    fn messages(&self) -> &[#krate::Message] {
                        &self.#id
                    }
                    fn add_messages(messages: ::std::vec::Vec<#krate::Message>) -> #update {
                        <#update as ::core::default::Default>::default().#id(messages)
                    }
                }
            });
        }
    }

    let update_doc = format!(
        "A partial update of [`{state}`]: set the fields to change, leave the rest. Made by `#[derive(GraphState)]`."
    );
    Ok(quote! {
        #[doc = #update_doc]
        #[derive(::core::clone::Clone, ::core::default::Default, #p::serde::Serialize, #p::serde::Deserialize)]
        #[serde(crate = #serde_path, deny_unknown_fields #rename_all)]
        #vis struct #update {
            #(#defs)*
        }

        #[allow(dead_code)]
        impl #update {
            #(#setters)*
        }

        impl ::core::fmt::Debug for #update {
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                #p::debug_update(::core::stringify!(#update), self, f)
            }
        }

        impl #krate::GraphState for #state {
            type Update = #update;

            fn apply(&mut self, update: #update) -> ::core::result::Result<(), ::std::string::String> {
                #(#applies)*
                ::core::result::Result::Ok(())
            }

            fn exclusive(&self, update: &#update) -> ::std::vec::Vec<::std::string::String> {
                let mut names = ::std::vec::Vec::new();
                #(#exclusives)*
                names
            }

            fn into_update(self) -> #update {
                #update { #(#overwrites)* }
            }

            fn restore(&self, value: #p::Value) -> ::core::result::Result<Self, ::std::string::String> {
                #p::from_value(value)
            }
        }

        impl #krate::IntoCommand<#state> for #update {
            fn into_command(self) -> #krate::Command<#state> {
                #krate::Command::update(self)
            }
        }

        #has_messages
    })
}
