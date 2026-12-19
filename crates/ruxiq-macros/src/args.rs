//! `#[derive(ToolArgs)]`, also used by `#[tool]` for its generated arguments type.

use proc_macro2::TokenStream as Tokens;
use quote::{ToTokens, quote};
use syn::spanned::Spanned;
use syn::{Attribute, Data, DeriveInput, Error, Expr, Fields, Ident, LitStr, Path, Type};

use crate::{doc_lines, find_crate, join_doc};

/// How a missing argument is filled in.
pub(crate) enum Missing {
    Required,
    /// `Option<T>`: `None`.
    None,
    /// `#[arg(default)]`.
    Default,
    /// `#[arg(default = expr)]`.
    Value(Box<Expr>),
}

pub(crate) struct ArgField {
    pub ident: Ident,
    pub ty: Type,
    pub name: String,
    pub description: Option<String>,
    pub missing: Missing,
}

/// Reads one field's `#[arg(...)]` options; `doc` is its description when no `description` option is given.
pub(crate) fn arg_field(
    ident: Ident,
    ty: Type,
    attrs: &[Attribute],
    doc: Option<String>,
) -> Result<ArgField, Error> {
    if let Type::Reference(r) = &ty {
        return Err(Error::new(
            r.span(),
            "tool arguments are deserialised from JSON, so they must be owned: use `String` instead of `&str`, `Vec<T>` instead of `&[T]`",
        ));
    }
    let mut name = ident.to_string().trim_start_matches("r#").to_owned();
    let mut description = doc.filter(|d| !d.is_empty());
    let mut missing = if is_option(&ty) {
        Missing::None
    } else {
        Missing::Required
    };
    for a in attrs.iter().filter(|a| a.path().is_ident("arg")) {
        a.parse_nested_meta(|m| {
            if m.path.is_ident("default") {
                missing = if m.input.peek(syn::Token![=]) {
                    Missing::Value(Box::new(m.value()?.parse()?))
                } else {
                    Missing::Default
                };
            } else if m.path.is_ident("rename") {
                name = m.value()?.parse::<LitStr>()?.value();
            } else if m.path.is_ident("description") {
                description = Some(m.value()?.parse::<LitStr>()?.value());
            } else {
                return Err(m.error("expected `default`, `default = value`, `rename = \"...\"` or `description = \"...\"`"));
            }
            Ok(())
        })?;
    }
    Ok(ArgField {
        ident,
        ty,
        name,
        description,
        missing,
    })
}

/// A default of type `ty`: string literals are converted with `Into` (so `"c"` fills a `String`), anything else
/// must already have the field's type (so `5` fills a `u32`).
fn default_value(ty: &Type, e: &Expr) -> Tokens {
    if matches!(
        e,
        Expr::Lit(syn::ExprLit {
            lit: syn::Lit::Str(_),
            ..
        })
    ) {
        quote!({ let __v: #ty = ::core::convert::Into::into(#e); __v })
    } else {
        quote!({ let __v: #ty = #e; __v })
    }
}

fn is_option(ty: &Type) -> bool {
    matches!(ty, Type::Path(p) if p.qself.is_none()
        && p.path.segments.last().is_some_and(|s| s.ident == "Option"
            && matches!(s.arguments, syn::PathArguments::AngleBracketed(_))))
}

pub(crate) fn expand_derive(input: DeriveInput) -> Result<Tokens, Error> {
    if !input.generics.params.is_empty() {
        return Err(Error::new(
            input.generics.span(),
            "ToolArgs does not support generic parameters",
        ));
    }
    let mut explicit: Option<Path> = None;
    for a in input
        .attrs
        .iter()
        .filter(|a| a.path().is_ident("tool_args"))
    {
        a.parse_nested_meta(|m| {
            if m.path.is_ident("crate") {
                explicit = Some(m.value()?.parse::<LitStr>()?.parse()?);
                Ok(())
            } else {
                Err(m.error("expected `crate = \"path\"`"))
            }
        })?;
    }
    let Data::Struct(data) = input.data else {
        return Err(Error::new(
            input.ident.span(),
            "ToolArgs needs a struct with named fields",
        ));
    };
    let fields = match data.fields {
        Fields::Named(n) => n.named,
        Fields::Unit => Default::default(),
        Fields::Unnamed(u) => {
            return Err(Error::new(
                u.span(),
                "ToolArgs needs named fields: each one is an argument the model fills in by name",
            ));
        }
    };
    let fields = fields
        .into_iter()
        .map(|f| {
            let doc = join_doc(&doc_lines(&f.attrs));
            arg_field(f.ident.expect("named"), f.ty, &f.attrs, Some(doc))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let krate = find_crate(explicit, "ruxiq-tools", "tools")?;
    let description = join_doc(&doc_lines(&input.attrs));
    Ok(impls(&krate, &input.ident, &description, &fields))
}

/// `Deserialize` and `JsonSchema` for a struct with these fields.
pub(crate) fn impls(
    krate: &Tokens,
    ident: &Ident,
    description: &str,
    fields: &[ArgField],
) -> Tokens {
    let p = quote!(#krate::__private);
    let names: Vec<&str> = fields.iter().map(|f| f.name.as_str()).collect();
    let expected = if names.is_empty() {
        "no arguments".to_owned()
    } else {
        format!(
            "expected {}",
            names
                .iter()
                .map(|n| format!("`{n}`"))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let reads = fields.iter().map(|f| {
        let (id, ty, name) = (&f.ident, &f.ty, &f.name);
        let missing = match &f.missing {
            Missing::Required => quote!(return ::core::result::Result::Err(
                <__D::Error as #p::serde::de::Error>::missing_field(#name)
            )),
            Missing::None => quote!(::core::option::Option::None),
            Missing::Default => quote!(<#ty as ::core::default::Default>::default()),
            Missing::Value(e) => default_value(ty, e),
        };
        quote! {
            let #id: #ty = match __map.remove(#name) {
                ::core::option::Option::Some(__v) => #p::serde_json::from_value::<#ty>(__v).map_err(|__e| {
                    <__D::Error as #p::serde::de::Error>::custom(::core::format_args!("argument `{}`: {}", #name, __e))
                })?,
                ::core::option::Option::None => #missing,
            };
        }
    });
    let idents = fields.iter().map(|f| &f.ident);
    let props = fields.iter().map(|f| {
        let (ty, name) = (&f.ty, &f.name);
        let describe = f.description.as_ref().map(|d| {
            quote!(__s.insert(::std::string::String::from("description"), #p::serde_json::Value::from(#d));)
        });
        let default = match &f.missing {
            Missing::Value(e) => Some({
                let value = default_value(ty, e);
                quote! {
                if let ::core::result::Result::Ok(__d) = #p::serde_json::to_value::<#ty>(#value) {
                    __s.insert(::std::string::String::from("default"), __d);
                }
            }}),
            _ => None,
        };
        let required = matches!(f.missing, Missing::Required)
            .then(|| quote!(__required.push(#p::serde_json::Value::from(#name));));
        quote! {
            {
                let mut __s = __g.subschema_for::<#ty>();
                #describe
                #default
                __props.insert(::std::string::String::from(#name), __s.to_value());
                #required
            }
        }
    });
    let struct_name = ident.to_string();
    let describe_struct = (!description.is_empty()).then(|| {
        quote!(__obj.insert(::std::string::String::from("description"), #p::serde_json::Value::from(#description));)
    });
    let ident_tokens = ident.to_token_stream();
    quote! {
        #[automatically_derived]
        impl<'de> #p::serde::Deserialize<'de> for #ident_tokens {
            fn deserialize<__D: #p::serde::Deserializer<'de>>(__d: __D) -> ::core::result::Result<Self, __D::Error> {
                let mut __map = <#p::serde_json::Map<::std::string::String, #p::serde_json::Value>
                    as #p::serde::Deserialize>::deserialize(__d)?;
                #(#reads)*
                if let ::core::option::Option::Some(__k) = __map.keys().next() {
                    return ::core::result::Result::Err(<__D::Error as #p::serde::de::Error>::custom(
                        ::core::format_args!("unknown argument `{}`; {}", __k, #expected),
                    ));
                }
                ::core::result::Result::Ok(Self { #(#idents),* })
            }
        }

        #[automatically_derived]
        impl #p::schemars::JsonSchema for #ident_tokens {
            fn schema_name() -> ::std::borrow::Cow<'static, str> {
                ::std::borrow::Cow::Borrowed(#struct_name)
            }

            fn schema_id() -> ::std::borrow::Cow<'static, str> {
                ::std::borrow::Cow::Borrowed(::core::concat!(::core::module_path!(), "::", #struct_name))
            }

            fn json_schema(__g: &mut #p::schemars::SchemaGenerator) -> #p::schemars::Schema {
                let mut __props = #p::serde_json::Map::new();
                let mut __required: ::std::vec::Vec<#p::serde_json::Value> = ::std::vec::Vec::new();
                #(#props)*
                let mut __obj = #p::serde_json::Map::new();
                __obj.insert(::std::string::String::from("type"), #p::serde_json::Value::from("object"));
                #describe_struct
                __obj.insert(::std::string::String::from("properties"), #p::serde_json::Value::Object(__props));
                if !__required.is_empty() {
                    __obj.insert(::std::string::String::from("required"), #p::serde_json::Value::Array(__required));
                }
                __obj.insert(::std::string::String::from("additionalProperties"), #p::serde_json::Value::Bool(false));
                #p::schemars::Schema::from(__obj)
            }
        }
    }
}
