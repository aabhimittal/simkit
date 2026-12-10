//! `#[derive(StateHash)]`: hashes fields in declaration order.
//! Enums hash the variant index (u32) first. `#[state_hash(skip)]` excludes a
//! field (use it for derived/cache state only).

use proc_macro::TokenStream;
use proc_macro2::{Span, TokenStream as Ts};
use quote::{format_ident, quote};
use syn::{Data, DeriveInput, Fields, Index, parse_macro_input, parse_quote, spanned::Spanned};

#[proc_macro_derive(StateHash, attributes(state_hash))]
pub fn derive_state_hash(input: TokenStream) -> TokenStream {
    let mut ast = parse_macro_input!(input as DeriveInput);
    match expand(&mut ast) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

fn is_skipped(attrs: &[syn::Attribute]) -> syn::Result<bool> {
    let mut skip = false;
    for a in attrs.iter().filter(|a| a.path().is_ident("state_hash")) {
        a.parse_nested_meta(|meta| {
            if meta.path.is_ident("skip") {
                skip = true;
                Ok(())
            } else {
                Err(meta.error("expected `skip`"))
            }
        })?;
    }
    Ok(skip)
}

/// Returns (destructuring pattern, hashing statements) for a field list.
fn fields(fs: &Fields) -> syn::Result<(Ts, Vec<Ts>)> {
    let mut stmts = Vec::new();
    let pat = match fs {
        Fields::Named(n) => {
            let mut names = Vec::new();
            for f in &n.named {
                let id = f.ident.clone().expect("named");
                if is_skipped(&f.attrs)? {
                    names.push(quote!(#id: _));
                } else {
                    stmts.push(quote!(::simkit_hash::StateHash::hash_state(#id, h);));
                    names.push(quote!(#id));
                }
            }
            quote!({ #(#names),* })
        }
        Fields::Unnamed(u) => {
            let mut names = Vec::new();
            for (i, f) in u.unnamed.iter().enumerate() {
                if is_skipped(&f.attrs)? {
                    names.push(quote!(_));
                } else {
                    let id = format_ident!("__f{}", i);
                    stmts.push(quote!(::simkit_hash::StateHash::hash_state(#id, h);));
                    names.push(quote!(#id));
                }
            }
            quote!(( #(#names),* ))
        }
        Fields::Unit => quote!(),
    };
    Ok((pat, stmts))
}

fn expand(ast: &mut DeriveInput) -> syn::Result<Ts> {
    for p in ast.generics.type_params_mut() {
        p.bounds.push(parse_quote!(::simkit_hash::StateHash));
    }
    let name = &ast.ident;
    let (impl_g, ty_g, where_c) = ast.generics.split_for_impl();
    let body = match &ast.data {
        Data::Struct(s) => {
            let (pat, stmts) = fields(&s.fields)?;
            quote!( let #name #pat = self; #(#stmts)* )
        }
        Data::Enum(e) => {
            let mut arms = Vec::new();
            for (i, v) in e.variants.iter().enumerate() {
                let vid = &v.ident;
                let idx = Index {
                    index: i as u32,
                    span: Span::call_site(),
                };
                let (pat, stmts) = fields(&v.fields)?;
                arms.push(quote!( Self::#vid #pat => { h.write_u32(#idx); #(#stmts)* } ));
            }
            if arms.is_empty() {
                quote!(match *self {})
            } else {
                quote!( match self { #(#arms)* } )
            }
        }
        Data::Union(u) => {
            return Err(syn::Error::new(
                u.union_token.span(),
                "StateHash cannot be derived for unions",
            ));
        }
    };
    Ok(quote! {
        impl #impl_g ::simkit_hash::StateHash for #name #ty_g #where_c {
            #[allow(unused_variables)]
            fn hash_state(&self, h: &mut ::simkit_hash::StableHasher) { #body }
        }
    })
}
