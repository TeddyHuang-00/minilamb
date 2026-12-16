//! Typst WASM plugin bindings for `minilamb`.

#![deny(unsafe_code)]

#[cfg_attr(target_arch = "wasm32", allow(unsafe_code))]
pub mod abi;
pub mod api;
pub mod cbor;
