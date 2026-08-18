//! Browser/WASM bindings for CPU NDT and GICP point-cloud registration.

#![deny(unsafe_code)]
#![warn(missing_docs)]

mod wasm;

pub use wasm::{register_gicp, register_ndt};
