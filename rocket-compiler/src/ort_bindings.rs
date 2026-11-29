//! onnxruntime's C API types (vendor/onnxruntime, 1.23.2), for
//! `calibrate/ort.rs`.
#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    unsafe_op_in_unsafe_fn,
    clippy::all,
    clippy::pedantic
)]

include!(concat!(env!("OUT_DIR"), "/ort_bindings.rs"));
