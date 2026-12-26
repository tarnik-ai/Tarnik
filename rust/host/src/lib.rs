//! Synchronous host operations called by the optional Rust-linked native engine.
mod kv;
mod placement;
mod ple;
mod prefix;
#[cfg(target_os = "linux")]
mod q4b;
