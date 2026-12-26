//! Synchronous host operations called by the optional Rust-linked native engine.
#[cfg(target_os = "linux")]
mod adapt;
mod kv;
mod placement;
#[cfg(target_os = "linux")]
mod ple;
mod prefix;
#[cfg(target_os = "linux")]
mod q4b;
#[cfg(target_os = "linux")]
mod rows;
