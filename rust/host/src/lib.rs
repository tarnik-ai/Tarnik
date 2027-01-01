//! Synchronous host operations called by the optional Rust-linked native engine.
#[cfg(target_os = "linux")]
mod adapt;
#[cfg(target_os = "linux")]
mod cache;
#[cfg(target_os = "linux")]
mod growth;
mod history;
mod kv;
mod placement;
#[cfg(target_os = "linux")]
mod ple;
#[cfg(target_os = "linux")]
mod ple_cache;
mod prefix;
#[cfg(target_os = "linux")]
mod q4b;
#[cfg(target_os = "linux")]
mod rows;
#[cfg(target_os = "linux")]
mod worker;
