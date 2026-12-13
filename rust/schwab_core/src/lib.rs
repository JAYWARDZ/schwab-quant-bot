//! 1:1 Rust twin of the schwab-quant-bot deterministic core.
//! Zero external crate dependencies (`std` only) for colocation readiness and offline verification.

pub mod incremental;
pub mod session;
pub mod ticks;
