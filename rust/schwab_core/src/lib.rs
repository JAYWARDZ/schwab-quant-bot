//! 1:1 Rust twin of the schwab-quant-bot deterministic core.
//! Zero external crate dependencies (`std` only) for colocation readiness and offline verification.

pub mod execution_port;
pub mod incremental;
pub mod kalshi;
pub mod options;
pub mod session;
pub mod strategy_core;
pub mod ticks;
