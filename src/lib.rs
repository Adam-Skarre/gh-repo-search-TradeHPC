//! TradeHPC: a parallel backtesting engine for systematic trading signals.
//!
//! The pipeline is: synthetic market data ([`market`]) -> trading signal
//! ([`signals`]) -> position and P&L accounting ([`backtest`]) -> a parameter
//! sweep that runs thousands of backtests in parallel ([`sweep`]).

pub mod backtest;
pub mod market;
pub mod signals;
pub mod sweep;
