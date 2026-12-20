//! Position and P&L accounting.
//!
//! The position decided at the close of bar t is held over bar t+1, so a
//! signal never trades on the price it was computed from. Every change in
//! position pays a proportional transaction cost.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Metrics {
    pub total_return: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
    pub trades: usize,
}

/// Run a backtest and return the equity curve (starting at 1.0) and its metrics.
pub fn run(prices: &[f64], positions: &[f64], cost_bps: f64, bars_per_year: f64) -> (Vec<f64>, Metrics) {
    assert_eq!(prices.len(), positions.len());
    let n = prices.len();
    let cost = cost_bps / 10_000.0;
    let mut equity = Vec::with_capacity(n);
    let mut e = 1.0;
    let (mut held, mut trades) = (0.0_f64, 0usize);
    let (mut sum_r, mut sum_r2) = (0.0, 0.0);
    let (mut peak, mut max_dd) = (1.0_f64, 0.0_f64);
    equity.push(e);
    for t in 1..n {
        // the position decided at the close of bar t-1 earns bar t's return
        let target = positions[t - 1];
        let r_mkt = prices[t] / prices[t - 1] - 1.0;
        let mut r = target * r_mkt;
        if target != held {
            r -= cost * (target - held).abs();
            trades += 1;
        }
        held = target;
        e *= 1.0 + r;
        equity.push(e);
        sum_r += r;
        sum_r2 += r * r;
        peak = peak.max(e);
        max_dd = max_dd.max(1.0 - e / peak);
    }
    let m = (n.max(2) - 1) as f64;
    let mean = sum_r / m;
    let sd = (sum_r2 / m - mean * mean).max(0.0).sqrt();
    let sharpe = if sd > 0.0 { mean / sd * bars_per_year.sqrt() } else { 0.0 };
    (equity, Metrics { total_return: e - 1.0, sharpe, max_drawdown: max_dd, trades })
}
