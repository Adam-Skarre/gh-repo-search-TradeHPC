//! Parameter sweeps: every (strategy, parameters, market seed) combination is an
//! independent backtest, so the grid runs in parallel with rayon.

use crate::{backtest, market, signals};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub enum Strategy {
    Crossover { fast: usize, slow: usize },
    Reversion { window: usize, entry: f64 },
}

impl Strategy {
    pub fn positions(&self, prices: &[f64]) -> Vec<f64> {
        match *self {
            Strategy::Crossover { fast, slow } => signals::ema_crossover(prices, fast, slow),
            Strategy::Reversion { window, entry } => signals::zscore_reversion(prices, window, entry),
        }
    }
    pub fn label(&self) -> String {
        match *self {
            Strategy::Crossover { fast, slow } => format!("crossover,{fast},{slow}"),
            Strategy::Reversion { window, entry } => format!("reversion,{window},{entry}"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Row {
    pub strategy: Strategy,
    pub seed: u64,
    pub metrics: backtest::Metrics,
}

/// The default grid: 36 crossover and 36 mean-reversion parameter sets.
pub fn default_grid() -> Vec<Strategy> {
    let mut g = Vec::new();
    for fast in [5, 10, 20, 30, 40, 50] {
        for slow in [60, 80, 100, 150, 200, 250] {
            g.push(Strategy::Crossover { fast, slow });
        }
    }
    for window in [10, 20, 40, 60, 90, 120] {
        for entry in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0] {
            g.push(Strategy::Reversion { window, entry });
        }
    }
    g
}

/// Backtest every strategy on every simulated market. `parallel` switches
/// between rayon and a plain loop so the speedup can be measured.
pub fn run(grid: &[Strategy], seeds: &[u64], bars: usize, params: market::MarketParams, cost_bps: f64, parallel: bool) -> Vec<Row> {
    let markets: Vec<(u64, Vec<f64>)> = if parallel {
        seeds.par_iter().map(|&s| (s, market::gbm_prices(bars, params, s))).collect()
    } else {
        seeds.iter().map(|&s| (s, market::gbm_prices(bars, params, s))).collect()
    };
    let jobs: Vec<(&Strategy, &(u64, Vec<f64>))> =
        grid.iter().flat_map(|g| markets.iter().map(move |m| (g, m))).collect();
    let one = |(g, (seed, prices)): &(&Strategy, &(u64, Vec<f64>))| {
        let pos = g.positions(prices);
        let (_, metrics) = backtest::run(prices, &pos, cost_bps, params.bars_per_year);
        Row { strategy: **g, seed: *seed, metrics }
    };
    if parallel { jobs.par_iter().map(one).collect() } else { jobs.iter().map(one).collect() }
}
