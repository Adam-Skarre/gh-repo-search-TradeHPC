//! Synthetic market data from geometric Brownian motion.
//!
//! Prices follow dS = mu*S*dt + sigma*S*dW, simulated exactly in log space so
//! prices stay positive. A seed makes every run reproducible.

use rand::rngs::SmallRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

/// Parameters of one simulated market. Rates are annualized.
#[derive(Clone, Copy, Debug)]
pub struct MarketParams {
    pub start_price: f64,
    pub drift: f64,
    pub volatility: f64,
    /// Bars per year (252 for daily bars).
    pub bars_per_year: f64,
}

impl Default for MarketParams {
    fn default() -> Self {
        Self { start_price: 100.0, drift: 0.07, volatility: 0.20, bars_per_year: 252.0 }
    }
}

/// Generate `n` prices with geometric Brownian motion.
pub fn gbm_prices(n: usize, params: MarketParams, seed: u64) -> Vec<f64> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let dt = 1.0 / params.bars_per_year;
    let mu_dt = (params.drift - 0.5 * params.volatility * params.volatility) * dt;
    let sig_sqrt_dt = params.volatility * dt.sqrt();
    let mut prices = Vec::with_capacity(n);
    let mut log_p = params.start_price.ln();
    for _ in 0..n {
        prices.push(log_p.exp());
        let z: f64 = StandardNormal.sample(&mut rng);
        log_p += mu_dt + sig_sqrt_dt * z;
    }
    prices
}
