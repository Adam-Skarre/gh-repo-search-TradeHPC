//! Trading signals. Each returns a target position per bar in [-1, 1], using
//! only information available up to that bar (no look-ahead).

/// Exponential moving average with smoothing factor 2 / (span + 1).
pub fn ema(prices: &[f64], span: usize) -> Vec<f64> {
    let alpha = 2.0 / (span as f64 + 1.0);
    let mut out = Vec::with_capacity(prices.len());
    let mut acc = match prices.first() { Some(&p) => p, None => return out };
    for &p in prices {
        acc += alpha * (p - acc);
        out.push(acc);
    }
    out
}

/// Trend following: long when the fast EMA is above the slow EMA, short when below.
pub fn ema_crossover(prices: &[f64], fast: usize, slow: usize) -> Vec<f64> {
    assert!(fast < slow, "fast span must be shorter than slow span");
    let f = ema(prices, fast);
    let s = ema(prices, slow);
    f.iter().zip(&s).enumerate()
        .map(|(i, (a, b))| if i < slow { 0.0 } else if a > b { 1.0 } else { -1.0 })
        .collect()
}

/// Mean reversion: short when price is `entry` standard deviations above its
/// rolling mean, long when below, flat inside the band. Rolling sums keep it O(n).
pub fn zscore_reversion(prices: &[f64], window: usize, entry: f64) -> Vec<f64> {
    let n = prices.len();
    let mut out = vec![0.0; n];
    if window < 2 || n < window { return out; }
    let (mut sum, mut sum_sq) = (0.0, 0.0);
    for i in 0..n {
        sum += prices[i];
        sum_sq += prices[i] * prices[i];
        if i >= window {
            sum -= prices[i - window];
            sum_sq -= prices[i - window] * prices[i - window];
        }
        if i + 1 >= window {
            let w = window as f64;
            let mean = sum / w;
            let var = (sum_sq / w - mean * mean).max(0.0);
            let sd = var.sqrt();
            if sd > 0.0 {
                let z = (prices[i] - mean) / sd;
                out[i] = if z > entry { -1.0 } else if z < -entry { 1.0 } else { 0.0 };
            }
        }
    }
    out
}
