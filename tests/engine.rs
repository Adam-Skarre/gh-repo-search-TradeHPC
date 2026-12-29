use tradehpc::{backtest, market, signals, sweep};

#[test]
fn gbm_is_reproducible_and_positive() {
    let p = market::MarketParams::default();
    let a = market::gbm_prices(1000, p, 42);
    assert_eq!(a, market::gbm_prices(1000, p, 42));
    assert_ne!(a, market::gbm_prices(1000, p, 43));
    assert!(a.iter().all(|&x| x > 0.0));
    assert!((a[0] - 100.0).abs() < 1e-9);
}

#[test]
fn gbm_matches_its_volatility() {
    let p = market::MarketParams { volatility: 0.3, ..Default::default() };
    let prices = market::gbm_prices(200_000, p, 1);
    let r: Vec<f64> = prices.windows(2).map(|w| (w[1] / w[0]).ln()).collect();
    let mean = r.iter().sum::<f64>() / r.len() as f64;
    let var = r.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / r.len() as f64;
    let annual_vol = (var * 252.0).sqrt();
    assert!((annual_vol - 0.3).abs() < 0.005, "vol {annual_vol}");
}

#[test]
fn ema_of_constant_is_constant() {
    assert!(signals::ema(&[5.0; 50], 10).iter().all(|&x| (x - 5.0).abs() < 1e-12));
}

#[test]
fn crossover_follows_the_trend() {
    let up: Vec<f64> = (0..300).map(|i| 100.0 + i as f64).collect();
    let pos = signals::ema_crossover(&up, 10, 50);
    assert!(pos[60..].iter().all(|&x| x == 1.0));
    let down: Vec<f64> = up.iter().rev().cloned().collect();
    assert!(signals::ema_crossover(&down, 10, 50)[60..].iter().all(|&x| x == -1.0));
}

#[test]
fn zscore_matches_a_direct_calculation() {
    let prices = market::gbm_prices(500, Default::default(), 3);
    let fast = signals::zscore_reversion(&prices, 20, 1.0);
    for i in 19..prices.len() {
        let w = &prices[i + 1 - 20..=i];
        let mean = w.iter().sum::<f64>() / 20.0;
        let sd = (w.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 20.0).sqrt();
        let z = (prices[i] - mean) / sd;
        // skip values within rounding distance of the threshold
        if (z.abs() - 1.0).abs() < 1e-6 { continue; }
        let want = if z > 1.0 { -1.0 } else if z < -1.0 { 1.0 } else { 0.0 };
        assert_eq!(fast[i], want, "bar {i}");
    }
}

#[test]
fn backtest_has_no_look_ahead() {
    // Being long only on the bar before a jump must not capture the jump on that same bar.
    let prices = vec![100.0, 100.0, 200.0, 200.0];
    let pos = vec![0.0, 0.0, 1.0, 1.0]; // decided at close of bar 2, after the jump
    let (eq, m) = backtest::run(&prices, &pos, 0.0, 252.0);
    assert_eq!(eq, vec![1.0, 1.0, 1.0, 1.0]);
    assert_eq!(m.trades, 1);
}

#[test]
fn buy_and_hold_tracks_the_market_and_costs_reduce_returns() {
    let prices = market::gbm_prices(1000, Default::default(), 9);
    let pos = vec![1.0; prices.len()];
    let (_, m) = backtest::run(&prices, &pos, 0.0, 252.0);
    let market_return = prices[prices.len() - 1] / prices[0] - 1.0;
    assert!((m.total_return - market_return).abs() < 1e-9);
    let (_, costly) = backtest::run(&prices, &pos, 10.0, 252.0);
    assert!(costly.total_return < m.total_return);
}

#[test]
fn parallel_and_serial_sweeps_agree() {
    let grid = sweep::default_grid();
    let seeds: Vec<u64> = (0..4).collect();
    let p = Default::default();
    let a = sweep::run(&grid, &seeds, 600, p, 5.0, true);
    let b = sweep::run(&grid, &seeds, 600, p, 5.0, false);
    assert_eq!(a.len(), grid.len() * 4);
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.seed, y.seed);
        assert_eq!(x.metrics, y.metrics);
    }
}
