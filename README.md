# TradeHPC

A parallel backtesting engine for systematic trading signals, written in Rust.

TradeHPC simulates markets, generates trading signals, accounts for positions and transaction costs bar by bar, and sweeps thousands of strategy settings across many markets in parallel. On a 4-core machine it backtests **36 million bars in 0.12 s (about 300 million bars per second)**, a 3.8x speedup over the single-threaded run.

![sweep results](docs/sweep.png)

## What it does

| Stage | Module | Details |
|---|---|---|
| Market data | `market.rs` | Geometric Brownian motion, simulated exactly in log space; seeded and reproducible |
| Signals | `signals.rs` | EMA crossover (trend following) and rolling z-score mean reversion, O(n) with running sums, no look-ahead |
| Accounting | `backtest.rs` | The position decided at bar *t*'s close earns bar *t+1*'s return; every position change pays a proportional cost. Reports total return, annualized Sharpe, max drawdown and trade count |
| Sweeps | `sweep.rs` | Every (strategy, settings, market) triple is independent, so the grid runs on all cores with Rayon |

## Results

The default sweep runs 72 strategy settings (36 crossover, 36 mean reversion) on 200 simulated ten-year markets: 14,400 backtests.

* **A single backtest proves nothing.** On markets with no exploitable pattern, individual backtests still range from a Sharpe of −1.41 to +1.18 by luck alone.
* **Averaged across markets, costs decide the ranking.** Mean Sharpe falls steadily with trades per year. The slow crossovers come out slightly positive only because they stay long a market with upward drift.

That is the point of running thousands of backtests instead of one: it separates a real edge from a lucky draw.

## Usage

```bash
cargo test --release                       # 8 tests: data, signals, accounting, parallel == serial
cargo run --release -- bench               # time the sweep on 1 thread vs all cores
cargo run --release -- sweep --out results.csv
cargo run --release -- equity --fast 20 --slow 100 --out equity.csv
python scripts/plot.py results.csv docs/sweep.png
```

## Testing

The tests check that simulated prices are reproducible and match their target volatility, that the rolling z-score matches a direct calculation, that a position can't profit from the bar it was decided on, that buy-and-hold matches the market exactly, and that the parallel and serial sweeps give identical results.
