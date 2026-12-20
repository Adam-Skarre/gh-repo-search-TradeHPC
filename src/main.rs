use clap::{Parser, Subcommand};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;
use tradehpc::{backtest, market, sweep};

#[derive(Parser)]
#[command(name = "tradehpc", about = "A parallel backtesting engine for systematic trading signals")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Backtest every strategy in the grid on many simulated markets and write results.csv.
    Sweep {
        #[arg(long, default_value_t = 200)]
        markets: u64,
        #[arg(long, default_value_t = 2520)]
        bars: usize,
        #[arg(long, default_value_t = 5.0)]
        cost_bps: f64,
        #[arg(long, default_value = "results.csv")]
        out: String,
    },
    /// Time the same sweep on one thread and on all cores.
    Bench {
        #[arg(long, default_value_t = 200)]
        markets: u64,
        #[arg(long, default_value_t = 2520)]
        bars: usize,
    },
    /// Write one strategy's equity curve to a CSV, for plotting.
    Equity {
        #[arg(long, default_value_t = 20)]
        fast: usize,
        #[arg(long, default_value_t = 100)]
        slow: usize,
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long, default_value_t = 2520)]
        bars: usize,
        #[arg(long, default_value = "equity.csv")]
        out: String,
    },
}

fn main() -> std::io::Result<()> {
    let params = market::MarketParams::default();
    match Cli::parse().command {
        Command::Sweep { markets, bars, cost_bps, out } => {
            let grid = sweep::default_grid();
            let seeds: Vec<u64> = (0..markets).collect();
            let t = Instant::now();
            let rows = sweep::run(&grid, &seeds, bars, params, cost_bps, true);
            let secs = t.elapsed().as_secs_f64();
            let mut w = BufWriter::new(File::create(&out)?);
            writeln!(w, "strategy,p1,p2,seed,total_return,sharpe,max_drawdown,trades")?;
            for r in &rows {
                let m = r.metrics;
                writeln!(w, "{},{},{:.6},{:.4},{:.6},{}", r.strategy.label(), r.seed, m.total_return, m.sharpe, m.max_drawdown, m.trades)?;
            }
            println!("{} backtests x {} bars in {:.2}s -> {}", rows.len(), bars, secs, out);
        }
        Command::Bench { markets, bars } => {
            let grid = sweep::default_grid();
            let seeds: Vec<u64> = (0..markets).collect();
            let bar_count = (grid.len() as f64) * (markets as f64) * (bars as f64);
            let time = |parallel| {
                let t = Instant::now();
                let rows = sweep::run(&grid, &seeds, bars, params, 5.0, parallel);
                std::hint::black_box(rows);
                t.elapsed().as_secs_f64()
            };
            time(true); // warm up
            let serial = time(false);
            let par = time(true);
            println!("backtests:       {}", grid.len() as u64 * markets);
            println!("bars processed:  {:.0}", bar_count);
            println!("1 thread:        {:.3}s  ({:.1}M bars/s)", serial, bar_count / serial / 1e6);
            println!("{} threads:       {:.3}s  ({:.1}M bars/s)", rayon::current_num_threads(), par, bar_count / par / 1e6);
            println!("speedup:         {:.2}x", serial / par);
        }
        Command::Equity { fast, slow, seed, bars, out } => {
            let prices = market::gbm_prices(bars, params, seed);
            let pos = sweep::Strategy::Crossover { fast, slow }.positions(&prices);
            let (eq, m) = backtest::run(&prices, &pos, 5.0, params.bars_per_year);
            let mut w = BufWriter::new(File::create(&out)?);
            writeln!(w, "bar,price,position,equity")?;
            for i in 0..bars {
                writeln!(w, "{},{:.4},{},{:.6}", i, prices[i], pos[i], eq[i])?;
            }
            println!("{:?} -> {}", m, out);
        }
    }
    Ok(())
}
