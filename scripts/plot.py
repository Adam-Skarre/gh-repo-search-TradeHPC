"""Make the summary figure from `tradehpc sweep` output.

Usage: python scripts/plot.py results.csv docs/sweep.png
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

src, dst = sys.argv[1], sys.argv[2]
df = pd.read_csv(src)
years = 2520 / 252
by_cfg = df.groupby(["strategy", "p1", "p2"]).agg(sharpe=("sharpe", "mean"), trades=("trades", "mean")).reset_index()
lucky = df.sharpe.max()

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
a.hist(df.sharpe, bins=80, color="#2b62b8", alpha=0.85)
a.axvline(0, color="k", lw=1)
a.annotate(f"best single backtest\nSharpe {lucky:.2f}: luck", xy=(lucky, 2), xytext=(lucky - 0.75, 420),
           fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
a.set_title(f"{len(df):,} backtests on random-walk markets", fontsize=11)
a.set_xlabel("annualized Sharpe ratio (after 5 bp costs)")
a.set_ylabel("backtests")

for name, color in [("crossover", "#2b62b8"), ("reversion", "#d94d23")]:
    s = by_cfg[by_cfg.strategy == name]
    b.scatter(s.trades / years, s.sharpe, s=18, color=color, label=f"{name} (each dot = 1 of 36 settings)")
b.axhline(0, color="k", lw=0.8)
b.set_xscale("log")
b.set_xlabel("trades per year")
b.set_ylabel("mean Sharpe over 200 markets")
b.set_title("Averaged out, trading costs decide the ranking", fontsize=11)
b.legend(fontsize=8)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(dst, dpi=160)
print(f"Sharpe range {df.sharpe.min():.2f} to {lucky:.2f}, mean {df.sharpe.mean():.3f}")
