# How often should the hedge be adjusted?

Choose a one-way stock trading fee.

**0 bp** · [10 bp](README.md) · [12 bp](12bp.md) · [20 bp](20bp.md)

With free trading, rebalancing every step gives the smaller error in both samples. Try 10 bp to see how quickly the gap narrows.

![Difference in terminal hedge error across fees, highlighting 0 bp](0bp.svg)

| Sample at 0 bp | Every step | Every fourth step | Lower error |
|---|---:|---:|---|
| Baseline | 2.3686 | 2.4913 | **Every step** |
| Replication | 2.3944 | 2.5487 | **Every step** |

The table reports root mean squared terminal hedging error (RMSE) per call. Each sample uses 8,192 synthetic Heston paths and 256 time steps. Within a sample, both schedules trade on the same paths with a fixed implied volatility.

[Project](../../README.md) · [Proof and uncertainty](../../paper/article.pdf) · [Curve data](../../paper/frontier.csv)
