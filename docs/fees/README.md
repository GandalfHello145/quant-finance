# How often should the hedge be adjusted?

Choose a one-way stock trading fee.

[0 bp](0bp.md) · **10 bp** · [12 bp](12bp.md) · [20 bp](20bp.md)

Trading every step still wins in both samples. In the baseline the margin has fallen below 0.015 currency units. Try 12 bp.

![Difference in terminal hedge error across fees, highlighting 10 bp](10bp.svg)

| Sample at 10 bp | Every step | Every fourth step | Lower error |
|---|---:|---:|---|
| Baseline | 2.5461 | 2.5602 | **Every step** |
| Replication | 2.5726 | 2.6172 | **Every step** |

The table reports root mean squared terminal hedging error (RMSE) per call. Each sample uses 8,192 synthetic Heston paths and 256 time steps. Within a sample, both schedules trade on the same paths with a fixed implied volatility.

[Project](../../README.md) · [Proof and uncertainty](../../paper/article.pdf) · [Curve data](../../paper/frontier.csv)
