"""Rebuild the four GitHub fee comparisons from paper/frontier.csv."""

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "fees"
PAGES = {0: "0bp.md", 10: "README.md", 12: "12bp.md", 20: "20bp.md"}
RUNS = [
    ("hedging/paths", "Baseline", "#2556db"),
    ("hedging/replication", "Replication", "#008e83"),
]
NOTES = {
    0: "With free trading, rebalancing every step gives the smaller error in both samples. Try 10 bp to see how quickly the gap narrows.",
    10: "Trading every step still wins in both samples. In the baseline the margin has fallen below 0.015 currency units. Try 12 bp.",
    12: "The two samples disagree. The baseline favors trading every fourth step and the replication favors every step. This fee lies between their fitted crossovers.",
    20: "With the highest fee in this study, trading every fourth step gives the smaller error in both samples. Compare this with free trading at 0 bp.",
}


def load_curves():
    with (ROOT / "paper" / "frontier.csv").open(newline="") as file:
        return {(r["stream"], int(r["every"])): tuple(float(r[k]) for k in
                ("constant", "linear", "quadratic")) for r in csv.DictReader(file)}


def errors(curves, stream, fee):
    def rmse(interval):
        a, b, c = curves[stream, interval]
        return math.sqrt(a + fee * (b + fee * c))

    return rmse(1), rmse(4)


def chart(curves, fee):
    def x(bp):
        return 84 + 24 * bp

    def y(diff):
        return 201 - 550 * diff

    def gap(stream, bp):
        one, four = errors(curves, stream, bp)
        return one - four

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="768" height="416" viewBox="0 0 768 416" role="img">',
        f'<title>Terminal RMSE difference for two samples at a {fee} bp fee</title>',
        '<desc>Positive values favor less frequent hedging. Negative values favor trading every step.</desc>',
        '<rect width="768" height="416" fill="#ffffff"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#102741">',
        '<text x="24" y="34" font-size="23" font-weight="bold">Terminal RMSE difference</text>',
        '<text x="24" y="59" font-size="15" fill="#475e76">Every step minus every fourth step, in currency units</text>',
        f'<text x="742" y="39" text-anchor="end" font-size="23" font-weight="bold">{fee} bp</text>',
        '<rect x="84" y="91" width="480" height="110" fill="#f3f6fb"/>',
        '<rect x="84" y="201" width="480" height="110" fill="#f7fafb"/>',
    ]
    for tick in (-.2, -.1, 0, .1, .2):
        color = "#a0b2c7" if tick == 0 else "#dce5ee"
        label = f"{tick:+.2f}" if tick else "0"
        svg += [
            f'<path d="M84 {y(tick)} H564" stroke="{color}" stroke-width="1.5"/>',
            f'<text x="72" y="{y(tick)+5}" font-size="15" text-anchor="end" fill="#475e76">{label}</text>',
        ]
    for tick in range(0, 21, 5):
        svg.append(f'<text x="{x(tick)}" y="334" font-size="15" text-anchor="middle" fill="#475e76">{tick}</text>')
    svg += [
        '<text x="324" y="356" text-anchor="middle" font-size="15" fill="#475e76">One-way fee in basis points</text>',
        f'<path d="M{x(fee)} 85 V315" stroke="#102741" stroke-width="1.5" stroke-dasharray="4 4"/>',
        '<text x="586" y="144" font-size="16" font-weight="bold">Every fourth step</text>',
        '<text x="586" y="165" font-size="15" fill="#475e76">has lower error</text>',
        '<text x="586" y="252" font-size="16" font-weight="bold">Every step</text>',
        '<text x="586" y="273" font-size="15" fill="#475e76">has lower error</text>',
    ]
    for i, (stream, name, color) in enumerate(RUNS):
        points = " ".join(f"{x(b/4):g},{y(gap(stream, b/4)):.2f}" for b in range(81))
        diff = gap(stream, fee)
        key = 104 + i * 307
        dash = ' stroke-dasharray="9 5"' if i else ""
        svg += [
            f'<polyline points="{points}" stroke="{color}" stroke-width="3.5" fill="none"{dash}/>',
            f'<circle cx="{x(fee)}" cy="{y(diff):.2f}" r="6.5" stroke="#fff" stroke-width="2.5" fill="{color}"/>',
            f'<path d="M{key} 390 h42" stroke="{color}" stroke-width="4"{dash}/>',
            f'<text x="{key+54}" y="396" font-size="17">{name}</text>',
            f'<text x="{key+235}" y="396" font-size="18" text-anchor="end" font-weight="bold">{diff:+.4f}</text>',
        ]
    return "\n".join(svg + ["</g></svg>", ""])


def page(curves, fee):
    nav = " · ".join(f"**{b} bp**" if b == fee else f"[{b} bp]({path})"
                     for b, path in PAGES.items())
    lines = [
        "# How often should the hedge be adjusted?",
        "",
        "Choose a one-way stock trading fee.",
        "",
        f"{nav}",
        "",
        NOTES[fee],
        "",
        f"![Difference in terminal hedge error across fees, highlighting {fee} bp]({fee}bp.svg)",
        "",
        f"| Sample at {fee} bp | Every step | Every fourth step | Lower error |",
        "|---|---:|---:|---|",
    ]
    for stream, name, _ in RUNS:
        one, four = errors(curves, stream, fee)
        winner = "Every step" if one < four else "Every fourth step" if four < one else "Tie"
        lines.append(f"| {name} | {one:.4f} | {four:.4f} | **{winner}** |")
    lines += [
        "",
        "The table reports root mean squared terminal hedging error (RMSE) per call. Each sample uses 8,192 synthetic Heston paths and 256 time steps. Within a sample, both schedules trade on the same paths with a fixed implied volatility.",
        "",
        "[Project](../../README.md) · [Proof and uncertainty](../../paper/article.pdf) · [Curve data](../../paper/frontier.csv)",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    coefficients = load_curves()
    OUT.mkdir(parents=True, exist_ok=True)
    for bp, filename in PAGES.items():
        (OUT / filename).write_text(page(coefficients, bp), encoding="utf-8")
        (OUT / f"{bp}bp.svg").write_text(chart(coefficients, bp), encoding="utf-8")
