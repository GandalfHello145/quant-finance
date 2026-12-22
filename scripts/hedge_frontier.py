"""Reprice fixed-IV hedge schedules on paired paths. Run from the repo root."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from svlab.hedging import simulate_hedge
from svlab.models import HestonParams
from svlab.pricing import heston_call, implied_volatility
from svlab.provenance import random_stream
from svlab.simulation import simulate_heston


def coefficients(free, paid, fee_bp):
    """Pathwise quadratic coefficients, ordered by increasing power."""
    drag = (free - paid) / fee_bp
    return np.column_stack((free**2, -2 * free * drag, drag**2))


def switches(diff, limit=20):
    """Interior simple roots of a difference of two MSE curves."""
    return sorted(z.real for z in np.polynomial.polynomial.polyroots(diff)
                  if np.isreal(z) and 0 < z.real < limit
                  and abs(diff[1] + 2 * diff[2] * z.real) > 1e-12)


def paired_estimates(diff):
    """Evaluate the paired MSE gap and its pointwise SE at fees and simple roots."""
    diff = np.asarray(diff, dtype=float)
    if diff.ndim != 2 or diff.shape[1] != 3 or len(diff) < 2 or not np.isfinite(diff).all():
        raise ValueError("Expected finite quadratic coefficients for at least two paired paths")
    mean = diff.mean(axis=0)
    rows = []
    for kind, fees in [('fixed', (0, 10, 12, 20)), ('root', switches(mean))]:
        for fee in fees:
            values = diff @ [1, fee, fee**2]
            se = values.std(ddof=1) / np.sqrt(len(values))
            slope = mean[1] + 2 * mean[2] * fee
            # Implicit delta method at a simple root, in basis points.
            root_se = se / abs(slope) if kind == 'root' else None
            rows.append((kind, fee, values.mean(), se, slope, root_se))
    return rows


def sample(c, stream):
    s, k, t, r = (c[key] for key in ('spot', 'strike', 'maturity', 'rate'))
    p = HestonParams(**c['params'])
    price = heston_call(s, k, t, r, p, quadrature_order=512)
    vol = implied_volatility(price, s, k, t, r)
    paths = simulate_heston(s, t, r, p, c['hedge_paths'], c['hedge_steps'],
                            random_stream(c['seed'], stream), return_paths=True)
    variance = np.maximum(paths.variance_paths, 0)
    curves = {}
    for every in c['hedge_frequencies']:
        def pnl(bp):
            return simulate_hedge(paths.spot_paths, variance, strike=k, maturity=t,
                                  rate=r, initial_premium=price, strategy='bs',
                                  hedge_vol=vol, hedge_every=every, cost_rate=bp/10000).pnl
        free, paid = pnl(0), pnl(20)
        curves[every] = coefficients(free, paid, 20)
        np.testing.assert_allclose(pnl(7)**2, curves[every] @ [1, 7, 49], atol=1e-9)
    return curves


def main():
    c = json.loads(Path('configs/research.json').read_text())
    mpl.rcParams.update({'svg.hashsalt': 'svlab', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#a1afbb', 'text.color': '#163048'})
    fig, panels = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    x = np.linspace(0, 20, 201)
    powers = np.array([x**0, x, x**2])
    with (open('paper/frontier.csv', 'w', newline='') as file,
          open('paper/paired.csv', 'w', newline='') as paired_file):
        out = csv.writer(file, lineterminator='\n')
        out.writerow(['stream', 'every', 'constant', 'linear', 'quadratic'])
        paired = csv.writer(paired_file, lineterminator='\n')
        paired.writerow(['stream', 'kind', 'fee_bp', 'mse_gap', 'paired_se', 'slope', 'root_se_bp'])
        for idx, stream in enumerate(['hedging/paths', 'hedging/replication']):
            curves = sample(c, stream)
            for every, coeff in curves.items():
                out.writerow([stream, every, *coeff.mean(axis=0)])
            diff = curves[1] - curves[4]
            estimates = paired_estimates(diff)
            roots = [fee for kind, fee, *_ in estimates if kind == 'root']
            print(stream, roots)
            delta = diff.mean(axis=0) @ powers
            se = (diff @ powers).std(axis=0, ddof=1) / np.sqrt(len(diff))
            for row in estimates:
                paired.writerow([stream, *row])
                kind, fee, gap, paired_se, slope, root_se = row
                if kind == 'root':
                    print(f'Root {fee:.6f} bp, slope {slope:.6f}, delta-method SE {root_se:.6f} bp')
                else:
                    print(fee, gap, paired_se)
            if idx == 0:
                for (every, coeff), color in zip(curves.items(), ['#007970','#c84c21','#4262ae','#784b85']):
                    panels[0].plot(x, np.sqrt(coeff.mean(axis=0) @ powers), lw=2.4,
                                   color=color, label=f'{every} step' + ('s' if every > 1 else ''))
                panels[0].legend(frameon=False, ncol=2, loc='center left')
            color = ['#007970', '#c84c21'][idx]
            ax = panels[1]
            ax.fill_between(x, delta-1.96*se, delta+1.96*se, color=color, alpha=.13)
            ax.plot(x, delta, color=color, lw=2, label=['Baseline', 'Replication'][idx])
            ax.scatter(roots, np.zeros(len(roots)), color=color, zorder=5)
    ax.axhline(0, color='#163048', ls='--', lw=1)
    ax.legend(frameon=False, loc='upper left')
    for ax, title, unit in zip(panels, ['A   Hedge error by trading interval', 'B   Every step minus every fourth'],
                              ['Terminal RMSE', 'Paired MSE difference']):
        ax.set(title='', xlabel='One-way fee (basis points)', ylabel=unit, xlim=(0, 20))
        ax.set_title(title, loc='left', fontweight='bold', pad=14)
        ax.grid(axis='y', alpha=.2)
    fig.savefig('paper/frontier.svg', metadata={'Date': None})
    fig.savefig('paper/frontier.png', dpi=180)


if __name__ == '__main__':
    main()
