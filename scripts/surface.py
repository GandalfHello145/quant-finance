"""Price calls at monthly maturities from 3 to 24 months on a unit strike grid."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'research' / 'baseline'
GRID = ROOT / 'research' / 'surface.csv'


def generate_grid():
    import numpy as np
    from svlab.models import HestonParams
    from svlab.pricing import heston_call, implied_volatility

    conf = json.loads((BASE / 'configuration.json').read_text())
    p = HestonParams(**conf['params'])
    spot, rate = conf['spot'], conf['rate']
    strikes = np.arange(70, 131)
    with GRID.open('w') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['strike', 'months', 'call', 'iv'])
        for month in range(3, 25):
            t = month / 12
            prices = heston_call(spot, strikes, t, rate, p, quadrature_order=512)
            for k, price in zip(strikes, prices):
                vol = implied_volatility(price, spot, float(k), t, rate)
                writer.writerow([k, month, f'{price:.10f}', f'{vol:.10f}'])


if __name__ == '__main__':
    generate_grid()
