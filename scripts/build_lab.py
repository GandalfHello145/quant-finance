"""Bundle the lab into one offline HTML file. Regenerate the dense grid on request."""
import argparse
import base64
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'research' / 'baseline'
WEB = ROOT / 'web'
GRID = WEB / 'surface.csv'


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


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def bundle():
    def numeric(path, fields):
        return [[float(r[k]) for k in fields.split()] for r in rows(path)]

    data = {
        'grid': numeric(GRID, 'strike months call iv'),
        'fees': numeric(ROOT / 'paper/frontier.csv', 'every constant linear quadratic'),
        'sampling': numeric(BASE / 'estimators.csv', 'estimate ci_low ci_high standard_error n_independent'),
        'steps': numeric(BASE / 'time_convergence.csv', 'steps estimate ci_low ci_high standard_error'),
        'cal': numeric(BASE / 'quote_sensitivity.csv', 'kappa theta xi rho v0 training_rmse clean_holdout_rmse'),
        'ref': json.loads((BASE / 'results.json').read_text())['benchmark']['fourier_price'],
    }
    text = (WEB / 'index.html').read_text()
    fonts = WEB / "fonts"
    license_text = "\n".join(f.read_text() for f in sorted(fonts.glob("*.txt")))
    css = "/*\n" + license_text + "*/\n"
    for file in sorted(fonts.glob("*.woff")):
        font = base64.b64encode(file.read_bytes()).decode()
        css += (f"@font-face{{font-family:{file.stem};font-display:swap;"
                f"src:url(data:font/woff;base64,{font}) format('woff')}}\n")
    css += (WEB / 'style.css').read_text()
    for tag, content in [('CSS', css),
                         ('DATA', json.dumps(data, allow_nan=False, separators=(',', ':'))),
                         ('JS', (WEB / 'app.js').read_text())]:
        assert text.count('/*' + tag + '*/') == 1
        text = text.replace('/*' + tag + '*/', content)
    return text


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', action='store_true', help='reprice all 1,342 contracts')
    if parser.parse_args().grid:
        generate_grid()
    (ROOT / 'lab/index.html').write_text(bundle())
