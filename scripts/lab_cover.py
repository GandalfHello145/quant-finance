"""Draw the GitHub cover from the same implied volatility grid as the lab."""
from pathlib import Path
import csv

root = Path(__file__).resolve().parents[1]
with (root/'web/surface.csv').open() as stream:
    iv = {(int(r['strike']),int(r['months'])):float(r['iv']) for r in csv.DictReader(stream)}
ramp = [(36,81,140),(46,140,197),(89,192,202),(167,214,188),(247,207,128),(243,122,57)]


def color(v):
    u = min(4.999,max(0,(v-.14)/.16*5))
    i = int(u)
    return '#%02x%02x%02x'%tuple(round(a+(b-a)*(u-i)) for a,b in zip(ramp[i],ramp[i+1]))


def pos(k,m,floor=False):
    x,y,z = (k-70)/60,(m-3)/21,(iv[k,m]-.13)/.17
    return (562+411*x+171*y,305+83*x-103*y-(0 if floor else 205*z))


def points(seq):
    return ' '.join('%.1f,%.1f'%pt for pt in seq)


def line(seq,stroke='#91afde',opacity=.26,width=1):
    out.append(f'<polyline points="{points(seq)}" fill="none" stroke="{stroke}" opacity="{opacity}" stroke-width="{width}"/>')


out = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="428" viewBox="0 0 1200 428" role="img">
<title>Volatility Lab. Explore a synthetic Heston volatility surface.</title>
<rect width="1200" height="428" fill="#14181d"/>
<g font-family="Liberation Sans,Arial,sans-serif" fill="#f3f5f7">
<g transform="translate(52 48) scale(1.45)"><path fill="#ff8040" d="M0 5 7 5 12 23 5 23Z M8 23 15 23 23 1 16 1Z M17 23 24 23 31 5 24 5Z"/></g>
<text x="113" y="78" font-size="35" font-weight="bold" letter-spacing="-1">Volatility Lab</text>
<text x="52" y="136" font-size="25">Heston pricing and model risk</text>
<line x1="52" y1="167" x2="462" y2="167" stroke="#42474f"/>
<g font-family="Liberation Mono,monospace" font-size="21" fill="#bcc5cf">
<text x="52" y="210">Strike</text><text x="462" y="210" text-anchor="end" fill="#ffffff">100.00</text>
<text x="52" y="248">Maturity</text><text x="462" y="248" text-anchor="end" fill="#ffffff">12 months</text>
<text x="52" y="286">Implied volatility</text><text x="462" y="286" text-anchor="end" fill="#ff8b4b">18.52%</text></g>
<line x1="52" y1="312" x2="462" y2="312" stroke="#42474f"/>
<text x="52" y="375" fill="#92d5ec" font-size="22">Open interactive research</text>
<text x="1140" y="48" text-anchor="end" fill="#b1bac1" font-size="17">European call · Synthetic data</text>''']
for k in range(70,131,5):
    line([pos(k,m,True) for m in (3,24)])
for m in range(3,25,3):
    line([pos(k,m,True) for k in (70,130)])
for m in range(24,3,-1):
    for k in range(70,130,2):
        c=color((iv[k,m]+iv[k+2,m-1])/2)
        pts=points([pos(k,m),pos(k+2,m),pos(k+2,m-1),pos(k,m-1)])
        out.append(f'<polygon points="{pts}" fill="{c}" stroke="{c}" stroke-width="1"/>')
for k in range(70,131,2):
    line([pos(k,m) for m in range(3,25)], '#091d3d', .46)
for m in range(3,25):
    line([pos(k,m) for k in range(70,131,2)], '#091d3d', .46)
line([pos(100,m) for m in range(3,25)],'white',.96,2)
line([pos(k,12) for k in range(70,131)],'white',.96,2)
x,y=pos(100,12)
out.append(f'''<circle cx="{x}" cy="{y}" r="7" stroke="white" stroke-width="3" fill="#152841"/>
<rect x="{x-48}" y="{y-57}" width="96" height="37" rx="2" fill="#0c1116"/>
<text x="{x}" y="{y-32}" font-size="19" text-anchor="middle">{iv[100,12]:.2%}</text>
<g fill="#c6d6ef" font-size="17"><text x="710" y="385">Strike</text>
<text x="1045" y="366">Maturity</text></g></g></svg>''')
(root/'lab/cover.svg').write_text('\n'.join(out)+'\n')
