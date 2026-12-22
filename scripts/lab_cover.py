"""Draw the GitHub cover from the same implied volatility grid as the lab."""
from pathlib import Path
import csv

root = Path(__file__).resolve().parents[1]
with (root/'web/surface.csv').open() as stream:
    iv = {(int(r['strike']),int(r['months'])):float(r['iv']) for r in csv.DictReader(stream)}
ramp = [(79,64,209),(40,102,246),(23,159,221),(19,188,187),(120,217,147),(243,223,99)]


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
<defs><radialGradient id="bg" cx=".78" cy=".2" r=".75"><stop stop-color="#1b3968"/><stop offset="1" stop-color="#0b1933"/></radialGradient></defs>
<rect width="1200" height="428" rx="18" fill="url(#bg)"/>
<g font-family="DejaVu Sans,sans-serif" fill="#ffffff">
<path d="M56 59q10-18 20 0t20-8M56 67q10-18 20 0t20-8M56 75q10-18 20 0t20-8" fill="none" stroke="#77e6db" stroke-width="2.7"/>
<text x="113" y="71" font-size="18" font-weight="bold" letter-spacing="3">VOLATILITY LAB</text>
<g font-size="64" letter-spacing="-2" font-family="Liberation Serif,Georgia,serif">
<text x="52" y="166">Stochastic volatility</text>
<text x="52" y="238" fill="#86eee2" font-style="italic">in practice</text></g>
<text x="56" y="284" fill="#cfdef4" font-size="20">Pricing, hedging and model risk under Heston</text>
<rect x="55" y="326" width="280" height="56" rx="11" fill="#edfafc"/>
<text x="195" y="361" fill="#122849" text-anchor="middle" font-size="20" font-weight="bold">Open interactive lab</text>
<text x="1140" y="55" text-anchor="end" fill="#bdd5f3" font-size="16" letter-spacing="2">IMPLIED VOLATILITY</text>''']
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
<rect x="{x-48}" y="{y-57}" width="96" height="37" rx="7" fill="#0c1a34"/>
<text x="{x}" y="{y-32}" font-size="19" text-anchor="middle">{iv[100,12]:.2%}</text>
<g fill="#c6d6ef" font-size="17"><text x="710" y="385">Strike</text>
<text x="1045" y="366">Maturity</text></g></g></svg>''')
(root/'lab/cover.svg').write_text('\n'.join(out)+'\n')
