"""Typeset selected equations and the article figure for GitHub.

Use pdfLaTeX with the paper's preamble. Paths preserve Computer Modern and
the TikZ linework without browser fonts. The source check needs only Python.
"""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper'
OUTPUT = PAPER / 'excerpts'


def selections():
    article = (PAPER / 'article.tex').read_text()
    theory = (PAPER / 'foundations.tex').read_text()
    preamble = article.split(r'\begin{document}')[0]

    def equation(label):
        start = r'\begin{equation}\label{eq:' + label + '}'
        return article.split(start)[1].split(r'\end{equation}')[0].strip()

    plot = re.search(r'\\begin{tikzpicture}.*?\\end{tikzpicture}', article, re.S)[0]
    proof = theory.split('Proposition 8.1 ')[1].split(r'\[')[1].split(r'\]')[0]
    return preamble, {
        'heston': r'\[' + equation('heston') + r'\]',
        'hedge': r'\[' + equation('quadratic') + r'\]',
        'comparison': plot,
        'sampling': r'\[' + proof.strip() + r'\]',
    }


def timing_selections():
    article = (PAPER / 'timing.tex').read_text()
    preamble = article.split(r'\begin{document}')[0]
    start = r'\begin{equation}\label{eq:range}'
    formula = article.split(start)[1].split(r'\end{equation}')[0].strip()
    bounds, phase = re.findall(r'\\begin{tikzpicture}.*?\\end{tikzpicture}', article, re.S)
    return preamble, {'range': r'\[' + formula + r'\]', 'bounds': bounds, 'phase': phase}


def stamp(preamble, body):
    return hashlib.sha256((preamble + body).encode()).hexdigest()


def check(preamble, excerpts):
    readme = ((ROOT / 'README.md').read_text()
              + (ROOT / 'docs/constant-fees.md').read_text())
    for name, body in excerpts.items():
        for theme in ['light', 'dark']:
            file = OUTPUT / f'{name}-{theme}.svg'
            svg = ET.parse(file).getroot()
            if (file.relative_to(ROOT).as_posix() not in readme
                    or svg.get('data-source') != stamp(preamble, body)
                    or not svg.findall('.//{*}path')):
                raise ValueError(f'Check {file} and rebuild with make excerpts')


def export(page, name, digest):
    import pymupdf as pdf
    ink = pdf.Rect()
    for kind, rect, *_ in page.get_bboxlog():
        if kind in {'fill-text', 'fill-path', 'stroke-path'}:
            ink |= pdf.Rect(rect)
    if ink.is_empty or not page.rect.contains(ink):
        raise ValueError(f'Invalid crop for {name}')
    page.set_cropbox(ink + (-4, -4, 4, 4))
    svg = page.get_svg_image(matrix=pdf.Matrix(1.75, 1.75), text_as_path=True)
    tag, body = svg.split('>', 1)
    for theme, bg, fg in [('light', '#ffffff', '#1f2328'), ('dark', '#0d1117', '#f0f3f6')]:
        # Each version has its own background so a manual theme override is legible.
        def colour(match):
            weight = int(match[1], 16) / 255
            rgb = [round((1-weight)*int(fg[i:i+2],16) + weight*int(bg[i:i+2],16))
                   for i in [1,3,5]]
            return '#' + bytes(rgb).hex()

        # The TeX drawing is monochrome. Preserve grey ticks and grid lines.
        content = re.sub(r'#([0-9a-fA-F]{2})\1\1(?=")', colour, body)
        frame = (f'{tag} data-source="{digest}" fill="{fg}">\n'
                 f'<rect width="100%" height="100%" fill="{bg}"/>')
        (OUTPUT / f'{name}-{theme}.svg').write_text(frame + content)


def build(preamble, excerpts):
    import pymupdf as pdf
    pages = '\n\\clearpage\n'.join(excerpts.values())
    source = (preamble + r'\pagestyle{empty}\begin{document}' + '\n'
              + pages + '\n' + r'\end{document}')
    OUTPUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        Path(work, 'excerpts.tex').write_text(source)
        subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error',
                        '-no-shell-escape', 'excerpts.tex'], cwd=work, check=True)
        with pdf.open(Path(work, 'excerpts.pdf')) as doc:
            for page, (name, body) in zip(doc, excerpts.items(), strict=True):
                export(page, name, stamp(preamble, body))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    only_check = parser.parse_args().check
    for preamble, excerpts in (selections(), timing_selections()):
        if not only_check:
            build(preamble, excerpts)
        check(preamble, excerpts)
