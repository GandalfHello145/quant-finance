"""Compile all math fragments with pdfLaTeX or emit them for MathJax."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile


# GitHub filters macros before MathJax parses a formula. Keep a small,
# explicit vocabulary for Markdown and notebook prose. Native TeX sources
# for the two PDFs are compiled separately with the full AMS packages.
MARKDOWN_COMMANDS = frozenset("""
Delta Phi Pi Sigma alpha approx bar begin beta big cdot cdots delta displaystyle
ell end eta exp frac gamma geq in inf infty int kappa lambda langle lceil ldots
left leq lfloor log mathbb mathbf mathcal mathrm mathsf max mid min mu nabla ne
overline partial perp phi pi pm qquad quad rangle rceil rfloor rho right sigma sim
sqrt sum tau text tfrac theta times uparrow varepsilon widehat widetilde xi
""".split())


def check_commands(path, formula):
    unknown = set(re.findall(r'\\([A-Za-z]+)', formula)) - MARKDOWN_COMMANDS
    if unknown:
        commands = ', '.join(sorted(unknown))
        raise ValueError(f'{path}: unsupported GitHub math command(s): {commands}\n{formula}')


def fragments():
    for path in sorted(Path('.').rglob('*.md')):
        if set(path.parts) & {'.git', '.venv', 'build', 'artifacts', 'node_modules'}:
            continue
        text = path.read_text()
        fence = chr(96) * 3
        pattern = fence + r'math\n(.*?)\n' + fence
        for match in re.finditer(pattern, text, re.S):
            yield path, True, match[1]
        text = re.sub(pattern, '', text, flags=re.S)
        inline = r'\$\x60([^\n\x60]+)\x60\$'
        if '$' in re.sub(inline, '', text) or fence + 'math' in text:
            raise ValueError(f'Check math delimiters in {path}')
        for formula in re.findall(inline, text):
            yield path, False, formula
    for path in sorted(Path('notebooks').glob('*.ipynb')):
        for cell in json.loads(path.read_text())['cells']:
            if cell['cell_type'] == 'markdown':
                source = ''.join(cell['source'])
                pattern = r'(\${1,2})([^$]+)\1'
                if '$' in re.sub(pattern, '', source):
                    raise ValueError(f'Check dollar signs in {path}')
                for sep, formula in re.findall(pattern, source):
                    yield path, len(sep) == 2, formula


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true',
                        help='send the same formulas to scripts/check_math.cjs')
    args = parser.parse_args()
    formulas = list(fragments())
    if not formulas:
        raise ValueError('No math expressions found')
    for path, _, formula in formulas:
        check_commands(path, formula)
        if not formula.strip():
            raise ValueError(f'Empty math expression in {path}')
        if re.search(r'<[a-zA-Z]', formula):
            raise ValueError(f'HTML-like comparison in {path}: {formula}')
    if args.json:
        print(json.dumps([dict(path=str(path), display=display, formula=formula)
                          for path, display, formula in formulas]))
        return
    lines = [r'\documentclass{article}\usepackage{amsmath,amssymb}\begin{document}']
    for i, (path, display, formula) in enumerate(formulas, 1):
        left, right = (r'\[', r'\]') if display else (r'\(', r'\)')
        lines.append(r'\typeout{' + str(path) + f' expression {i}' + '}'
                     + left + formula + right + r'\par')
    lines.append(r'\end{document}')
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, 'check.tex').write_text('\n'.join(lines))
        run = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error',
                              '-no-shell-escape', 'check.tex'], cwd=tmp,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if run.returncode:
            raise SystemExit(run.stdout[-1500:].decode(errors='replace'))
    print(f'Compiled {len(lines)-2} expressions.')


if __name__ == '__main__':
    main()
