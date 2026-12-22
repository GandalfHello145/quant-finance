"""Compile each math fragment in a standard AMS article context."""
import json
from pathlib import Path
import re
import subprocess
import tempfile


def fragments():
    for path in [Path('README.md'), *sorted(Path('docs').rglob('*.md'))]:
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
    lines = [r'\documentclass{article}\usepackage{amsmath,amssymb}\begin{document}']
    for i, (path, display, formula) in enumerate(fragments(), 1):
        if re.search(r'<[a-zA-Z]', formula):
            raise ValueError(f'HTML-like comparison in {path}: {formula}')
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
