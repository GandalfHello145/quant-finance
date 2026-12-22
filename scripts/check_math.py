"""Require typeset math in the papers and their exported GitHub excerpts."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'.git', '.venv', '.ipynb_checkpoints', 'build', 'dist', 'artifacts'}
FENCE = re.compile(r'^\s*(`{3,}|~{3,})(.*)$')
MATH = re.compile(
    r'(?<!\\)\$|\\[()\[\]]|\\(?:begin|end|frac|operatorname|mathbb|mathrm|sqrt)\b'
)


def check_prose(location, text):
    """Skip ordinary code examples, but reject GitHub math fences and TeX."""
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
        marker = FENCE.match(line)
        if fence:
            if (marker and marker[1].startswith(fence) and not marker[2].strip()):
                fence = None
            continue
        if marker and not re.match(r'^\s*\{?math\b', marker[2], re.I):
            fence = marker[1]
            continue
        # A GitHub inline formula may have backticks inside its dollars.
        if marker or MATH.search(re.sub(r'`+[^`]*`+', '', line)):
            raise ValueError(f'{location}:{number}: put the formula in a pdfLaTeX '
                             'paper and link the PDF or an exported excerpt')


def check_tree(root):
    count = 0
    for path in sorted(root.rglob('*')):
        if path.suffix not in ('.md', '.ipynb') or not path.is_file():
            continue
        name = path.relative_to(root)
        if SKIP.intersection(name.parts):
            continue
        text = path.read_text(encoding='utf-8')
        if path.suffix == '.md':
            check_prose(name, text)
        else:
            for index, cell in enumerate(json.loads(text)['cells'], 1):
                if cell['cell_type'] == 'markdown':
                    check_prose(f'{name} cell {index}', ''.join(cell['source']))
        count += 1
    return count


if __name__ == '__main__':
    print(f'Checked {check_tree(ROOT)} Markdown files and notebooks for raw math.')
