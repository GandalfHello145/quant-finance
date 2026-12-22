"""GitHub prose must not rely on the browser to typeset mathematics."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.check_math import check_prose, check_tree


class MarkdownMathTests(unittest.TestCase):
    def test_math_delimiters_and_bare_commands(self):
        for text in (r'$S_t$', r'$`S_t`$', '$$\nx\n$$', r'\(v_t\)', r'\[v_t\]',
                     r'\operatorname{Var}', r'\begin{aligned}', '```math\nx\n```',
                     '~~~ math\nx\n~~~'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, 'paper'):
                check_prose('guide.md', text)

    def test_prose_and_code(self):
        check_prose('guide.md', '[Study](paper/timing.pdf)\n![Plot](plot.svg)\n'
                    'Use `$HOME` here.\n```sh\necho "$USER"\n```\n')
        with self.assertRaisesRegex(ValueError, 'guide.md:4:'):
            check_prose('guide.md', '~~~sh\necho "$USER"\n~~~\n$S_t$')

    def test_notebook_markdown_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'study.ipynb'
            cells = [{'cell_type': 'code', 'source': ['print("$x$")']},
                     {'cell_type': 'markdown', 'source': ['See the paper.']}]
            path.write_text(json.dumps({'cells': cells}))
            self.assertEqual(check_tree(root), 1)
            cells[1]['source'].append('\n$$x$$')
            path.write_text(json.dumps({'cells': cells}))
            with self.assertRaisesRegex(ValueError, 'study.ipynb cell 2:2:'):
                check_tree(root)
