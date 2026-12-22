"""Regression cases for GitHub's math filter, separate from TeX syntax."""
import unittest

from scripts.check_math import check_commands


class MarkdownMathTests(unittest.TestCase):
    def test_variance_operator(self):
        check_commands('example.md', r'\frac{\mathrm{Var}(P_h)}{N}')
        with self.assertRaisesRegex(ValueError, 'operatorname'):
            check_commands('example.md', r'\frac{\operatorname{Var}(P_h)}{N}')

    def test_unreviewed_commands_in_notebooks(self):
        for command in [r'\operatorname*{argmax}', r'\newcommand{\E}{E}']:
            with self.subTest(command=command), self.assertRaises(ValueError):
                check_commands('example.ipynb', command)
