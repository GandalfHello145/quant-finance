import importlib.util
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_markdown_math.py"
SPEC = importlib.util.spec_from_file_location("check_markdown_math", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Cannot load Markdown math checker from {SCRIPT}")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
check_text = MODULE.check_text
check_document = MODULE.check_document
rendered_documents = MODULE.rendered_documents


def _notebook(cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cells": cells,
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


class MarkdownMathTests(unittest.TestCase):
    def test_github_math_is_accepted(self) -> None:
        text = r"""A causal value $x_t$ is observed before the decision.

```math
x_{t+1} = x_t + \varepsilon_{t+1}.
```
"""
        self.assertEqual(check_text(Path("valid.md"), text), [])

    def test_balanced_tex_structures_are_accepted(self) -> None:
        text = r"""```math
\left\{
\begin{matrix}
1 & 2 \\
3 & 4
\end{matrix}
\right\}
```
"""
        self.assertEqual(check_text(Path("structures.md"), text), [])

    def test_legacy_inline_delimiters_are_rejected(self) -> None:
        issues = check_text(Path("legacy.md"), r"A value \(x_t\) is observed.")
        self.assertEqual(len(issues), 2)
        self.assertTrue(
            all("unsupported Markdown math delimiter" in issue.message for issue in issues)
        )

    def test_unclosed_math_fence_is_rejected(self) -> None:
        issues = check_text(Path("display.md"), "```math\nx_t = 1\n")
        self.assertEqual([issue.message for issue in issues], ["unclosed fenced ```math block"])

    def test_multiline_dollar_display_is_rejected(self) -> None:
        issues = check_text(Path("display.md"), "$$\nx_t = 1\n$$\n")
        self.assertEqual(len(issues), 2)
        self.assertTrue(all("use a fenced ```math block" in issue.message for issue in issues))

    def test_inline_math_must_close_on_the_same_line(self) -> None:
        issues = check_text(Path("inline.md"), "The value is $x_t.\n")
        self.assertEqual(
            [issue.message for issue in issues],
            ["inline math must open and close with $ on the same line"],
        )

    def test_escaped_dollars_use_backslash_parity(self) -> None:
        self.assertEqual(check_text(Path("literal.md"), r"A literal \$5 value."), [])
        issues = check_text(Path("parity.md"), "An opening \\\\$x without a close.")
        self.assertEqual(
            [issue.message for issue in issues],
            ["inline math must open and close with $ on the same line"],
        )

    def test_nested_dollar_in_math_fence_is_rejected(self) -> None:
        issues = check_text(Path("nested.md"), "```math\nx $ y\n```\n")
        self.assertEqual(
            [issue.message for issue in issues],
            ["do not nest $ delimiters inside a fenced ```math block"],
        )

    def test_code_examples_are_not_interpreted_as_math(self) -> None:
        text = """Use `\\(legacy\\)` only when documenting a migration.

```text
\\(literal example\\)
$$
```
"""
        self.assertEqual(check_text(Path("code.md"), text), [])

    def test_fence_closes_only_with_whitespace_after_marker(self) -> None:
        text = """```text
```not-a-closing-fence
\\(literal example\\)
```
"""
        self.assertEqual(check_text(Path("fence.md"), text), [])

    def test_unclosed_and_multiline_inline_code_are_rejected(self) -> None:
        issues = check_text(Path("code.md"), "An `unclosed code span.\n")
        self.assertEqual(
            [issue.message for issue in issues],
            ["repository policy requires inline code spans to close on the same line"],
        )
        multiline = check_text(Path("multiline.md"), "`first line\nsecond line`\n")
        self.assertGreaterEqual(len(multiline), 1)
        self.assertTrue(
            all(
                "repository policy requires inline code spans" in issue.message
                for issue in multiline
            )
        )

    def test_unbalanced_tex_braces_are_rejected(self) -> None:
        issues = check_text(Path("brace.md"), r"A value $\frac{1}{2$ is broken.")
        self.assertTrue(any("unclosed TeX brace" in issue.message for issue in issues))
        closing = check_text(Path("brace.md"), r"A value $x}$ is broken.")
        self.assertTrue(any("unmatched closing TeX brace" in issue.message for issue in closing))
        fenced = check_text(Path("brace.md"), "```math\n\\frac{1}{2\n```\n")
        self.assertTrue(any("unclosed TeX brace" in issue.message for issue in fenced))

    def test_unbalanced_left_right_are_rejected(self) -> None:
        left = check_text(Path("left.md"), r"A value $\left(x$ is broken.")
        self.assertTrue(any("no matching '\\right'" in issue.message for issue in left))
        right = check_text(Path("right.md"), r"A value $x\right)$ is broken.")
        self.assertTrue(any("no preceding '\\left'" in issue.message for issue in right))

    def test_unbalanced_and_mismatched_environments_are_rejected(self) -> None:
        unclosed = check_text(Path("environment.md"), r"$\begin{matrix}1&2$")
        self.assertTrue(any("unclosed TeX environment 'matrix'" in i.message for i in unclosed))
        mismatch = check_text(
            Path("environment.md"),
            r"$\begin{matrix}1&2\end{cases}$",
        )
        self.assertTrue(any("closed as 'cases'" in issue.message for issue in mismatch))

    def test_macro_definition_and_input_commands_are_rejected(self) -> None:
        definitions = check_text(Path("macro.md"), r"A value $\def\x{1}\x$ is unsafe.")
        self.assertTrue(any("command '\\def'" in issue.message for issue in definitions))
        inputs = check_text(Path("input.md"), r"A value $\input{secret}$ is unsafe.")
        self.assertTrue(any("command '\\input'" in issue.message for issue in inputs))

    def test_document_environments_remain_rejected(self) -> None:
        issues = check_text(
            Path("align.md"),
            r"$\begin{align}x&=1\end{align}$",
        )
        self.assertTrue(any("environment '\\begin{align}'" in i.message for i in issues))

    def test_raw_pipe_inside_table_math_is_rejected(self) -> None:
        text = """| Symbol | Meaning |
|---|---|
| $|x|$ | absolute value |
"""
        issues = check_text(Path("table.md"), text)
        self.assertTrue(any("raw '|' inside table-cell math" in i.message for i in issues))
        safe = """| Symbol | Meaning |
|---|---|
| $\\lvert x\\rvert$ | absolute value |
"""
        self.assertEqual(check_text(Path("table.md"), safe), [])

    def test_notebook_markdown_cells_are_checked(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "study.ipynb"
            path.write_text(
                json.dumps(
                    _notebook(
                        [
                            {
                                "cell_type": "markdown",
                                "metadata": {},
                                "source": [r"Legacy \(x_t\)."],
                            },
                            {
                                "cell_type": "code",
                                "execution_count": None,
                                "metadata": {},
                                "outputs": [],
                                "source": [r"literal = r'\(x_t\)'"],
                            },
                        ]
                    )
                ),
                encoding="utf-8",
            )
            issues = check_document(path)
        self.assertEqual(len(issues), 2)
        self.assertTrue(all("notebook cell 1" in issue.message for issue in issues))

    def test_notebook_markdown_and_latex_outputs_are_checked(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "outputs.ipynb"
            path.write_text(
                json.dumps(
                    _notebook(
                        [
                            {
                                "cell_type": "code",
                                "execution_count": 1,
                                "metadata": {},
                                "outputs": [
                                    {
                                        "output_type": "display_data",
                                        "metadata": {},
                                        "data": {
                                            "text/markdown": "An unclosed value $x.",
                                            "text/latex": r"\frac{1}{2",
                                        },
                                    }
                                ],
                                "source": [],
                            }
                        ]
                    )
                ),
                encoding="utf-8",
            )
            issues = check_document(path)
        self.assertTrue(any("output 1 text/markdown" in issue.message for issue in issues))
        self.assertTrue(any("output 1 text/latex" in issue.message for issue in issues))
        self.assertTrue(any("unclosed TeX brace" in issue.message for issue in issues))

    def test_notebook_schema_errors_are_reported(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.ipynb"
            path.write_text(
                json.dumps(
                    {
                        "cells": "not-an-array",
                        "metadata": [],
                        "nbformat": "four",
                        "nbformat_minor": None,
                    }
                ),
                encoding="utf-8",
            )
            issues = check_document(path)
        messages = [issue.message for issue in issues]
        self.assertTrue(any("nbformat must be an integer" in message for message in messages))
        self.assertTrue(any("metadata must be a JSON object" in message for message in messages))
        self.assertTrue(any("cells must be a JSON array" in message for message in messages))

    def test_notebook_payload_schema_errors_are_reported(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid-payload.ipynb"
            path.write_text(
                json.dumps(
                    _notebook(
                        [
                            {
                                "cell_type": "code",
                                "execution_count": None,
                                "metadata": {},
                                "outputs": [
                                    {
                                        "output_type": "display_data",
                                        "metadata": {},
                                        "data": {"text/markdown": ["valid", 1]},
                                    }
                                ],
                                "source": [],
                            }
                        ]
                    )
                ),
                encoding="utf-8",
            )
            issues = check_document(path)
        self.assertTrue(any("payload must be a string" in issue.message for issue in issues))

    def test_repository_rendered_documents_pass(self) -> None:
        files = rendered_documents([ROOT])
        issues = [issue for path in files for issue in check_document(path)]
        self.assertEqual(issues, [])


if __name__ == "__main__":
    unittest.main()
