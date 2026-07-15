#!/usr/bin/env python3
"""Validate Markdown mathematics against the repository's GitHub/MkDocs conventions."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

EXCLUDED_DIRECTORIES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "artifacts",
    "build",
    "dist",
    "site",
}

LEGACY_DELIMITERS = {
    r"\(": "replace \\( with $",
    r"\)": "replace \\) with $",
    r"\[": "replace \\[ with a fenced ```math block",
    r"\]": "replace \\] with a fenced ```math block",
}

UNSUPPORTED_ENVIRONMENTS = {
    "align",
    "align*",
    "displaymath",
    "equation",
    "equation*",
    "gather",
    "gather*",
    "multline",
    "multline*",
}
FORBIDDEN_COMMANDS = {
    "DeclareMathOperator",
    "RequirePackage",
    "csname",
    "def",
    "documentclass",
    "edef",
    "endcsname",
    "eqref",
    "futurelet",
    "gdef",
    "include",
    "includegraphics",
    "input",
    "label",
    "let",
    "newcommand",
    "newenvironment",
    "providecommand",
    "ref",
    "renewcommand",
    "renewenvironment",
    "require",
    "usepackage",
    "xdef",
}

FENCE_OPEN = re.compile(r"^(?P<indent> {0,3})(?P<marker>`{3,}|~{3,})(?P<info>.*)$")
COMMAND = re.compile(r"\\(?P<name>[A-Za-z]+)")
ENVIRONMENT = re.compile(r"\\(?P<action>begin|end)\s*\{(?P<name>[^{}]+)\}")
TABLE_SEPARATOR_CELL = re.compile(r"\s*:?-{3,}:?\s*")


@dataclass(frozen=True)
class MathIssue:
    """One Markdown-math compatibility problem."""

    path: Path
    line: int
    message: str

    def render(self) -> str:
        return f"{self.path.as_posix()}:{self.line}: {self.message}"


@dataclass(frozen=True)
class _MathSegment:
    line: int
    text: str
    in_table: bool = False
    is_block: bool = False


@dataclass(frozen=True)
class _Fence:
    character: str
    length: int
    line: int
    is_math: bool


def _is_escaped(text: str, index: int) -> bool:
    """Return whether the character at ``index`` has an odd backslash prefix."""

    backslashes = 0
    cursor = index - 1
    while cursor >= 0 and text[cursor] == "\\":
        backslashes += 1
        cursor -= 1
    return bool(backslashes % 2)


def _opening_fence(line: str, line_number: int) -> _Fence | None:
    match = FENCE_OPEN.fullmatch(line)
    if match is None:
        return None
    marker = match.group("marker")
    info = match.group("info")
    # CommonMark forbids a backtick in the info string of a backtick fence.
    if marker[0] == "`" and "`" in info:
        return None
    return _Fence(marker[0], len(marker), line_number, info.strip() == "math")


def _is_closing_fence(line: str, fence: _Fence) -> bool:
    """Apply CommonMark's closing-fence rules, including trailing whitespace only."""

    match = re.fullmatch(r" {0,3}(?P<marker>`+|~+)[ \t]*", line)
    if match is None:
        return False
    marker = match.group("marker")
    return marker[0] == fence.character and len(marker) >= fence.length


def _without_inline_code(line: str) -> tuple[str, int | None]:
    """Mask same-line CommonMark code spans and locate an unclosed opening run."""

    output = list(line)
    cursor = 0
    while cursor < len(line):
        if line[cursor] != "`" or _is_escaped(line, cursor):
            cursor += 1
            continue

        opening = cursor
        while cursor < len(line) and line[cursor] == "`":
            cursor += 1
        width = cursor - opening

        search = cursor
        closing_start: int | None = None
        closing_end: int | None = None
        while search < len(line):
            candidate = line.find("`", search)
            if candidate < 0:
                break
            if _is_escaped(line, candidate):
                search = candidate + 1
                continue
            end = candidate
            while end < len(line) and line[end] == "`":
                end += 1
            if end - candidate == width:
                closing_start = candidate
                closing_end = end
                break
            search = end

        if closing_start is None or closing_end is None:
            output[opening:] = " " * (len(line) - opening)
            return "".join(output), opening

        output[opening:closing_end] = " " * (closing_end - opening)
        cursor = closing_end

    return "".join(output), None


def _unescaped_positions(text: str, character: str) -> list[int]:
    return [
        index
        for index, value in enumerate(text)
        if value == character and not _is_escaped(text, index)
    ]


def _display_pair_positions(line: str) -> list[int]:
    dollars = set(_unescaped_positions(line, "$"))
    return [index for index in sorted(dollars) if index + 1 in dollars]


def _single_dollar_positions(line: str) -> list[int]:
    dollars = set(_unescaped_positions(line, "$"))
    return [
        index for index in sorted(dollars) if index - 1 not in dollars and index + 1 not in dollars
    ]


def _split_unescaped_pipes(line: str) -> list[str]:
    cells: list[str] = []
    start = 0
    for index in _unescaped_positions(line, "|"):
        cells.append(line[start:index])
        start = index + 1
    cells.append(line[start:])
    return cells


def _is_table_separator(line: str) -> bool:
    cells = _split_unescaped_pipes(line.strip())
    if len(cells) < 2:
        return False
    if not cells[0].strip():
        cells = cells[1:]
    if cells and not cells[-1].strip():
        cells = cells[:-1]
    return len(cells) >= 2 and all(TABLE_SEPARATOR_CELL.fullmatch(cell) for cell in cells)


def _table_line_numbers(lines: Sequence[str]) -> set[int]:
    """Identify GFM table rows from their mandatory delimiter row."""

    result: set[int] = set()
    for index, line in enumerate(lines):
        if index == 0 or not _is_table_separator(line):
            continue
        if not _unescaped_positions(lines[index - 1], "|"):
            continue
        result.update({index, index + 1})  # zero-based delimiter and one-based header line
        following = index + 1
        while following < len(lines):
            candidate = lines[following]
            if not candidate.strip() or not _unescaped_positions(candidate, "|"):
                break
            result.add(following + 1)
            following += 1
    return result


def _line_at(segment: _MathSegment, offset: int) -> int:
    return segment.line + segment.text.count("\n", 0, offset)


def _validate_tex(path: Path, segment: _MathSegment) -> list[MathIssue]:
    """Validate structural TeX properties that MathJax otherwise fails at render time."""

    issues: list[MathIssue] = []
    text = segment.text

    brace_stack: list[int] = []
    for index, character in enumerate(text):
        if character not in "{}" or _is_escaped(text, index):
            continue
        if character == "{":
            brace_stack.append(index)
        elif brace_stack:
            brace_stack.pop()
        else:
            issues.append(
                MathIssue(path, _line_at(segment, index), "unmatched closing TeX brace '}'")
            )
            break
    if brace_stack:
        start = brace_stack[0]
        issues.append(MathIssue(path, _line_at(segment, start), "unclosed TeX brace '{'"))

    left_stack: list[int] = []
    for match in COMMAND.finditer(text):
        if _is_escaped(text, match.start()):
            continue
        name = match.group("name")
        if name in FORBIDDEN_COMMANDS:
            issues.append(
                MathIssue(
                    path,
                    _line_at(segment, match.start()),
                    f"unsupported GitHub math command '\\{name}'",
                )
            )
        if name == "left":
            left_stack.append(match.start())
        elif name == "right":
            if left_stack:
                left_stack.pop()
            else:
                issues.append(
                    MathIssue(
                        path,
                        _line_at(segment, match.start()),
                        "TeX '\\right' has no preceding '\\left'",
                    )
                )
    if left_stack:
        start = left_stack[0]
        issues.append(
            MathIssue(path, _line_at(segment, start), "TeX '\\left' has no matching '\\right'")
        )

    environment_stack: list[tuple[str, int]] = []
    for match in ENVIRONMENT.finditer(text):
        if _is_escaped(text, match.start()):
            continue
        action = match.group("action")
        name = match.group("name")
        if name in UNSUPPORTED_ENVIRONMENTS:
            issues.append(
                MathIssue(
                    path,
                    _line_at(segment, match.start()),
                    f"unsupported GitHub math environment '\\{action}{{{name}}}'",
                )
            )
        if action == "begin":
            environment_stack.append((name, match.start()))
            continue
        if not environment_stack:
            issues.append(
                MathIssue(
                    path,
                    _line_at(segment, match.start()),
                    f"TeX environment '{name}' is closed without being opened",
                )
            )
            continue
        opened, opened_at = environment_stack.pop()
        if opened != name:
            issues.append(
                MathIssue(
                    path,
                    _line_at(segment, match.start()),
                    f"TeX environment '{opened}' is closed as '{name}'",
                )
            )
            # Keep the opening location represented so the eventual diagnostic is actionable.
            environment_stack.append((opened, opened_at))
    for name, offset in environment_stack:
        issues.append(
            MathIssue(path, _line_at(segment, offset), f"unclosed TeX environment '{name}'")
        )

    if segment.in_table and _unescaped_positions(text, "|"):
        issues.append(
            MathIssue(
                path,
                segment.line,
                "raw '|' inside table-cell math splits the Markdown table; use \\lvert, "
                "\\rvert, or \\mid",
            )
        )
    return issues


def _validate_math_fence(path: Path, segment: _MathSegment) -> list[MathIssue]:
    """Validate one GitHub ``math`` fence without nested Markdown delimiters."""

    issues: list[MathIssue] = []
    dollars = _unescaped_positions(segment.text, "$")
    if dollars:
        issues.append(
            MathIssue(
                path,
                _line_at(segment, dollars[0]),
                "do not nest $ delimiters inside a fenced ```math block",
            )
        )
    for delimiter, replacement in LEGACY_DELIMITERS.items():
        offset = segment.text.find(delimiter)
        if offset >= 0:
            issues.append(
                MathIssue(
                    path,
                    _line_at(segment, offset),
                    f"do not nest Markdown delimiter {delimiter!r} inside ```math; {replacement}",
                )
            )
    issues.extend(_validate_tex(path, segment))
    return issues


def check_text(path: Path, text: str) -> list[MathIssue]:
    """Return all GitHub-compatible math issues in one Markdown document."""

    issues: list[MathIssue] = []
    segments: list[_MathSegment] = []
    lines = text.splitlines()
    table_lines = _table_line_numbers(lines)
    fence: _Fence | None = None
    fence_content: list[str] = []

    for line_number, raw_line in enumerate(lines, start=1):
        if fence is not None:
            if _is_closing_fence(raw_line, fence):
                if fence.is_math:
                    segments.append(
                        _MathSegment(
                            fence.line + 1,
                            "\n".join(fence_content),
                            is_block=True,
                        )
                    )
                    fence_content.clear()
                fence = None
            elif fence.is_math:
                fence_content.append(raw_line)
            continue

        opening = _opening_fence(raw_line, line_number)
        if opening is not None:
            fence = opening
            if opening.is_math:
                fence_content.clear()
            continue

        line, unclosed_code = _without_inline_code(raw_line)
        if unclosed_code is not None:
            issues.append(
                MathIssue(
                    path,
                    line_number,
                    "repository policy requires inline code spans to close on the same line",
                )
            )

        display_pairs = _display_pair_positions(line)
        if display_pairs:
            issues.append(
                MathIssue(
                    path,
                    line_number,
                    "use a fenced ```math block for displayed mathematics; multiline $$ blocks "
                    "can be misparsed by GitHub",
                )
            )
            continue

        for delimiter, replacement in LEGACY_DELIMITERS.items():
            if delimiter in line:
                issues.append(
                    MathIssue(
                        path,
                        line_number,
                        f"unsupported Markdown math delimiter {delimiter!r}; {replacement}",
                    )
                )

        single_dollars = _single_dollar_positions(line)
        if len(single_dollars) % 2:
            issues.append(
                MathIssue(
                    path,
                    line_number,
                    "inline math must open and close with $ on the same line",
                )
            )
        for opening_index, closing_index in zip(
            single_dollars[0::2], single_dollars[1::2], strict=False
        ):
            segments.append(
                _MathSegment(
                    line_number,
                    line[opening_index + 1 : closing_index],
                    in_table=line_number in table_lines,
                )
            )

    if fence is not None:
        message = "unclosed fenced ```math block" if fence.is_math else "unclosed fenced code block"
        issues.append(MathIssue(path, fence.line, message))

    for segment in segments:
        issues.extend(
            _validate_math_fence(path, segment)
            if segment.is_block
            else _validate_tex(path, segment)
        )
    return issues


def rendered_documents(paths: Iterable[Path]) -> list[Path]:
    """Expand files and directories into GitHub-rendered document sources."""

    found: set[Path] = set()
    for path in paths:
        if path.is_file() and path.suffix.casefold() in {".md", ".ipynb"}:
            found.add(path)
            continue
        if not path.is_dir():
            continue
        for candidate in path.rglob("*"):
            if candidate.suffix.casefold() not in {".md", ".ipynb"}:
                continue
            if not any(part in EXCLUDED_DIRECTORIES for part in candidate.parts):
                found.add(candidate)
    return sorted(found)


def _text_payload(value: object) -> tuple[str | None, str | None]:
    if isinstance(value, str):
        return value, None
    if isinstance(value, list) and all(isinstance(part, str) for part in value):
        return "".join(value), None
    return None, "must be a string or a list of strings"


def _contextualized(path: Path, issues: Iterable[MathIssue], *, context: str) -> list[MathIssue]:
    return [MathIssue(path, issue.line, f"{context}: {issue.message}") for issue in issues]


def _check_latex_payload(path: Path, text: str) -> list[MathIssue]:
    """Check a Jupyter ``text/latex`` payload, with or without Markdown delimiters."""

    issues = check_text(path, text)
    masked_lines = [_without_inline_code(line)[0] for line in text.splitlines()]
    masked = "\n".join(masked_lines)
    has_markdown_delimiter = bool(_unescaped_positions(masked, "$"))
    has_legacy_delimiter = any(delimiter in masked for delimiter in LEGACY_DELIMITERS)
    if not has_markdown_delimiter and not has_legacy_delimiter:
        issues.extend(_validate_tex(path, _MathSegment(1, masked)))
    return issues


def check_document(path: Path) -> list[MathIssue]:
    """Check a Markdown file or all rendered Markdown/LaTeX in a Jupyter notebook."""

    if path.suffix.casefold() == ".md":
        return check_text(path, path.read_text(encoding="utf-8"))

    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [MathIssue(path, 1, f"cannot parse notebook JSON: {exc}")]
    if not isinstance(notebook, Mapping):
        return [MathIssue(path, 1, "notebook root must be a JSON object")]

    issues: list[MathIssue] = []
    if not isinstance(notebook.get("nbformat"), int):
        issues.append(MathIssue(path, 1, "notebook nbformat must be an integer"))
    if not isinstance(notebook.get("nbformat_minor"), int):
        issues.append(MathIssue(path, 1, "notebook nbformat_minor must be an integer"))
    if not isinstance(notebook.get("metadata"), Mapping):
        issues.append(MathIssue(path, 1, "notebook metadata must be a JSON object"))

    cells = notebook.get("cells")
    if not isinstance(cells, list):
        issues.append(MathIssue(path, 1, "notebook cells must be a JSON array"))
        return issues

    for cell_number, cell in enumerate(cells, start=1):
        context = f"notebook cell {cell_number}"
        if not isinstance(cell, Mapping):
            issues.append(MathIssue(path, 1, f"{context}: cell must be a JSON object"))
            continue
        cell_type = cell.get("cell_type")
        if cell_type not in {"markdown", "code", "raw"}:
            issues.append(MathIssue(path, 1, f"{context}: invalid or missing cell_type"))
            continue
        if not isinstance(cell.get("metadata"), Mapping):
            issues.append(MathIssue(path, 1, f"{context}: metadata must be a JSON object"))

        source, source_error = _text_payload(cell.get("source"))
        if source_error is not None:
            issues.append(MathIssue(path, 1, f"{context}: source {source_error}"))
            source = None
        if cell_type == "markdown" and source is not None:
            issues.extend(_contextualized(path, check_text(path, source), context=context))

        if cell_type != "code":
            continue
        outputs = cell.get("outputs")
        if not isinstance(outputs, list):
            issues.append(MathIssue(path, 1, f"{context}: outputs must be a JSON array"))
            continue
        for output_number, output in enumerate(outputs, start=1):
            output_context = f"{context} output {output_number}"
            if not isinstance(output, Mapping):
                issues.append(MathIssue(path, 1, f"{output_context}: output must be a JSON object"))
                continue
            data = output.get("data")
            if data is None:
                continue
            if not isinstance(data, Mapping):
                issues.append(MathIssue(path, 1, f"{output_context}: data must be a JSON object"))
                continue
            for mime_type in ("text/markdown", "text/latex"):
                if mime_type not in data:
                    continue
                payload, payload_error = _text_payload(data[mime_type])
                mime_context = f"{output_context} {mime_type}"
                if payload_error is not None or payload is None:
                    issues.append(MathIssue(path, 1, f"{mime_context}: payload {payload_error}"))
                    continue
                payload_issues = (
                    check_text(path, payload)
                    if mime_type == "text/markdown"
                    else _check_latex_payload(path, payload)
                )
                issues.extend(_contextualized(path, payload_issues, context=mime_context))
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check Markdown mathematics against the repository's GitHub/MkDocs conventions."
    )
    parser.add_argument("paths", nargs="*", type=Path, default=[Path(".")])
    args = parser.parse_args()

    files = rendered_documents(args.paths)
    issues = [issue for path in files for issue in check_document(path)]
    if issues:
        for issue in issues:
            print(issue.render())
        raise SystemExit(f"Markdown math check failed with {len(issues)} issue(s)")
    print(f"Markdown math check passed for {len(files)} rendered document(s)")


if __name__ == "__main__":
    main()
