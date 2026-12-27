"""The command pages stay short: no long lines, no long table cells, no pile of ``<details>``.

``docs/commands.md`` and ``docs/reference.md`` are read by people looking one thing up. New
behaviour goes in a new table row or a short bullet under ``Details``, not in a longer line.
``docs/known-limits.md`` is a bullet list with the same line limit: a long bullet is split in two.

A table row is split on every ``|`` that is not escaped as ``\\|``, also inside backticks: that is
how GitHub renders a table (an unescaped ``|`` in inline code still starts a new cell).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ("commands.md", "reference.md", "known-limits.md")
MAX_LINE = 400
MAX_CELL = 300
# Today's maxima on docs/commands.md (counted when this test was written; 6 and 4 are the
# agreed limits, a page may be lower).
MAX_DETAILS_IN_SECTION = 6  # `##`, outside its `###` sub-sections
MAX_DETAILS_IN_SUBSECTION = 4  # each `###` or `####`
ADVICE = (
    "docs lines stay short: put new behaviour in a new table row or a short bullet under "
    "Details, not in a longer line (CONTRIBUTING.md); on docs/known-limits.md, a bullet over the "
    "limit is split into two bullets or cut to what a user needs"
)
_SEPARATOR = re.compile(r"^\|?[\s:|-]+\|?$")
_UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")
_HEADING = re.compile(r"^(#{1,6}) ")


def _cells(line: str) -> list[str]:
    """The cells of a table row, split on unescaped pipes; ``[]`` for a separator row."""
    row = line.strip()
    if _SEPARATOR.match(row):
        return []
    return [c.strip() for c in _UNESCAPED_PIPE.split(row.removeprefix("|").removesuffix("|"))]


def size_offenders(name: str, text: str) -> list[str]:
    """One message per line over MAX_LINE and per table cell over MAX_CELL."""
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        if len(line) > MAX_LINE:
            found.append(f"{name}:{number}: line is {len(line)} characters (limit {MAX_LINE})")
        if line.lstrip().startswith("|"):
            for cell in _cells(line):
                if len(cell) > MAX_CELL:
                    found.append(
                        f"{name}:{number}: table cell is {len(cell)} characters (limit {MAX_CELL})"
                    )
    return found


def details_counts(text: str) -> list[tuple[int, str, int]]:
    """``(line, heading, number of <details> blocks)`` per `##`, `###` and `####` heading.

    A heading owns the lines up to the next heading of level 2 to 4, so a `##` section counts
    only the blocks outside its sub-sections. Fenced code is ignored.
    """
    sections: list[list] = []
    fenced = False
    for number, line in enumerate(text.splitlines(), 1):
        if line.startswith("```"):
            fenced = not fenced
        if fenced:
            continue
        heading = _HEADING.match(line)
        if heading and 2 <= len(heading.group(1)) <= 4:
            sections.append([number, line, 0, len(heading.group(1))])
        elif line.startswith("<details") and sections:
            sections[-1][2] += 1
    return [(n, h, c) for n, h, c, _ in sections]


def details_offenders(name: str, text: str) -> list[str]:
    found = []
    for number, heading, count in details_counts(text):
        limit = MAX_DETAILS_IN_SECTION if heading.startswith("## ") else MAX_DETAILS_IN_SUBSECTION
        if count > limit:
            found.append(
                f"{name}:{number}: {heading!r} has {count} <details> blocks (limit {limit})"
            )
    return found


@pytest.mark.parametrize("page", PAGES)
def test_command_pages_have_no_long_line_or_cell(page: str) -> None:
    text = (ROOT / "docs" / page).read_text(encoding="utf-8")
    found = size_offenders(f"docs/{page}", text)
    assert found == [], ADVICE + "\n" + "\n".join(found)


def test_command_page_sections_have_few_details_blocks() -> None:
    text = (ROOT / "docs" / "commands.md").read_text(encoding="utf-8")
    found = details_offenders("docs/commands.md", text)
    assert found == [], ADVICE + "\n" + "\n".join(found)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x" * 401, 1),  # a line over the limit fails (a plain line, no table)
        ("x" * 400, 0),
        ("| a | " + "y" * 301 + " |", 1),  # a cell over the limit fails
        ("| a | " + "y" * 300 + " |", 0),  # exactly the limit passes
        ("| `" + "y" * 160 + "\\|" + "y" * 160 + "` |", 1),  # an escaped pipe does not split
        ("| `" + "y" * 160 + "|" + "y" * 160 + "` |", 0),  # an unescaped one in backticks does
        ("| a | b |\n| --- | :-: |", 0),  # the separator row is not a cell
    ],
)
def test_size_checker(text: str, expected: int) -> None:
    """Self-test: the checker flags what it should and nothing else."""
    assert len(size_offenders("x.md", text)) == expected


def test_cell_split_rules() -> None:
    assert _cells("| a | `b|c` | d\\|e |") == ["a", "`b", "c`", "d\\|e"]
    assert _cells("| --- | :-: |") == []


def test_details_checker_counts_per_level() -> None:
    page = "## A\n<details>\n<details>\n### B\n<details>\n```\n<details>\n```\n## C\n"
    assert details_counts(page) == [(1, "## A", 2), (4, "### B", 1), (9, "## C", 0)]
