"""Every ``warnings`` code the source emits is a row of the table in docs/reference.md#warning-codes.

docs/commands.md keeps a short stub for each section that moved to docs/reference.md, so old links
(``commands.md#json-output``) still lead on.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _documented() -> set[str]:
    text = (ROOT / "docs" / "reference.md").read_text(encoding="utf-8")
    table = text.split("| `warnings[].code` |", 1)[1].split("\n\n", 1)[0]
    return {c for row in table.splitlines()[2:] for c in re.findall(r"`(\w+)`", row.split("|")[1])}


def test_every_literal_warning_code_in_the_source_is_in_the_table() -> None:
    """The guide links to this table instead of listing the codes (#1624)."""
    emitted = set()
    for file in (ROOT / "src" / "cutpoint").rglob("*.py"):
        text = file.read_text(encoding="utf-8")
        emitted |= set(re.findall(r'\b\w*warn\w*\(\s*"([a-z][a-z0-9_]+)"', text))
        emitted |= set(re.findall(r'"code": "([a-z][a-z0-9_]+)", "message": w', text))
    documented = _documented()
    assert {"kept_clips", "step_failed", "profile_entry_ignored"} <= emitted  # the scan reads code
    assert sorted(emitted - documented) == [], (
        "warning codes missing from the table under '### Warning codes' in docs/reference.md"
        " (anchor #warning-codes)"
    )


@pytest.mark.parametrize(
    ("heading", "target"),
    [
        ("## JSON output", "reference.md#json-output"),
        ("## Progress output", "reference.md#progress-output"),
        ("## Stopping a run", "reference.md#stopping-a-run"),
    ],
)
def test_commands_md_keeps_a_stub_that_links_the_moved_section(heading: str, target: str) -> None:
    """Old links to docs/commands.md#json-output and the like keep working: the stub points on."""
    text = (ROOT / "docs" / "commands.md").read_text(encoding="utf-8")
    assert f"\n{heading}\n" in text, f"docs/commands.md lost its '{heading}' heading"
    section = text.split(f"\n{heading}\n", 1)[1].split("\n## ", 1)[0]
    assert target in section, f"'{heading}' in docs/commands.md must link {target}"
