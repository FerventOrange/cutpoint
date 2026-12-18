"""Every ``warnings`` code the source emits is a row of the table in docs/commands.md#json-output."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _documented() -> set[str]:
    text = (ROOT / "docs" / "commands.md").read_text(encoding="utf-8")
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
    assert sorted(emitted - documented) == []
