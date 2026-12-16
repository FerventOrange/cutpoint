"""Every module of the package is named in the Modules table of ``docs/architecture.md``."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "cutpoint"


def _rows() -> list[tuple[str, str]]:
    """``(module cell, whole row)`` of the Modules table."""
    text = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    table = text.split("\n## Modules\n", 1)[1].split("\n## ", 1)[0]
    return [(ln.split("|")[1], ln) for ln in table.splitlines() if ln.startswith("| `")]


def test_every_module_is_in_the_architecture_table() -> None:
    """A top-level module is named in a row's first cell, one of a subpackage anywhere in the
    row of its folder (`` `events/` ``), so a file name two folders share counts for its own."""
    rows = _rows()
    missing = []
    for file in sorted(PACKAGE.rglob("*.py")):
        if file.name in ("__init__.py", "__main__.py"):
            continue
        folder = file.parent.relative_to(PACKAGE).as_posix()
        cells = (
            [cell for cell, _ in rows]
            if folder == "."
            else [row for cell, row in rows if f"`{folder}/`" in cell]
        )
        if not any(f"`{file.name}`" in text for text in cells):
            missing.append(file.relative_to(PACKAGE).as_posix())
    assert not missing, f"add to the Modules table of docs/architecture.md: {missing}"
