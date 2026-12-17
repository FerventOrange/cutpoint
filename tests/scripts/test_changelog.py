"""``scripts/changelog.py``: one-line fragments in ``changelog.d/`` are joined into the
``[Unreleased]`` section of CHANGELOG.md, then deleted."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import load_script

pytestmark = pytest.mark.script

changelog = load_script("changelog")

CHANGELOG = """# Changelog

## [Unreleased]

### Added

- Old added (#1).

### Fixed

- Old fixed (#2).
- Other old fixed (#3).

## [1.0.0] - 2026-01-01

### Fixed

- Released (#4).
"""


def _project(tmp_path: Path, fragments: dict[str, str]) -> Path:
    (tmp_path / "changelog.d").mkdir()
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    for name, text in fragments.items():
        (tmp_path / "changelog.d" / name).write_text(text, encoding="utf-8")
    return tmp_path


def test_the_join_appends_under_the_headings_and_deletes_the_fragments(tmp_path, capsys):
    root = _project(
        tmp_path,
        {
            "20.fixed.md": "Fix b (#20).\n",
            "9.fixed.md": "Fix a (#9).\n",
            "10.added.md": "New thing (#10).\n",
            "11.removed.md": "Gone (#11, #12).\n",
        },
    )
    assert changelog.main([], root) == 0
    expected = CHANGELOG.replace(
        "- Old added (#1).\n",
        "- Old added (#1).\n- New thing (#10).\n",
    ).replace(
        "- Other old fixed (#3).\n",
        "- Other old fixed (#3).\n- Fix a (#9).\n- Fix b (#20).\n\n### Removed\n\n- Gone (#11, #12).\n",
    )
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == expected
    assert list((root / "changelog.d").iterdir()) == []


def test_a_missing_heading_is_added_in_order_and_without_fragments_nothing_changes(tmp_path):
    root = _project(tmp_path, {"5.changed.md": "Changed (#5).\n"})
    assert changelog.main([], root) == 0
    text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert text.index("### Added") < text.index("### Changed") < text.index("### Fixed")
    assert changelog.join(CHANGELOG, []) == CHANGELOG


def test_an_empty_unreleased_gets_a_blank_line_before_its_first_heading(tmp_path):
    text = "# Changelog\n\n## [Unreleased]\n\n## [1.0.0] - 2026-01-01\n\n- x\n"
    fragment = (3, "security", "Safer (#3).", Path("3.security.md"))
    assert changelog.join(text, []) == text
    assert changelog.join(text, [fragment]) == text.replace(
        "## [Unreleased]\n", "## [Unreleased]\n\n### Security\n\n- Safer (#3).\n"
    )


def test_a_repeated_heading_in_unreleased_is_an_error_not_a_lost_section(tmp_path):
    root = _project(tmp_path, {"7.fixed.md": "Fine (#7).\n"})
    text = CHANGELOG.replace("### Added", "### Fixed")
    (root / "CHANGELOG.md").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="same heading"):
        changelog.join(text, [])
    assert changelog.main(["--check"], root) == 1
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == text


def test_check_validates_and_changes_nothing(tmp_path):
    root = _project(tmp_path, {"7.fixed.md": "Fine (#7).\n"})
    assert changelog.main(["--check"], root) == 0
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == CHANGELOG
    assert (root / "changelog.d" / "7.fixed.md").exists()


@pytest.mark.parametrize(
    "name, text",
    [
        ("7.fixed.md", "One (#7).\nTwo (#7).\n"),
        ("7.fixed.md", ""),
        ("7.fixed.md", "- Leading dash (#7).\n"),
        ("7.fixed.md", "Names no issue.\n"),
        ("7.fixed.md", "Names another issue (#8).\n"),
        ("7.fixed.md", "Names a longer issue (#70).\n"),
        ("7.bug.md", "Bad type (#7).\n"),
        ("fixed.md", "No issue (#7).\n"),
        ("README.md", "Not a fragment.\n"),
    ],
)
def test_check_rejects_a_bad_fragment(tmp_path, name, text):
    root = _project(tmp_path, {name: text})
    assert changelog.main(["--check"], root) == 1
    assert changelog.main([], root) == 1
    assert (root / "changelog.d" / name).exists()
    assert (root / "CHANGELOG.md").read_text(encoding="utf-8") == CHANGELOG


def test_the_fragments_in_the_repository_are_valid():
    root = Path(__file__).resolve().parents[2]
    assert changelog.main(["--check"], root) == 0
