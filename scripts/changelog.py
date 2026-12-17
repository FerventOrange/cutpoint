"""Join the changelog fragments in `changelog.d/` into `CHANGELOG.md`.

Each change adds one file `changelog.d/<issue or PR number>.<type>.md` (type: added, changed,
fixed, removed or security) holding one line: the user-facing effect and the number, as a line of `CHANGELOG.md` without the
leading `- `. At release the lines are appended, by issue number, under the matching heading of
`## [Unreleased]` (a missing heading is added) and the files are deleted. `--check` only
validates. Stdlib only: `python scripts/changelog.py [--check]`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TYPES = ("added", "changed", "fixed", "removed", "security")
NAME_RE = re.compile(r"(\d+)\.(\w+)\.md")


def read(folder: Path) -> tuple[list[tuple[int, str, str, Path]], list[str]]:
    """The fragments of `folder` as (issue, type, line, path), sorted, and the problems found."""
    found, problems = [], []
    for path in sorted(folder.iterdir() if folder.is_dir() else []):
        m = NAME_RE.fullmatch(path.name)
        if not m or m[2] not in TYPES:
            problems.append(
                f"{path.name}: name must be <issue or PR number>.<{'|'.join(TYPES)}>.md"
            )
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) != 1 or not lines[0].strip() or lines[0].startswith("- "):
            problems.append(f"{path.name}: must be exactly one line, without a leading '- '")
        elif not re.search(rf"#{m[1]}\b", lines[0]):
            problems.append(f"{path.name}: the line must name its issue (#{m[1]})")
        else:
            found.append((int(m[1]), m[2], lines[0].strip(), path))
    return sorted(found, key=lambda f: f[:3]), problems


def join(text: str, fragments: list[tuple[int, str, str, Path]]) -> str:
    """`text` with each fragment line appended under its heading in `[Unreleased]`."""
    head, sep, rest = text.partition("\n## [Unreleased]\n")
    if not sep:
        raise ValueError("CHANGELOG.md has no '## [Unreleased]' section")
    body, nxt, tail = rest.partition("\n## [")
    pre, *parts = re.split(r"(?m)^### (\w+)\n", body)
    if len(set(parts[::2])) != len(parts[::2]):
        raise ValueError("[Unreleased] has two sections with the same heading")
    sections = {parts[i]: parts[i + 1].strip("\n") for i in range(0, len(parts), 2)}
    for _, kind, line, _ in fragments:
        name = kind.capitalize()
        sections[name] = f"{sections[name]}\n- {line}" if name in sections else f"- {line}"
    order = [t.capitalize() for t in TYPES]
    names = [n for n in order if n in sections] + [n for n in sections if n not in order]
    pre = pre or ("\n" if names else "")  # an empty [Unreleased] has no blank line yet
    body = pre + "\n".join(f"### {n}\n\n{sections[n]}\n" for n in names)
    return head + sep + body + nxt + tail


def main(argv: list[str], root: Path = ROOT) -> int:
    fragments, problems = read(root / "changelog.d")
    path = root / "CHANGELOG.md"
    text = path.read_text(encoding="utf-8")
    try:
        joined = join(text, fragments)
    except ValueError as e:
        problems.append(str(e))
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    if "--check" not in argv:
        path.write_text(joined, encoding="utf-8", newline="")
        for *_, frag in fragments:
            frag.unlink()
    print(f"{len(fragments)} fragment(s) {'ok' if '--check' in argv else 'joined'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
