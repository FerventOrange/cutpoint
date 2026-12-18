"""The ``# <path>`` heading of a ``transcript.txt`` section, parsed in one place.

Analysis heads each source's lines with ``# <path>``, and a recovered part with
``# <path> (from 01:02:03)``. :mod:`cutpoint.events.common` and :mod:`cutpoint.assistant.context`
both read it; each keeps its own rule for which lines belong to a source. Stdlib only.
"""

from __future__ import annotations

import re

_PART_FROM_RE = re.compile(r" \(from [\d:.]+\)$")  # a recovered part's heading suffix


def heading_path(line: str) -> str | None:
    """The source path a transcript heading ``line`` names, without a recovered part's
    `` (from <clock>)``; None if ``line`` is not a heading."""
    if not line.startswith("# "):
        return None
    return _PART_FROM_RE.sub("", line[2:])
