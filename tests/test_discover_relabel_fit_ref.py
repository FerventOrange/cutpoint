"""A relabel run keeps the old preset's ``fit_ref`` (#1603).

A preset discovered again for the labels of a newer version replaced its whole ``discovery``
block, so the new ``fit_ref`` (made from the run's own frames, which are the frames tested)
became the reference and every tested source scored 1.0. The old valid reference is kept.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from cutpoint.events import discover_run, feed_labels


def test_a_relabelled_preset_keeps_the_old_fit_ref(tmp_path, monkeypatch) -> None:
    """Relabelling keeps the old preset's ``fit_ref`` (#1603): the new discovery's reference,
    made from this run's own frames, must not replace it."""
    monkeypatch.setattr(discover_run.jsonout, "log_warn", lambda *a, **k: None)
    path = tmp_path / "neon-drift.json"
    old_ref = {"cells": [16, 12], "grid": [[1, 0], [0, 1]]}
    old = {
        "game": "Neon Drift",
        "regions": [],
        "discovery": {"label_v": 0, "fit_ref": old_ref},
    }
    path.write_text(json.dumps(old), encoding="utf-8")
    proposal = {
        "game": "Neon Drift",
        "regions": [],
        "discovery": {
            "label_v": feed_labels.LABEL_VERSION,
            "fit_ref": {"cells": [16, 12], "grid": [[9, 9]]},  # this run's own frames
        },
    }
    run = discover_run.DiscoverRun.__new__(discover_run.DiscoverRun)
    run.out = {"Neon Drift": {}}
    existing = SimpleNamespace(path=path)

    assert run._install_relabelled("Neon Drift", existing, proposal, "tried|label")

    installed = json.loads(path.read_text(encoding="utf-8"))
    assert installed["discovery"]["fit_ref"] == old_ref
    assert installed["discovery"]["label_v"] == feed_labels.LABEL_VERSION
