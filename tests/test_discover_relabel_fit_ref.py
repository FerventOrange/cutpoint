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
    old_ref = {"cells": [16, 12], "grid": {"0,0": 0.5, "15,11": 0.4}, "frames": 40, "boxes": 80}
    old = {
        "game": "Neon Drift",
        "regions": [],
        "discovery": {"label_v": 0, "fit_ref": old_ref, "source_resolution": [1920, 1080]},
    }
    path.write_text(json.dumps(old), encoding="utf-8")
    proposal = {
        "game": "Neon Drift",
        "regions": [],
        "discovery": {
            "label_v": feed_labels.LABEL_VERSION,
            "fit_ref": {"cells": [16, 12], "grid": {"3,3": 0.9}, "frames": 5, "boxes": 6},
        },
    }
    run = discover_run.DiscoverRun.__new__(discover_run.DiscoverRun)
    run.out = {"Neon Drift": {}}
    existing = SimpleNamespace(path=path)

    assert run._install_relabelled("Neon Drift", existing, proposal, "tried|label")

    installed = json.loads(path.read_text(encoding="utf-8"))
    assert installed["discovery"]["fit_ref"] == old_ref
    assert installed["discovery"]["label_v"] == feed_labels.LABEL_VERSION


def _proposal(ref=None):
    disc = {"label_v": feed_labels.LABEL_VERSION}
    if ref is not None:
        disc["fit_ref"] = ref
    return {"game": "Neon Drift", "regions": [], "discovery": disc}


def test_an_old_preset_without_a_fit_ref_leaves_none(tmp_path) -> None:
    """A preset from before fit_refs has none to keep: the new discovery's is dropped."""
    new_ref = {"cells": [16, 12], "grid": {"3,3": 0.9}, "frames": 5, "boxes": 6}
    old = {"game": "Neon Drift", "regions": [], "discovery": {"label_v": 0}}

    out = discover_run._refs_of(old, _proposal(new_ref))

    assert "fit_ref" not in out["discovery"]


def test_a_legacy_occ_ref_is_not_kept(tmp_path) -> None:
    """The per-region ``occ`` ref of an earlier version is not a usable reference (F1)."""
    old = {"discovery": {"fit_ref": {"occ": {"0": [1, 0]}}}}

    out = discover_run._refs_of(old, _proposal())

    assert "fit_ref" not in out["discovery"]


def test_a_picture_less_ref_of_a_non_16_9_preset_is_not_kept() -> None:
    """A ref without a picture is read as 16:9, so a 2560x1080 preset's is not kept (F2)."""
    old_ref = {"cells": [16, 12], "grid": {"0,0": 0.5}, "frames": 40, "boxes": 80}
    old = {"discovery": {"fit_ref": old_ref, "source_resolution": [2560, 1080]}}

    out = discover_run._refs_of(old, _proposal())

    assert "fit_ref" not in out["discovery"]


def test_a_picture_ref_of_a_non_16_9_preset_is_kept() -> None:
    old_ref = {
        "cells": [16, 12],
        "grid": {"0,0": 0.5},
        "frames": 40,
        "boxes": 80,
        "picture": [0, 0, 2560, 1080],
    }
    old = {"discovery": {"fit_ref": old_ref, "source_resolution": [2560, 1080]}}

    out = discover_run._refs_of(old, _proposal())

    assert out["discovery"]["fit_ref"] == old_ref
