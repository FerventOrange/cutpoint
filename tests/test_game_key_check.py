"""A HUD preset key that would be a path is refused before it names a file (A652)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import cutpoint.events.cli as events_cli
from conftest import envelope
from cutpoint import cache, cli, jsonout
from cutpoint.events import discover, pipeline
from cutpoint.events.killfeed import OcrParams

BAD = ["../../x", "a/b", "a\\b", "C:x", "..", ".", "", " ", "a\0b"]


@pytest.mark.parametrize(
    "key",
    [
        "counter-strike-2",
        "vidéo-ünï-日本",
        "r6",
        "game",
        "a.b_c",
        "rainbow six siege",
        "r6.siege",
        "Valorant",
        "con",  # a Windows device name: regions.key_stem escapes it in the file name
        "nul.x",
        "a_b",
        "x" * pipeline.GAME_KEY_MAX_BYTES,
    ],
)
def test_a_plain_key_is_kept(key: str) -> None:
    assert pipeline.check_game_key(key) == key


@pytest.mark.parametrize("key", BAD)
def test_a_path_is_no_key(key: str) -> None:
    with pytest.raises(jsonout.ArgumentError, match="HUD preset key"):
        pipeline.check_game_key(key)


@pytest.mark.parametrize(
    ("key", "why"),
    [
        *[(f"a{c}b", "Windows refuses") for c in '<>"|?*'],
        ("a\tb", "control characters"),
        ("a\x1fb", "control characters"),
        ("foo.", "end with a space or '.'"),
        ("foo ", "end with a space or '.'"),
        (" foo", "start with a space"),
        ("_fit", "Cutpoint's own files"),
        ("_anything", "Cutpoint's own files"),
        ("Game_Keys.JSON", "Cutpoint's own files"),
        ("x" * (pipeline.GAME_KEY_MAX_BYTES + 1), "at most 240 bytes"),
        ("日" * 81, "at most 240 bytes"),
    ],
)
def test_a_key_that_is_no_name_on_every_os_is_refused_with_its_reason(key: str, why: str) -> None:
    """#1859: ``foo.``, ``foo ``, ``<>"|?*``, ``_fit`` (the fit check's folder) and the like
    gave a folder that is another key's, or a name Windows refuses."""
    with pytest.raises(jsonout.ArgumentError, match="HUD preset key") as err:
        pipeline.check_game_key(key)
    assert why in str(err.value)


@pytest.mark.parametrize(
    "name", ["Valorant 2026-01-01 10.00.00.mp4", "CON.mp4", "_fit.mp4", "foo. .mp4", "a  b?.mp4"]
)
def test_a_key_detected_from_a_file_name_is_always_accepted(name: str) -> None:
    from cutpoint.events import regions  # noqa: PLC0415

    key = regions.first_guess(f"/footage/{name}")
    assert pipeline.game_key_problem(key) is None and key == key.lower()


def _preset(folder: Path, stem: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.json").write_text(json.dumps({"game": stem, "regions": []}), "utf-8")


@pytest.mark.parametrize(
    ("existing", "key", "clash"),
    [
        ("valorant", "Valorant", "a HUD preset named 'valorant' exists"),
        ("Valorant", "valorant", "a HUD preset named 'Valorant' exists"),
        ("café", "café", "a HUD preset named 'café' exists"),  # NFC vs NFD
        ("valorant", "valorant", None),
        ("valorant", "other", None),
    ],
)
def test_a_key_differing_only_in_case_from_a_preset_is_refused(
    tmp_path: Path, monkeypatch, existing: str, key: str, clash: str | None
) -> None:
    """#1859: ``--game Valorant`` with ``valorant.json`` installed found no preset and would
    have discovered over that file on Windows and macOS. Names are compared, not the disk."""
    from cutpoint.events import regions  # noqa: PLC0415

    project = tmp_path / "proj"
    _preset(project / "hud_presets", existing)
    _preset(tmp_path / "user-presets", "elsewhere")
    monkeypatch.setattr(regions.paths, "presets_dir", lambda: tmp_path / "user-presets")
    problem = regions.game_key_clash(key, project)
    assert (
        (problem is None)
        if clash is None
        else (clash in (problem or "") and "use that name" in problem)
    )


def test_a_key_differing_only_in_case_from_a_discovery_folder_or_user_preset_is_refused(
    tmp_path: Path, monkeypatch
) -> None:
    from cutpoint.events import regions  # noqa: PLC0415

    project = tmp_path / "proj"
    (project / "discovery" / "rust").mkdir(parents=True)
    (project / "discovery" / "game_keys.json").write_text("{}", "utf-8")
    _preset(tmp_path / "user-presets", "halo")
    monkeypatch.setattr(regions.paths, "presets_dir", lambda: tmp_path / "user-presets")
    assert "a discovery folder named 'rust' exists" in (
        regions.game_key_clash("Rust", project) or ""
    )
    assert "a HUD preset named 'halo' exists" in (regions.game_key_clash("HALO", project) or "")
    assert regions.game_key_clash("rust", project) is None


def test_game_that_clashes_with_a_preset_overwrites_nothing(tmp_path: Path, monkeypatch) -> None:
    """#1859: refused as ``bad_args`` before any discovery; the preset file is as it was."""
    project = tmp_path / "proj"
    _preset(project / "hud_presets", "valorant")
    file = project / "hud_presets" / "valorant.json"
    before = file.read_bytes()
    with pytest.raises(jsonout.ArgumentError, match="'valorant' exists"):
        _discover(project, monkeypatch, "Valorant")
    assert file.read_bytes() == before and not (project / "discovery").exists()


def test_events_refuses_a_path_as_game(home: Path, monkeypatch, capsys) -> None:
    project = home / "projects" / "p"
    project.mkdir(parents=True)
    cache.save_json(project / "highlights.json", {"sources": []})
    calls: list[object] = []
    monkeypatch.setattr(events_cli, "run_args", lambda *a, **k: calls.append(a))
    code = cli.main(["events", "p", "--game", "../../escaped", "--json"])
    doc = envelope(capsys.readouterr().out)
    assert code == 1 and calls == []
    assert doc["error"]["code"] == "bad_args" and "HUD preset key" in doc["error"]["message"]


def test_run_events_refuses_a_path_as_game(tmp_path: Path) -> None:
    with pytest.raises(jsonout.ArgumentError):
        pipeline.run_events(tmp_path, ocr=OcrParams(game="../../escaped"))


def _group(project: Path, name: str, game: str = "auto"):
    """The grouping step of a discovery run over one source, without OCR or discovery."""
    from cutpoint.events import discover_run, regions  # noqa: PLC0415

    run = object.__new__(discover_run.DiscoverRun)
    run.project, run.ocr, run.force = project, OcrParams(game=game), False
    run.sources = [SimpleNamespace(path=Path(f"/synthetic/{name}"), name=name)]
    run.load_preset, run.game_key_for_path = regions.load_preset, regions.game_key_for_path
    run.guesses, run.before, run.by_game, run.recorded, run.unrecorded = {}, {}, {}, {}, set()
    run._group()
    return run


@pytest.mark.parametrize(
    ("presets", "folders", "source", "adopted"),
    [
        ({"Valorant": "Valorant"}, [], "Valorant 2026-01-01 10.00.00.mp4", "Valorant"),
        ({}, ["Rust"], "Rust 2026-01-01 10.00.00.mp4", "Rust"),  # no preset: the folder's name
        ({"foo": "Foo"}, [], "Foo 2026-01-01 10.00.00.mp4", "Foo"),  # file foo.json, game "Foo"
        # presets decide, the folders follow: the preset's own name stays, whatever the folder is
        ({"valorant": "valorant"}, ["Valorant"], "Valorant 2026-01-01 10.00.00.mp4", "valorant"),
        ({"Valorant": "Valorant"}, ["VALORANT"], "Valorant 2026-01-01 10.00.00.mp4", "Valorant"),
        ({"valorant": "valorant"}, [], "Valorant 2026-01-01 10.00.00.mp4", "valorant"),
    ],
)
def test_a_detected_key_uses_the_existing_spelling_and_makes_nothing_new(
    home: Path, caplog, presets: dict[str, str], folders: list[str], source: str, adopted: str
) -> None:
    """#1859: ``valorant`` detected with ``Valorant.json`` installed is the same game: that
    preset is used, no file or folder is made beside it, one INFO line (none when the key
    is the preset's own name), no WARNING, no error."""
    project = home / "projects" / "p"
    for stem, game in presets.items():
        (project / "hud_presets").mkdir(parents=True, exist_ok=True)
        (project / "hud_presets" / f"{stem}.json").write_text(
            json.dumps({"game": game, "regions": []}), "utf-8"
        )
    for name in folders:
        (project / "discovery" / name).mkdir(parents=True)
    before = sorted(project.rglob("*"))
    with caplog.at_level("INFO"):
        run = _group(project, source)
    from cutpoint.events import regions  # noqa: PLC0415

    assert list(run.by_game) == [adopted] and sorted(project.rglob("*")) == before
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    lines = [r.getMessage() for r in caplog.records if "for the detected game" in r.getMessage()]
    if adopted == source.split()[0].lower():
        assert lines == []
    else:
        assert len(lines) == 1
        assert f"using the HUD preset {adopted!r} for the detected game" in lines[0]
    if presets:
        assert regions.load_preset(adopted, project) is not None
    if folders:  # the existing folder is the one used
        assert regions.discovery_dir(project, adopted).name == folders[0]


def test_a_detected_key_matching_two_presets_uses_neither(home: Path, caplog) -> None:
    """Two presets whose names fold to one (a case-sensitive file system): not guessed; a
    WARNING names both files and the source is left out of the discovery."""
    presets = home / "projects" / "p" / "hud_presets"
    presets.mkdir(parents=True)
    for stem, game in (("v1", "Valorant"), ("v2", "VALORANT")):
        (presets / f"{stem}.json").write_text(json.dumps({"game": game, "regions": []}), "utf-8")
    with caplog.at_level("WARNING"):
        run = _group(home / "projects" / "p", "Valorant 2026-01-01 10.00.00.mp4")
    assert run.by_game == {}
    (warning,) = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert str(presets / "v1.json") in warning and str(presets / "v2.json") in warning


def test_a_detected_key_with_two_folder_twins_and_no_preset_is_not_ambiguous(
    home: Path, monkeypatch, caplog
) -> None:
    """Folders ``Valorant`` and ``VALORANT`` (a case-sensitive disk; listed here, as the
    comparison is of names): the key stays ``valorant``, the source is kept, no WARNING, and
    ``discovery_dir`` picks the same folder every time (the first in sorted order)."""
    from cutpoint.events import regions  # noqa: PLC0415

    project = home / "projects" / "p"
    listing = [project / "discovery" / "Valorant", project / "discovery" / "VALORANT"]
    monkeypatch.setattr(regions, "_discovery_folders", lambda p: listing)
    with caplog.at_level("INFO"):
        run = _group(project, "Valorant 2026-01-01 10.00.00.mp4")
    assert list(run.by_game) == ["valorant"] and len(run.by_game["valorant"]) == 1
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    assert regions.discovery_dir(project, "valorant") == project / "discovery" / "VALORANT"
    assert not (project / "discovery").exists()


def test_game_given_by_the_user_is_still_refused_when_a_preset_differs_in_case(home: Path) -> None:
    presets = home / "projects" / "p" / "hud_presets"
    _preset(presets, "valorant")
    with pytest.raises(jsonout.ArgumentError, match="'valorant' exists"):
        _group(home / "projects" / "p", "x.mp4", game="Valorant")


@pytest.mark.parametrize(
    ("presets", "folders", "key", "problem"),
    [
        (["valorant"], ["Valorant"], "valorant", None),  # the preset's own name: no clash
        (["valorant"], ["Valorant"], "Valorant", "valorant.json"),  # names the file to rename
        ([], ["Valorant"], "valorant", "Valorant"),  # no preset: the folder is the twin
        (["straße"], [], "strasse", None),  # NTFS and APFS keep ß and ss apart
        (["valorant"], [], "valorant".translate({c: c + 0xFEE0 for c in range(97, 123)}), None),
        (["café"], [], "café", "café.json"),  # composed and decomposed are one name
    ],
)
def test_a_game_key_is_refused_naming_the_file_or_folder_it_clashes_with(
    tmp_path: Path, monkeypatch, presets: list[str], folders: list[str], key: str, problem
) -> None:
    """#1859: presets decide, folders follow (both spellings were refused, each pointing at the
    other); names merge as a file system merges them (NFC + lower), not by ``casefold``."""
    from cutpoint.events import regions  # noqa: PLC0415

    project = tmp_path / "proj"
    for stem in presets:
        _preset(project / "hud_presets", stem)
    for name in folders:
        (project / "discovery" / name).mkdir(parents=True)
    monkeypatch.setattr(regions.paths, "presets_dir", lambda: tmp_path / "user-presets")
    got = regions.game_key_clash(key, project)
    assert got is None if problem is None else problem in (got or "")


@pytest.mark.parametrize(
    ("listing", "key", "adopted"),
    [
        (["maße"], "masse", "masse"),  # ß is not ss
        (["ﬁfa"], "fifa", "fifa"),  # a ligature is not its letters
        (["Masse"], "maße", "maße"),
        (["café"], "café", "café"),
    ],
)
def test_a_detected_key_is_adopted_only_where_a_file_system_merges_the_names(
    tmp_path: Path, monkeypatch, listing: list[str], key: str, adopted: str
) -> None:
    from cutpoint.events import regions  # noqa: PLC0415

    for stem in listing:
        _preset(tmp_path / "proj" / "hud_presets", stem)
    monkeypatch.setattr(regions.paths, "presets_dir", lambda: tmp_path / "user-presets")
    assert regions.adopt_key(key, tmp_path / "proj") == (adopted, [])


@pytest.mark.parametrize("key", ["Halo: Infinite", "a/b: c", "Wait..."])
def test_the_warning_for_a_preset_game_that_is_no_name_gives_the_reason_without_the_key(
    key: str,
) -> None:
    """The reason is its own text: it is not cut out of a message that holds the key."""
    reason = pipeline.game_key_reason(key)
    assert reason and key not in reason
    assert (
        pipeline.game_key_problem(key)
        == f"HUD preset key {key!r} (--game, or a preset's game): {reason}"
    )


def _install(project: Path, game: str, caplog) -> tuple[dict, list[str]]:
    from cutpoint.events import discover_run  # noqa: PLC0415

    run = object.__new__(discover_run.DiscoverRun)
    run.project, run.scope, run.out = project, "project", {game: {}}
    with caplog.at_level("WARNING"):
        run._install_preset(game, {"game": game, "regions": []})
    return run.out[game], [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


def test_an_install_beside_a_discovery_folder_in_another_spelling_is_saved(
    tmp_path: Path, caplog
) -> None:
    """The run has used its discovery folder: a folder twin is no obstacle to saving the preset
    (a finished discovery was dropped)."""
    project = tmp_path / "proj"
    (project / "discovery" / "valorant").mkdir(parents=True)
    out, warnings = _install(project, "Valorant", caplog)
    assert out["installed"] is True and warnings == []
    assert (project / "hud_presets" / "Valorant.json").is_file()


def test_an_install_beside_a_preset_in_another_spelling_is_not_saved_and_says_so(
    tmp_path: Path, caplog
) -> None:
    project = tmp_path / "proj"
    _preset(project / "hud_presets", "valorant")
    file = project / "hud_presets" / "valorant.json"
    before = file.read_bytes()
    out, warnings = _install(project, "Valorant", caplog)
    assert "installed" not in out and file.read_bytes() == before
    assert [p.name for p in file.parent.iterdir()] == ["valorant.json"]
    (warning,) = warnings
    assert "Not installing the discovered HUD preset for 'Valorant'" in warning
    assert "named 'valorant' exists" in warning and str(file) in warning
    assert str(project / "discovery" / "Valorant") in warning and "use that name" not in warning
    assert "remove or rename that preset" in warning


def _discover(project: Path, monkeypatch, game: str) -> list[object]:
    ran: list[object] = []
    monkeypatch.setattr(
        discover, "discover_regions", lambda *a, **k: ran.append(a) or {"regions": []}
    )
    src = SimpleNamespace(path=Path("/synthetic/footage/session.mp4"))
    pipeline._discover(project, [src], OcrParams(game=game), None, 1, "project")
    return ran


def test_discovery_refuses_a_path_as_game(tmp_path: Path, monkeypatch) -> None:
    project = tmp_path / "proj"
    with pytest.raises(jsonout.ArgumentError):
        _discover(project, monkeypatch, "../../escaped")
    assert not (tmp_path / "escaped").exists() and not (project / "discovery").exists()


@pytest.mark.parametrize("game", ["../../escaped", "Made Up: Game", "foo."])
def test_a_preset_game_that_is_no_plain_name_is_kept_but_not_rediscovered(
    tmp_path: Path, monkeypatch, caplog, game: str
) -> None:
    """A project preset whose ``game`` is a path or holds ":" and whose ``match`` hint names
    the source: a WARNING naming the preset; no discovery runs and no preset is written."""
    project = tmp_path / "proj"
    presets = project / "hud_presets"
    presets.mkdir(parents=True)
    preset = presets / "x.json"
    preset.write_text(json.dumps({"game": game, "match": ["session"], "regions": []}), "utf-8")
    monkeypatch.setattr(pipeline, "load_preset", lambda key, project=None: key == game or None)
    before = sorted(tmp_path.rglob("*"))
    with caplog.at_level("WARNING"):
        ran = _discover(project, monkeypatch, "auto")
    assert ran == [] and sorted(tmp_path.rglob("*")) == before
    (warning,) = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert str(preset) in warning and repr(game) in warning and "not refitted" in warning


def test_a_preset_game_that_is_no_plain_name_and_does_not_load_uses_the_first_guess(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    from cutpoint.events import regions  # noqa: PLC0415

    project = tmp_path / "proj"
    presets = project / "hud_presets"
    presets.mkdir(parents=True)
    preset = presets / "x.json"
    preset.write_text(json.dumps({"game": "a/b", "match": ["session"]}), "utf-8")
    monkeypatch.setattr(pipeline, "load_preset", lambda key, project=None: None)
    with caplog.at_level("WARNING"):
        ran = _discover(project, monkeypatch, "auto")
    guess = regions.first_guess("/synthetic/footage/session.mp4", project)
    assert [a[1] for a in ran] == [project / "discovery" / guess]
    assert any(str(preset) in r.getMessage() for r in caplog.records)
    assert not (tmp_path / "a").exists()
