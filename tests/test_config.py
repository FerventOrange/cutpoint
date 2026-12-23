"""Tests for config.json validation (player_tags, pano) and the stitch drive warning."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

from conftest import envelope, messages, set_config, write
from cutpoint import cli, config
from cutpoint.pano import project, stitch

# -- player_tags ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "want"),
    [
        ("Me", ("Me",)),  # a single string becomes a list
        (["Me", "", "   ", "\t", "Other"], ("Me", "Other")),  # blank names dropped
        ("   ", ()),
    ],
)
def test_player_tags_normalised(home, value, want):
    set_config(home, player_tags=value)
    assert config.player_tags() == want


# -- boolean options: vision, vision_detect, visual_index, vision_detect_all, ocr_det_skip ----


class Option(NamedTuple):
    """A true/false option of config.json that ``--<flag>`` / ``--no-<flag>`` override."""

    key: str
    read: Callable[[], Any]  # its reader in cutpoint.config
    unset: Any  # what the reader gives when config.json has no value
    flag: str
    no_flag: str


OPTIONS = [
    Option("vision", lambda: config.get_config().vision, None, "--vision", "--no-vision"),
    Option(
        "vision_detect",
        lambda: config.get_config().vision_detect,
        None,
        "--vision-detect",
        "--no-vision-detect",
    ),
    Option(
        "visual_index",
        config.visual_index_default,
        False,
        "--visual-index",
        "--no-visual-index",
    ),
    Option(
        "vision_detect_all",
        config.vision_detect_all_default,
        False,
        "--vision-detect-all",
        "--no-vision-detect-all",
    ),
    Option(
        "ocr_det_skip",
        config.ocr_det_skip_default,
        False,
        "--ocr-det-skip",
        "--no-ocr-det-skip",
    ),
]
OPTION_IDS = [o.key for o in OPTIONS]
# the options the edit command hands on (its --vision is covered through analyze)
EDIT_OPTIONS = [o for o in OPTIONS if o.key != "vision"]


def _set(home: Path, opt: Option, value: Any) -> None:
    if value is not None:
        set_config(home, **{opt.key: value})


def _handed_on(monkeypatch, command: str, video: Path, argv: list[str], kw: str) -> list:
    """What ``cutpoint <command> VIDEO ARGV`` hands to its work as ``kw``, the work stubbed."""
    seen: list = []
    if command == "analyze":
        import cutpoint.analyze  # noqa: PLC0415

        monkeypatch.setattr(cutpoint.analyze, "analyze", lambda *a, **k: seen.append(k[kw]))
    else:
        monkeypatch.setattr("cutpoint.edit.run_edit", lambda *a, **k: seen.append(k[kw]))
    assert cli.main([command, str(video), "--out", "p", *argv]) == 0
    return seen


@pytest.mark.parametrize("opt", OPTIONS, ids=OPTION_IDS)
def test_option_is_off_unless_true(home, opt):
    for data, want in (
        ({}, opt.unset),
        ({opt.key: None}, opt.unset),
        ({opt.key: True}, True),
        ({opt.key: False}, False),
    ):
        set_config(home, **data)
        config.get_config.cache_clear()
        assert opt.read() is want, data


@pytest.mark.parametrize("value", ["true", 1, [True]])
@pytest.mark.parametrize("opt", OPTIONS, ids=OPTION_IDS)
def test_option_must_be_a_boolean(home, opt, value):
    set_config(home, **{opt.key: value})
    with pytest.raises(ValueError, match=rf"{opt.key} must be true or false"):
        config.get_config()


@pytest.mark.parametrize(
    ("cfg", "use", "want"),
    [
        (None, None, "unset"),
        (False, "flag", True),
        (True, None, True),
        (True, "no_flag", False),  # the flag wins over the config
    ],
)
@pytest.mark.parametrize("opt", OPTIONS, ids=OPTION_IDS)
def test_analyze_option_flag_wins_else_config(home, tmp_path, monkeypatch, opt, cfg, use, want):
    _set(home, opt, cfg)
    argv = [getattr(opt, use)] if use else []
    video = write(tmp_path / "a.mp4")
    seen = _handed_on(monkeypatch, "analyze", video, argv, opt.key)
    assert seen == [opt.unset if want == "unset" else want]


@pytest.mark.parametrize("cfg", [None, True], ids=["flag", "config"])
@pytest.mark.parametrize("opt", EDIT_OPTIONS, ids=[o.key for o in EDIT_OPTIONS])
def test_edit_hands_the_option_on(home, tmp_path, monkeypatch, opt, cfg):
    """The flag and the config value reach ``edit`` (the same resolver as ``analyze``)."""
    _set(home, opt, cfg)
    video = write(tmp_path / "a.mp4")
    seen = _handed_on(monkeypatch, "edit", video, [] if cfg else [opt.flag], opt.key)
    assert seen == [True]


# -- vision ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [0.3, -0.1, "0.3", [0.3]])
def test_an_old_vision_time_share_is_ignored(home, value):
    """#1708: the vision time cap is gone; a config.json that still has the key loads."""
    set_config(home, vision_time_share=value)
    assert not hasattr(config.get_config(), "vision_time_share")


def test_vision_is_read_from_cutpoint_config(home, tmp_path, monkeypatch):
    other = write(tmp_path / "elsewhere" / "c.json", json.dumps({"vision": True}))
    write(home / "config.json", json.dumps({"vision": False}))
    monkeypatch.setenv("CUTPOINT_CONFIG", str(other))
    config.get_config.cache_clear()
    assert config.get_config().vision is True


def test_example_config_has_the_default_vision_setting(home):
    """#1477: copying config.example.json must not change vision: no key, as with no config."""
    set_config(home)
    bare = cli._vision(SimpleNamespace(vision=None))
    example = Path(__file__).resolve().parent.parent / "config.example.json"
    write(home / "config.json", example.read_text(encoding="utf-8"))
    config.get_config.cache_clear()
    assert config.get_config().vision is None
    assert cli._vision(SimpleNamespace(vision=None)) == bare


# -- pano_config ----------------------------------------------------------------------


def test_pano_config_non_object_raises(home):
    set_config(home, pano=["a"])
    with pytest.raises(ValueError, match="'pano' must be an object"):
        project.pano_config()


# -- stitch._warn_system_drive ----------------------------------------------------------
windows_only = pytest.mark.skipif(os.name != "nt", reason="drive letters are Windows-only")


def make_clips(n: int = 2) -> list:
    return [SimpleNamespace(duration=1800.0) for _ in range(n)]


@windows_only
@pytest.mark.parametrize(
    ("pano", "drive_is_tmp", "warns"),
    [
        ({}, True, True),
        ({"stitched_dir": "configured"}, True, False),
        ({}, False, False),
    ],
    ids=["unset-on-system-drive", "stitched-dir-configured", "output-on-another-drive"],
)
def test_warn_system_drive(tmp_path, monkeypatch, caplog, pano, drive_is_tmp, warns):
    pano = {k: str(tmp_path) if v == "configured" else v for k, v in pano.items()}
    monkeypatch.setattr(stitch, "pano_config", lambda: pano)
    drive = tmp_path.resolve().drive
    other = "Q:" if drive.upper() != "Q:" else "R:"
    monkeypatch.setenv("SystemDrive", drive if drive_is_tmp else other)
    with caplog.at_level(logging.WARNING, logger=stitch.logger.name):
        stitch._warn_system_drive(tmp_path / "out", make_clips(2))
    got = messages(caplog, logger=stitch.logger.name)
    if not warns:
        assert got == []
        return
    (msg,) = got
    assert "system drive" in msg and "2 clip(s)" in msg and "stitched_dir" in msg
    assert "54 GB" in msg  # 2 clips of 30 min: 1 h at 45 GB/h plus 20 %


# -- update_config --------------------------------------------------------------------


def put(values, remove=()):
    """Set ``values`` and drop ``remove`` in config.json; returns the object written."""
    return config.update_config(lambda _data: (values, remove))


def test_update_config_creates_the_file_and_refreshes_the_cache(home):
    target = home / "projects-here"
    assert config.projects_dir() != target  # primes the cache
    assert put({"projects_dir": str(target)}) == {"projects_dir": str(target)}
    written = home / "config.json"
    assert json.loads(written.read_text(encoding="utf-8")) == {"projects_dir": str(target)}
    assert config.projects_dir() == target


@pytest.mark.parametrize(
    ("text", "indent"),
    [
        ('{\n    "b": 1,\n    "a": 2\n}', "    "),
        ('{\n\t"b": 1,\n\t"a": 2\n}', "\t"),
        ('{"b": 1, "a": 2}', "  "),
    ],
)
def test_update_config_keeps_keys_order_and_indent(home, text, indent):
    path = write(home / "config.json", text)
    put({"a": 3})
    put({"c": 4})
    out = path.read_text(encoding="utf-8")
    assert json.loads(out) == {"b": 1, "a": 3, "c": 4}
    assert list(json.loads(out)) == ["b", "a", "c"]
    assert f'\n{indent}"b": 1' in out
    assert not list(home.glob("*.tmp")) and [p.name for p in home.iterdir()] == ["config.json"]


def test_update_config_refuses_an_invalid_file_and_leaves_it(home):
    path = write(home / "config.json", "{oops")
    with pytest.raises(ValueError, match="Invalid config file"):
        put({"projects_dir": "x"})
    assert path.read_text(encoding="utf-8") == "{oops"
    write(path, "[1]")
    with pytest.raises(ValueError, match="expected a JSON object"):
        put({"projects_dir": "x"})
    assert path.read_text(encoding="utf-8") == "[1]"


def test_update_config_writes_several_keys_at_once_and_drops_others(home):
    path = write(home / "config.json", '{"b": 1, "old": 2}')
    put({"vision": True, "projects_dir": "x"}, ("old", "missing"))
    want = {"b": 1, "vision": True, "projects_dir": "x"}
    assert json.loads(path.read_text(encoding="utf-8")) == want


def test_resolve_projects_dir_prefers_env_then_data_then_default(tmp_path, monkeypatch):
    assert config.resolve_projects_dir({}) == config.paths.default_projects_dir()
    assert config.resolve_projects_dir({"projects_dir": str(tmp_path / "cfg")}) == tmp_path / "cfg"
    monkeypatch.setenv("CUTPOINT_PROJECTS_DIR", str(tmp_path / "env"))
    got = config.resolve_projects_dir({"projects_dir": str(tmp_path / "cfg")})
    assert got == tmp_path / "env"


# -- source_remap_exclude with mapped drives (#193) -------------------------------------


def _fake_unc(path: str) -> str:
    """``config.unc_path`` with ``Q:`` mapped to ``\\\\nas\\share`` (no real drive, any OS)."""
    if re.match(r"^[Qq]:(?:[\\/]|$)", path):
        return r"\\nas\share" + path[2:].replace("/", "\\")
    return path


@pytest.mark.parametrize(
    ("exclude", "typed", "excluded"),
    [
        (r"Q:\Footage\skip\*", r"\\nas\share\Footage\skip\x.mp4", True),
        (r"\\nas\share\Footage\skip\*", r"Q:\Footage\skip\x.mp4", True),
        (r"q:\footage\SKIP\*", r"\\NAS\share\Footage\skip\x.mp4", True),
        (r"Q:\Footage\skip\*", r"\\other\share\Footage\skip\x.mp4", False),
        (r"R:\Footage\skip\*", r"\\nas\share\Footage\skip\x.mp4", False),
    ],
    ids=[
        "drive-glob-unc-source",
        "unc-glob-drive-source",
        "other-case",
        "other-share",
        "unmapped-drive-not-converted",
    ],
)
def test_remap_exclude_matches_mapped_drive_and_unc_spellings(
    home, monkeypatch, exclude, typed, excluded
):
    """#193: a ``Q:`` exclude also excludes the ``\\\\server\\share`` spelling, and back."""
    monkeypatch.setattr(config, "unc_path", _fake_unc)
    set_config(home, source_remap_exclude=[exclude])
    assert config._remap_excluded(typed) is excluded


@pytest.mark.parametrize("exclude", [[], [r"Q:\Footage\skip\*"]], ids=["no-exclude", "drive-glob"])
def test_remap_source_keeps_a_unc_source_excluded_by_a_drive_glob(
    home, tmp_path, monkeypatch, exclude
):
    """#193: a UNC-recorded source excluded in drive form is read where it is, not remapped."""
    monkeypatch.setattr(config, "unc_path", _fake_unc)
    monkeypatch.setattr(config, "_prefix_forms", lambda p: (config.windows_norm(p),))
    copy = write(tmp_path / "copy" / "skip" / "x.mp4")
    set_config(
        home,
        source_remap={r"\\nas\share\Footage": str(tmp_path / "copy")},
        source_remap_exclude=exclude,
    )
    typed = r"\\nas\share\Footage\skip\x.mp4"
    assert config.remap_source(typed) == (Path(typed) if exclude else copy)


# -- wrongly typed values and file encodings, through the CLI ---------------------------


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("projects_dir", 5),
        ("source_remap", {"D:/": 5}),
        ("source_remap_exclude", "D:/"),
        ("player_tags", 5),
    ],
)
def test_wrongly_typed_config_value_is_one_error_not_a_traceback(home, caplog, key, value):
    """#138/#140: a wrongly typed config.json value exits 1 with one ERROR naming file and key."""
    set_config(home, **{key: value})
    assert cli.main(["paths"]) == 1
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert str(home / "config.json") in errors[0].getMessage()
    assert key in errors[0].getMessage()
    if (key, value) == ("player_tags", 5):
        assert "player_tags must be a list" in errors[0].getMessage()
    assert all(r.exc_info is None for r in caplog.records)


@pytest.mark.parametrize("value", [[1], True, {"gb": 5}])
def test_cache_max_size_of_the_wrong_type_is_one_error(home, caplog, value):
    """#1511: ``cache_max_size`` that is no size or number exits 1 with one ERROR, as the other
    keys (a string that is no size is a warning, see test_cache_cap)."""
    set_config(home, cache_max_size=value)
    assert cli.main(["paths"]) == 1
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1 and "cache_max_size must be a size" in errors[0].getMessage()


@pytest.mark.parametrize(
    ("data", "want"),
    [({"color": None}, "off"), ({"color": "underwater"}, "underwater")],
)
def test_color_config_default(home, data, want):
    set_config(home, **data)
    assert config.color_default() == want


@pytest.mark.parametrize("value", ["Auto"])  # case matters
def test_color_config_with_an_unknown_mode_is_one_error(home, caplog, value):
    set_config(home, color=value)
    assert cli.main(["paths"]) == 1
    assert "color is" in caplog.text and "expected one of off, auto, underwater" in caplog.text


def test_config_encoding_bom_loads_and_utf16_is_one_clear_error(home, caplog):
    """#140 follow-up: a BOM (PowerShell 5.1) loads; UTF-16 is one error saying to save as UTF-8."""
    home.mkdir(parents=True, exist_ok=True)
    path = home / "config.json"
    path.write_bytes(b'\xef\xbb\xbf{"player_tags": ["Me"]}')
    config.get_config.cache_clear()
    assert config.player_tags() == ("Me",)
    path.write_text('{"player_tags": ["Me"]}', encoding="utf-16")
    config.get_config.cache_clear()
    assert cli.main(["paths"]) == 1
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert str(path) in errors[0].getMessage()
    assert "not UTF-8 text" in errors[0].getMessage()


# -- --context (#1068) ----------------------------------------------------------------


def test_analyze_and_edit_hand_the_context_on(home, tmp_path, monkeypatch):
    import cutpoint.analyze  # noqa: PLC0415

    video = write(tmp_path / "a.mp4")
    seen: list = []
    monkeypatch.setattr(cutpoint.analyze, "analyze", lambda *a, **kw: seen.append(kw["context"]))
    monkeypatch.setattr("cutpoint.edit.run_edit", lambda *a, **kw: seen.append(kw["context"]))
    for command in ("analyze", "edit"):
        assert cli.main([command, str(video), "--out", "p"]) == 0
        assert cli.main([command, str(video), "--out", "p", "--context", "chest mount"]) == 0
    assert seen == [None, "chest mount", None, "chest mount"]


# -- vision_detect_all (#1069) ----------------------------------------------------------


def test_analyze_vision_detect_all_is_for_auto_only(home, tmp_path, monkeypatch):
    import cutpoint.analyze  # noqa: PLC0415

    video = write(tmp_path / "a.mp4")
    seen: list = []
    monkeypatch.setattr(
        cutpoint.analyze, "analyze", lambda *a, **kw: seen.append(kw["vision_detect_all"])
    )
    argv = ["analyze", str(video), "--out", "p", "--vision-detect-all"]
    assert cli.main([*argv, "--style", "gaming"]) == 0
    assert seen == [False]


@pytest.mark.parametrize(
    ("cfg", "detect", "argv"),
    [
        (True, None, ["--no-vision-detect"]),  # --no-vision-detect wins over the config's option
        (True, False, []),  # "vision_detect": false wins over the config's option
    ],
)
def test_vision_detect_all_yields_to_vision_detect_off(
    home, tmp_path, monkeypatch, cfg, detect, argv
):
    set_config(
        home,
        **({} if cfg is None else {"vision_detect_all": cfg}),
        **({} if detect is None else {"vision_detect": detect}),
    )
    video = write(tmp_path / "a.mp4")
    assert _handed_on(monkeypatch, "analyze", video, argv, "vision_detect_all") == [False]


def test_vision_detect_all_turns_the_detection_on_over_the_config_s_false(
    home, tmp_path, monkeypatch
):
    """An explicit --vision-detect-all beats "vision_detect": false (on, quiet: None)."""
    set_config(home, vision_detect=False)
    video = write(tmp_path / "a.mp4")
    argv = ["--vision-detect-all"]
    assert _handed_on(monkeypatch, "analyze", video, argv, "vision_detect") == [None]
    assert _handed_on(monkeypatch, "analyze", video, argv, "vision_detect_all") == [True]


@pytest.mark.parametrize("cfg", [None, True], ids=["flag", "config"])
def test_detect_hands_vision_detect_all_on(home, tmp_path, monkeypatch, cfg):
    from cutpoint import category  # noqa: PLC0415

    if cfg:
        set_config(home, vision_detect_all=True)
    video = write(tmp_path / "a.mp4")
    seen: list = []
    real = category.footage_vision

    def spy(*args, **kw):
        seen.append(args[4] if len(args) > 4 else kw.get("every_source"))
        return real(*args, **kw)

    monkeypatch.setattr(category, "footage_vision", spy)
    monkeypatch.setattr(
        category,
        "probe_source",
        lambda src, vision=None: category.SourceProbe(str(src), 60.0, True),
    )
    assert cli.main(["detect", str(video), *([] if cfg else ["--vision-detect-all"])]) == 0
    assert seen == [True]


@pytest.mark.parametrize("argv", [["--no-vision-detect"], []])
def test_no_vision_detect_turns_vision_detect_all_off_with_an_info_line(
    home, tmp_path, monkeypatch, caplog, argv
):
    import cutpoint.analyze  # noqa: PLC0415

    set_config(home, vision_detect_all=True, **({} if argv else {"vision_detect": False}))
    video = write(tmp_path / "a.mp4")
    monkeypatch.setattr(cutpoint.analyze, "analyze", lambda *a, **kw: None)
    with caplog.at_level(logging.INFO):
        assert cli.main(["analyze", str(video), "--out", "p", *argv]) == 0
    [line] = [m for m in messages(caplog, "INFO") if "--vision-detect-all is off" in m]
    assert "detection's vision is off" in line
    assert not messages(caplog, "WARNING")


@pytest.mark.parametrize("command", ["analyze", "edit", "detect"])
def test_vision_detect_all_with_no_vision_detect_is_bad_args(
    home, tmp_path, monkeypatch, capsys, command
):
    """--vision-detect-all needs the detection's vision: with --no-vision-detect it is refused
    before any work (exit 2, ``bad_args`` in the --json envelope). detect has no --vision any
    more (it rates nothing): the parser rejects it."""
    import cutpoint.analyze  # noqa: PLC0415
    from cutpoint import category  # noqa: PLC0415

    video = write(tmp_path / "a.mp4")
    monkeypatch.setattr(cutpoint.analyze, "analyze", lambda *a, **k: pytest.fail("analyzed"))
    monkeypatch.setattr("cutpoint.edit.run_edit", lambda *a, **k: pytest.fail("edited"))
    monkeypatch.setattr(category, "footage_vision", lambda *a, **k: pytest.fail("detected"))
    argv = [command, str(video), "--vision-detect-all", "--no-vision-detect", "--json"]
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    error = envelope(capsys.readouterr().out)["error"]
    assert error["code"] == "bad_args" and "--no-vision-detect" in error["message"]
    if command == "detect":
        with pytest.raises(SystemExit) as exc:
            cli.main(["detect", str(video), "--vision"])
        assert exc.value.code == 2


def test_vision_detect_all_off_logs_nothing_about_no_vision(home, tmp_path, monkeypatch, caplog):
    import cutpoint.analyze  # noqa: PLC0415

    video = write(tmp_path / "a.mp4")
    monkeypatch.setattr(cutpoint.analyze, "analyze", lambda *a, **kw: None)
    with caplog.at_level(logging.INFO):
        assert cli.main(["analyze", str(video), "--out", "p", "--no-vision"]) == 0
    assert not [m for m in messages(caplog, "INFO") if "vision-detect-all" in m]


def test_updates_from_stale_reads_both_survive(home):
    """The route pattern that lost a change: read, change elsewhere, write back (#1085 A255)."""
    put({"assistant": {"provider": "ollama"}, "other": 1})
    stale = config.load_config_data()  # what an earlier read saw
    config.update_section("assistant", lambda s: {**s, "consent": ["a"]})
    config.update_section("assistant", lambda s: {**s, "frames_consent": {"p": ["b"]}})
    config.update_section("vision_assistant", lambda s: {**s, "consent": ["v"]})
    got = config.load_config_data()
    assert stale["assistant"] == {"provider": "ollama"}
    assert got["assistant"] == {
        "provider": "ollama",
        "consent": ["a"],
        "frames_consent": {"p": ["b"]},
    }
    assert got["vision_assistant"] == {"consent": ["v"]}
    assert got["other"] == 1
