from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from cutpoint import paths
from cutpoint.events import regions
from hud_fixtures import boxfeed, write_preset


@pytest.mark.parametrize(
    "name, func, default",
    [
        ("CONFIG", paths.config_file, "config.json"),
        ("CACHE_DIR", paths.cache_dir, "cache"),
    ],
)
def test_env_overrides_and_empty_falls_through(name, func, default, home, tmp_path, monkeypatch):
    assert func() == home / default
    monkeypatch.setenv("CUTPOINT_" + name, str(tmp_path / "cp"))
    assert func() == tmp_path / "cp"
    monkeypatch.setenv("CUTPOINT_" + name, "")  # empty counts as unset
    assert func() == home / default


def test_values_read_at_call_time(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTPOINT_HOME", str(tmp_path / "a"))
    assert paths.cache_dir() == tmp_path / "a" / "cache"
    monkeypatch.setenv("CUTPOINT_HOME", str(tmp_path / "b"))
    assert paths.cache_dir() == tmp_path / "b" / "cache"
    assert paths.presets_dir() == tmp_path / "b" / "presets"
    assert paths.default_stage_dir() == tmp_path / "b" / "stage"
    assert paths.default_projects_dir() == tmp_path / "b" / "projects"


def test_relative_home_becomes_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUTPOINT_HOME", str(Path("rel") / "home"))
    assert paths.home().is_absolute()
    assert paths.home() == tmp_path / "rel" / "home"
    assert paths.cache_dir() == tmp_path / "rel" / "home" / "cache"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows default")
def test_default_home_under_localappdata(tmp_path, monkeypatch):
    monkeypatch.delenv("CUTPOINT_HOME")
    assert paths.home() == tmp_path / "localappdata" / "cutpoint"
    assert paths.default_home() == paths.home()


def test_default_home_non_windows_uses_xdg(tmp_path, monkeypatch):
    monkeypatch.delenv("CUTPOINT_HOME")
    monkeypatch.setattr(paths.sys, "platform", "linux")
    assert paths.home() == tmp_path / "xdg" / "cutpoint"


def test_nothing_is_created(home):
    paths.cache_dir()
    paths.models_dir()
    paths.presets_dir()
    assert not home.exists()


# -- preset lookup order: project -> user -------------------------
@pytest.fixture
def preset_env(tmp_path, home):
    project = tmp_path / "proj"

    def put(folder: Path, tag: str, game: str = "foo") -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        f = folder / f"{game}.json"
        f.write_text(
            json.dumps({"game": game, "regions": [], "player_tags": [tag]}), encoding="utf-8"
        )
        return f

    return put, project, project / "hud_presets", paths.presets_dir()


def test_preset_lookup_order(preset_env):
    put, project, proj_dir, user_dir = preset_env
    pu = put(user_dir, "user")
    pp = put(proj_dir, "project")
    assert regions.preset_files(project) == [pp, pu]
    assert regions.preset_files() == [pu]
    assert regions.load_preset("foo", project).player_tags == ("project",)
    assert regions.load_preset("foo").player_tags == ("user",)
    pp.unlink()
    assert regions.load_preset("foo", project).player_tags == ("user",)
    pu.unlink()
    assert regions.load_preset("foo", project) is None


def test_preset_listing_cached_until_folder_changes(preset_env, monkeypatch):
    put, project, proj_dir, user_dir = preset_env
    pu = put(user_dir, "user")
    old = time.time_ns() - 10 * 10**9  # a settled folder: its listing is trusted
    os.utime(user_dir, ns=(old, old))
    globs = []
    real_glob = Path.glob

    def counting(self, pattern):
        globs.append(self)
        return real_glob(self, pattern)

    monkeypatch.setattr(Path, "glob", counting)
    assert regions.preset_files(project) == [pu]  # the project folder does not exist yet
    for _ in range(3):
        assert regions.preset_files(project) == [pu]
    assert globs == [user_dir]  # listed once, not on every call
    # a new file changes the folder's mtime: found at once
    pu2 = put(user_dir, "other", game="bar")
    assert regions.preset_files(project) == [pu2, pu]
    assert regions.load_preset("bar", project) is not None
    # a project folder created later is picked up
    pp = put(proj_dir, "project")
    assert regions.preset_files(project) == [pp, pu2, pu]


def test_preset_added_in_same_tick_is_found(preset_env):
    put, _, _, user_dir = preset_env
    pu = put(user_dir, "user")
    assert regions.preset_files() == [pu]
    pu2 = put(user_dir, "other", game="bar")  # right after the listing, same mtime tick
    assert regions.preset_files() == [pu2, pu]


def test_load_preset_matches_game_key_not_file_name(preset_env):
    _, _, _, user_dir = preset_env
    user_dir.mkdir(parents=True)
    (user_dir / "whatever.json").write_text(
        json.dumps({"game": "bar", "regions": []}), encoding="utf-8"
    )
    assert regions.load_preset("bar") is not None
    assert regions.load_preset("whatever") is None
    assert regions.load_preset("") is None and regions.load_preset(None) is None


def test_invalid_preset_file_ignored(preset_env):
    _, _, _, user_dir = preset_env
    user_dir.mkdir(parents=True)
    (user_dir / "foo.json").write_text("[1, 2]", encoding="utf-8")
    assert regions.load_preset("foo") is None


# -- no game presets ship: lookups must cope with no preset folders at all
def test_lookups_without_presets(tmp_path, home):
    proj = tmp_path / "proj"
    assert regions.preset_files() == []
    assert regions.load_preset("boxfeed", proj) is None
    assert regions.preset_for_path("/x/anything.mp4", project=proj) is None
    write_preset(paths.presets_dir(), boxfeed(match=["box"]))
    assert regions.load_preset("boxfeed") is not None
    assert regions.preset_for_path("/x/box.mp4") == "boxfeed"


def test_old_builtin_flag_is_ignored(preset_env, caplog):
    """``"builtin": true`` (older presets) is an unknown key: a normal preset, no warning."""
    _, _, _, user_dir = preset_env
    f = write_preset(user_dir, boxfeed(builtin=True))
    with caplog.at_level("WARNING"):
        p = regions.load_preset("boxfeed")
    assert p.path == f
    assert set(regions.GENERIC_BANNERS) <= set(p.phrases)
    assert "phrases" in p.key()
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


@pytest.mark.parametrize("path", ["D:/Box Feed 2025.mp4", "/x/BOXES/match.mp4"])
def test_preset_for_path_uses_match_hints_case_insensitively(preset_env, path):
    _, _, _, user_dir = preset_env
    write_preset(user_dir, boxfeed(match=["box feed", "boxes"]))
    assert regions.preset_for_path(path) == "boxfeed"
    assert regions.preset_for_path("/x/other.mp4") is None


def test_preset_for_path_override(preset_env):
    _, _, _, user_dir = preset_env
    write_preset(user_dir, boxfeed(match=["box"]))
    assert regions.preset_for_path("/x/box.mp4", override="mine") == "mine"
    assert regions.preset_for_path("/x/box.mp4", override="auto") == "boxfeed"


def test_preset_for_path_order_project_user(preset_env):
    _, project, proj_dir, user_dir = preset_env
    write_preset(user_dir, boxfeed(game="from-user", match=["clip"]))
    assert regions.preset_for_path("/x/clip.mp4", project=project) == "from-user"
    write_preset(proj_dir, boxfeed(game="from-project", match=["clip"]))
    assert regions.preset_for_path("/x/clip.mp4", project=project) == "from-project"
    assert regions.preset_for_path("/x/clip.mp4") == "from-user"  # no project: user first


def test_preset_for_path_sorted_within_folder(preset_env):
    _, _, _, user_dir = preset_env
    for game in ("zeta", "alpha", "mid"):  # written out of order
        write_preset(user_dir, boxfeed(game=game, match=["clip"]))
    assert regions.preset_for_path("/x/clip.mp4") == "alpha"


@pytest.mark.parametrize(
    "hint, path",
    [
        ("café cup", "/x/Café Cup 1.mp4"),  # composed hint, decomposed file name
        ("café cup", "/x/CAFÉ CUP 1.mp4"),  # decomposed hint, composed file name
    ],
)
def test_preset_for_path_ignores_the_unicode_normalisation_form(preset_env, hint, path):
    """#1728: a hint matches a file name that spells the same characters, NFC or NFD."""
    _, _, _, user_dir = preset_env
    write_preset(user_dir, boxfeed(match=[hint]))
    assert regions.preset_for_path(path) == "boxfeed"
    assert regions.preset_for_path("/x/cafe cup.mp4") is None


def _windows_reads_as_device(name: str) -> bool:
    head = name.split(".")[0].rstrip(" ").lower()
    return head in {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"{p}{i}" for p in ("com", "lpt") for i in [*"123456789", "\u00b9", "\u00b2", "\u00b3"]),
    }


def test_game_keys_get_file_names_every_os_accepts_and_never_share_one():
    """#1729: a key that is a Windows device name is escaped; every key keeps its own name."""
    keys = [
        "con",
        "CON",
        "nul.x",
        "Com1",
        "lpt9",
        "aux ",
        "con~",
        "con~~",
        "con.",
        "boxfeed",
        "console",
        "com10",
        "com\u00b9",
        "LPT\u00b3.x",
    ]
    stems = [regions.key_stem(k) for k in keys]
    assert len(set(stems)) == len(keys)
    assert not [s for s in stems if _windows_reads_as_device(f"{s}.json")]
    assert [regions.stem_key(s) for s in stems] == keys
    assert regions.key_stem("boxfeed") == "boxfeed" and regions.key_stem("com10") == "com10"


def _install(folder_scope, project, game):
    from types import SimpleNamespace  # noqa: PLC0415

    from cutpoint.events.discover_run import DiscoverRun  # noqa: PLC0415

    run = SimpleNamespace(scope=folder_scope, project=project, out={game: {}})
    DiscoverRun._install_preset(run, game, {"game": game, "match": ["conv"], "regions": []})  # type: ignore[arg-type]
    return run.out[game]["preset"]


def test_a_discovered_preset_of_a_reserved_key_is_saved_under_a_usable_name(preset_env):
    _, project, _, user_dir = preset_env
    saved = Path(_install("user", project, "con"))
    assert saved == user_dir / "con~.json"
    assert regions.load_preset("con").path == saved
    assert regions.preset_for_path("/x/conv.mp4") == "con"
    assert regions.key_path(project / "discovery", "con").name == "con~"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot hold a file named con.json")
def test_a_preset_saved_under_a_reserved_name_before_still_loads_and_is_updated_in_place(
    preset_env,
):
    """#1729: ``con.json`` (game ``con``) and ``aux.json`` (no ``game`` key) made on Linux or
    macOS keep working; installing ``con`` again writes that file, not a second one."""
    _, project, _, user_dir = preset_env
    user_dir.mkdir(parents=True)
    (user_dir / "con.json").write_text(json.dumps({"game": "con", "regions": []}), "utf-8")
    (user_dir / "aux.json").write_text(json.dumps({"regions": []}), "utf-8")
    assert regions.load_preset("con").path == user_dir / "con.json"
    assert regions.load_preset("aux").path == user_dir / "aux.json"
    _install("user", project, "con")
    assert sorted(p.name for p in user_dir.iterdir()) == ["aux.json", "con.json"]
    assert json.loads((user_dir / "con.json").read_text("utf-8"))["match"] == ["conv"]


def test_a_key_that_is_another_keys_escaped_name_keeps_its_own_file(preset_env):
    """An installed ``con`` must not be overwritten by installing ``con~``."""
    _, project, _, user_dir = preset_env
    first = Path(_install("user", project, "con"))
    second = Path(_install("user", project, "con~"))
    assert first != second and sorted(p.name for p in user_dir.iterdir()) == [
        "con~.json",
        "con~~.json",
    ]
    assert regions.load_preset("con").path == first
    assert regions.load_preset("con~").path == second
    assert regions.key_path(project / "discovery", "con") != regions.key_path(
        project / "discovery", "con~"
    )
