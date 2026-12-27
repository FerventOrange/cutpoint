from __future__ import annotations

import logging
import re
import subprocess
import sys
from pathlib import Path

import pytest

import cutpoint
import cutpoint.analyze
from cutpoint import cli, hub, mix
from cutpoint.assistant import cliproxy


@pytest.mark.parametrize(
    ("argv", "word"),
    [
        (["--help"], "paths"),
        (["events", "--help"], "events"),
        (["edit", "--help"], "--kind"),
        (["paths", "--help"], "--json"),
        (["detect", "--help"], "--json"),
    ],
)
def test_help_exits_zero(capsys, argv, word):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 0
    assert word in capsys.readouterr().out


PLAYER_COMMANDS = {
    "events": ["events", "p"],
    "analyze": ["analyze", "a.mp4"],
    "edit": ["edit", "a.mp4"],
}


@pytest.mark.parametrize("command", PLAYER_COMMANDS)
@pytest.mark.parametrize(
    ("flags", "want"),
    [
        ([], []),  # optional: nothing changes without it
        (["--player", "Ash"], ["Ash"]),
        (["--player", "Ash", "--player", "Bo Peep"], ["Ash", "Bo Peep"]),  # repeatable
        (["--player=-x"], ["-x"]),  # a leading dash needs the = form, as for --context
    ],
)
def test_player_parses_alike_for_events_analyze_and_edit(command, flags, want):
    args = cli.build_parser().parse_args([*PLAYER_COMMANDS[command], *flags])
    assert args.player == want


def test_player_has_one_definition_for_events_analyze_and_edit():
    """The three commands share the --player option's help (events.cli.add_player_argument)."""
    import argparse  # noqa: PLC0415

    (subs,) = (a for a in cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    helps = {subs.choices[c]._option_string_actions["--player"].help for c in PLAYER_COMMANDS}
    assert len(helps) == 1 and "your in-game name(s), repeatable" in helps.pop()


def test_paths_command_uses_isolated_home(home, capsys):
    assert cli.main(["paths"]) == 0
    out = capsys.readouterr().out
    assert not out.startswith("{")  # the text report, not the --json envelope
    assert str(home) in out
    for key in (
        "home",
        "config",
        "cache",
        "models",
        "stage",
        "styles",
        "presets",
        "projects",
    ):
        assert any(line.startswith(key) for line in out.splitlines())
    assert any(line.startswith("home") and "(missing)" in line for line in out.splitlines())
    assert not home.exists()  # printing paths creates nothing


def test_clips_bad_size_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["clips", "some-project", "--size", "abc"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--size" in err and "expected WxH" in err
    assert "Traceback" not in err


@pytest.mark.parametrize(
    ("option", "value"),
    [("--kind", "trailer"), ("--top", "0"), ("--max-total", "-5"), ("--vision-top", "0")],
)
def test_edit_bad_option_is_a_usage_error(capsys, option, value):
    """--top / --max-total are checked before the long analysis, not after it."""
    with pytest.raises(SystemExit) as exc:
        cli.main(["edit", "video.mp4", option, value])
    assert exc.value.code == 2
    assert option in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["clips", "some-project", "--top", "-1"],
        ["clips", "some-project", "--max-total", "0"],
        ["360", "director", "some-project", "--top", "0"],
        ["360", "stitch", "some-project", "--top", "-1"],
        ["360", "stitch", "some-project", "--max-total", "0"],
        ["assemble", "some-clips", "--transition", "fade", "--fade-dur", "-0.5"],
    ],
)
def test_non_positive_top_max_total_or_fade_dur_is_a_usage_error(capsys, argv):
    """`--top -1` used to select all but one moment; `--fade-dur 0` cut the video short."""
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert argv[-2] in err and "must be greater than 0" in err


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--vision-top", "-3", "must be greater than 0"),
        ("--max-candidates", "0", "must be greater than 0"),
        ("--must-include-crash", "-0.5", "must be from 0 to 1"),
        ("--must-include-crash", "1.5", "must be from 0 to 1"),
        ("--must-include-crash", "high", "expected a number"),
    ],
)
def test_analyze_bad_count_or_confidence_is_a_usage_error(capsys, option, value, message):
    """`--vision-top -3` used to rate all but the last 3 candidates."""
    with pytest.raises(SystemExit) as exc:
        cli.main(["analyze", "video.mp4", option, value])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert option in err and message in err


@pytest.mark.parametrize("value", ["0", "1", "0.6"])
def test_analyze_must_include_crash_accepts_0_to_1(home, tmp_path, monkeypatch, value):
    """0 turns must-include crashes off."""
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    styles: list[float] = []
    monkeypatch.setattr(
        cutpoint.analyze,
        "analyze",
        lambda targets, style, out, **kw: styles.append(style.must_include_crash),
    )
    assert (
        cli.main(["analyze", str(video), "--style", "action-cam", "--must-include-crash", value])
        == 0
    )
    assert styles == [float(value)]


@pytest.mark.parametrize(
    ("make", "name"),
    [
        (lambda d: (d / "trip.2024", "."), "trip.2024"),  # "." resolved; dots kept
        (lambda d: (d, "a.b.mp4"), "a.b"),  # a file: its stem
        (lambda d: (d, d.anchor), "project"),  # a drive root has no name
    ],
)
def test_analyze_default_project_name(home, tmp_path, monkeypatch, make, name):
    cwd, arg = make(tmp_path / "videos")
    cwd.mkdir(parents=True)
    if arg.endswith(".mp4"):
        (cwd / arg).write_bytes(b"x")
    monkeypatch.chdir(cwd)
    outs: list[Path] = []
    monkeypatch.setattr(
        cutpoint.analyze, "analyze", lambda targets, style, out, **kw: outs.append(out)
    )
    assert cli.main(["analyze", arg]) == 0
    assert outs == [home / "projects" / name]


def test_360_qa_bad_size_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["360", "qa", "x", "--paths", "--size", "abc"])
    assert exc.value.code == 2
    assert "--size" in capsys.readouterr().err


def test_guide_prints_the_packaged_user_guide(capsysbinary):
    """The guide lives in the package (not the repo root), so wheels and editable installs agree;
    the root AGENTS.md is the contributors' file (#1624)."""
    assert cli.main(["guide"]) == 0
    out = capsysbinary.readouterr().out
    root = Path(__file__).resolve().parents[1]
    assert out == (root / "src" / "cutpoint" / "guide.md").read_bytes()
    assert out.startswith(b"# Cutpoint for AI agents")
    assert b"docs/reference.md#warning-codes" in out  # the warnings table, not a restated list
    assert b"kept_clips" not in out


def test_root_agents_md_is_a_short_contributor_file_with_working_links():
    root = Path(__file__).resolve().parents[1]
    text = (root / "AGENTS.md").read_text(encoding="utf-8")
    assert len(text.splitlines()) < 150
    assert "CONTRIBUTING.md" in text and "docs/architecture.md" in text
    for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", text):
        assert (root / target).exists(), target


def test_shared_vision_and_source_filter_options_parse_alike():
    p = cli.build_parser()
    vision = ["--no-vision", "--vision-top", "5", "--ollama-url", "u", "--ollama-model", "m"]
    for command in ("edit", "analyze"):
        a = p.parse_args([command, "v.mp4", *vision])
        assert (a.vision, a.vision_top, a.ollama_url, a.ollama_model) == (False, 5, "u", "m")
    for command in ("analyze", "stage"):
        a = p.parse_args([command, "v.mp4", "--exclude", "*DVR*", "--exclude", "x", "--recursive"])
        assert (a.exclude, a.recursive) == (["*DVR*", "x"], True)
        assert p.parse_args([command, "v.mp4"]).recursive is False


def test_version_flag_prints_version_without_subcommand(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"cutpoint {cutpoint.__version__}"


@pytest.mark.parametrize(
    ("out", "error", "code", "preexisting"),
    [
        ("proj", RuntimeError("bad video"), 1, False),
        ("projects/new/nested", RuntimeError("bad video"), 1, False),
        ("projects/new/nested", KeyboardInterrupt(), 130, False),
        ("proj", RuntimeError("bad video"), 1, True),
    ],
)
def test_failed_analyze_leaves_no_new_project_folder(
    home, tmp_path, monkeypatch, out, error, code, preexisting
):
    """analyze removes the folders it created (#217): the project and, for a new nested
    --out, its new parents; on an error and on Ctrl+C. A project folder that was already
    there (empty) stays."""
    video = tmp_path / "videos" / "a.mp4"
    video.parent.mkdir()
    video.write_bytes(b"x")
    if preexisting:
        (home / "projects" / out).mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cutpoint.analyze, "Transcriber", lambda **kw: None)
    reached: list[Path] = []

    def analyze_source(src, *a, **kw):
        reached.append(src)  # inside analyze's project folder, which exists by now
        raise error

    monkeypatch.setattr(cutpoint.analyze, "analyze_source", analyze_source)
    argv = ["analyze", str(video), "--style", "gaming", "--no-vision", "--out", out]
    assert cli.main(argv) == code
    assert reached == [video]
    projects = home / "projects"
    if preexisting:
        assert list(projects.iterdir()) == [projects / out]
        assert list((projects / out).iterdir()) == []
    else:
        assert not projects.exists() or list(projects.iterdir()) == []


def test_huggingface_warning_is_printed_once(monkeypatch):
    pytest.importorskip("huggingface_hub.utils.logging")
    hf_logger = logging.getLogger("huggingface_hub")
    hf_logger.addHandler(logging.StreamHandler())  # as huggingface_hub adds on import
    monkeypatch.setattr(hub, "_hub_handler_removed", False)
    hub.quiet_hub_handler()  # before whisper loads
    assert hf_logger.handlers == []


@pytest.mark.parametrize("target", ["0", "-5"])
def test_mix_rejects_non_positive_target(target):
    with pytest.raises(SystemExit) as exc:
        cli.main(["mix", "some-project", "--target", target])
    assert exc.value.code == 2


def test_director_on_unscanned_project_creates_no_folder(home, caplog):
    assert cli.main(["360", "director", "nosuchproj"]) == 1
    assert not (home / "projects" / "nosuchproj").exists()
    assert "cutpoint 360 scan" in caplog.text


def test_proxy_command_invokes_cliproxy_run(monkeypatch, caplog):
    ran = []
    monkeypatch.setattr(cliproxy, "run", lambda port=None: ran.append(port))
    with caplog.at_level(logging.WARNING):
        assert cli.main(["proxy", "--port", "9999"]) == 0
    assert ran == [9999]
    assert [r for r in caplog.records if r.levelno == logging.WARNING]  # the at-own-risk notice


def test_proxy_command_exits_1_on_proxy_error(monkeypatch, caplog):
    def fail(port=None):
        raise cliproxy.ProxyError("port in use")

    monkeypatch.setattr(cliproxy, "run", fail)
    with caplog.at_level(logging.ERROR):
        with pytest.raises(SystemExit) as exc:
            cli.main(["proxy"])
        assert exc.value.code == 1
    assert "proxy failed: port in use" in caplog.text


def test_login_cli_command(monkeypatch, caplog):
    cancelled = []
    monkeypatch.setattr(
        cliproxy, "start_login", lambda p: {"url": "https://auth.example/test", "state": "s1"}
    )
    monkeypatch.setattr(cliproxy, "poll_login", lambda s: {"state": "done", "error": None})
    monkeypatch.setattr(
        cliproxy, "status", lambda p: {"logged_in": True, "email": "user@example.com"}
    )
    monkeypatch.setattr(cliproxy, "cancel_login", lambda s: cancelled.append(s))
    with caplog.at_level(logging.INFO):
        assert cli.main(["login", "codex", "--no-browser"]) == 0
    assert "https://auth.example/test" in caplog.text  # the user needs the URL
    assert cancelled == []


def test_login_cli_poll_error_cancels_session(monkeypatch, caplog):
    class OAuthFixture:
        def __init__(self) -> None:
            self.sessions: dict[str, str] = {}

        def start_login(self, provider: str) -> dict[str, str]:
            state = f"state-{provider}"
            self.sessions[state] = "pending"
            return {"url": f"https://auth.example/{state}", "state": state}

        def cancel_login(self, state: str) -> None:
            if state in self.sessions:
                self.sessions[state] = "cancelled"

        def complete_browser_callback(self, state: str) -> bool:
            if self.sessions.get(state) != "pending":
                return False
            self.sessions[state] = "done"
            return True

    fixture = OAuthFixture()
    monkeypatch.setattr(cliproxy, "start_login", fixture.start_login)
    monkeypatch.setattr(
        cliproxy,
        "poll_login",
        lambda s: {"state": "error", "error": "transport error"},
    )
    monkeypatch.setattr(cliproxy, "cancel_login", fixture.cancel_login)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(SystemExit) as exc:
            cli.main(["login", "codex", "--no-browser"])
        assert exc.value.code == 1
    assert "login failed: transport error" in caplog.text
    assert fixture.sessions["state-codex"] == "cancelled"
    assert fixture.complete_browser_callback("state-codex") is False


def test_login_cli_cancellation_failure_preserves_primary_exit(monkeypatch, caplog):
    def failing_cancel(state: str) -> None:
        raise cliproxy.ProxyError("daemon socket closed")

    monkeypatch.setattr(
        cliproxy, "start_login", lambda p: {"url": "https://auth.example/test", "state": "s1"}
    )
    monkeypatch.setattr(
        cliproxy, "poll_login", lambda s: {"state": "error", "error": "transport failed"}
    )
    monkeypatch.setattr(cliproxy, "cancel_login", failing_cancel)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(SystemExit) as exc:
            cli.main(["login", "codex", "--no-browser"])
        assert exc.value.code == 1
    assert "login failed: transport failed" in caplog.text


def test_login_antigravity_confirmation(monkeypatch, caplog):
    monkeypatch.setattr(
        cliproxy, "start_login", lambda p: {"url": "https://auth.example/test", "state": "s1"}
    )
    monkeypatch.setattr(cliproxy, "poll_login", lambda s: {"state": "done", "error": None})
    monkeypatch.setattr(
        cliproxy, "status", lambda p: {"logged_in": True, "email": "user@example.com"}
    )

    # Aborted when user inputs 'n'
    monkeypatch.setattr("builtins.input", lambda _: "n")
    with caplog.at_level(logging.INFO):
        with pytest.raises(SystemExit) as exc:
            cli.main(["login", "antigravity", "--no-browser"])
        assert exc.value.code == 1

    # Succeeds when user inputs 'y'
    caplog.clear()
    monkeypatch.setattr("builtins.input", lambda _: "y")
    with caplog.at_level(logging.INFO):
        assert cli.main(["login", "antigravity", "--no-browser"]) == 0

    # Ctrl+C at the confirmation uses the CLI's interrupt exit, not rejection.
    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupt)
    assert cli.main(["login", "antigravity", "--no-browser"]) == 130


def test_logout_cli_command(monkeypatch, caplog):
    logged_out = []
    monkeypatch.setattr(cliproxy, "logout", lambda p: logged_out.append(p))
    with caplog.at_level(logging.INFO):
        assert cli.main(["logout", "codex"]) == 0
    assert logged_out == ["codex"]


def test_logout_cli_command_error(monkeypatch, caplog):
    def fail(provider):
        raise cliproxy.ProxyError("daemon offline")

    monkeypatch.setattr(cliproxy, "logout", fail)
    with caplog.at_level(logging.ERROR):
        with pytest.raises(SystemExit) as exc:
            cli.main(["logout", "codex"])
        assert exc.value.code == 1
    assert "logout failed: daemon offline" in caplog.text


@pytest.mark.slow
def test_cli_parser_skips_the_heavy_modules():
    """``import cutpoint.cli`` and building its parser (every ``cutpoint`` start, ``--help``)
    load the action-cam, proxy, HTTP, export and events modules only when a command runs."""
    lazy = (
        "cutpoint.activity",
        "cutpoint.crash",
        "cutpoint.mix",
        "cutpoint.assistant.cliproxy",
        "huggingface_hub",
        "requests",
        "numpy",
        "torch",
        "cv2",
        "cutpoint.encode",
        "cutpoint.clips",
        "cutpoint.assemble",
        "cutpoint.extend",
        "cutpoint.edit",
        "cutpoint.events.pipeline",
    )
    code = (
        "import sys, cutpoint.cli; cutpoint.cli.build_parser(); "
        f"print([m for m in {lazy!r} if m in sys.modules])"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "[]"


def test_parser_constants_match_their_modules():
    assert cli.MIX_EXCLUDE_FILE == mix.EXCLUDE_FILE
    assert cli.PROXY_PROVIDERS == cliproxy.PROVIDERS


def test_assemble_project_options_come_from_its_project_group():
    args = cli.build_parser().parse_args(["assemble", "clips"])
    assert list(args.project_defaults) == [
        "top", "ids", "segments", "sequence", "max_total", "order", "vertical", "size", "force", "crop",
        "smart_tail", "tail_min", "tail_max", "event_tails", "event_window", "extend",
        "extend_start", "extend_end", "speech_aware", "speech_max_extend", "speech_max_lead",
        "pano_source", "pano_cmd_every", "no_stitch", "lut", "lut_strength", "color", "color_strength",
    ]  # fmt: skip


def test_login_timeout_cancels_session(monkeypatch, caplog):
    cancelled = []
    clock = iter(range(0, 1000, 100))  # every monotonic call: 100 s later
    monkeypatch.setattr(cliproxy.time, "monotonic", lambda: float(next(clock)))
    monkeypatch.setattr(cliproxy.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        cliproxy, "start_login", lambda p: {"url": "https://auth.example/test", "state": "s1"}
    )
    monkeypatch.setattr(cliproxy, "poll_login", lambda s: {"state": "pending", "error": None})
    monkeypatch.setattr(cliproxy, "cancel_login", cancelled.append)
    with caplog.at_level(logging.ERROR), pytest.raises(SystemExit) as exc:
        cli.main(["login", "codex", "--no-browser"])
    assert exc.value.code == 1
    assert "login timed out" in caplog.text
    assert cancelled == ["s1"]


def test_login_start_failure_exits_1(monkeypatch, caplog):
    def fail(provider):
        raise cliproxy.ProxyError("daemon offline")

    monkeypatch.setattr(cliproxy, "start_login", fail)
    with caplog.at_level(logging.ERROR), pytest.raises(SystemExit) as exc:
        cli.main(["login", "codex", "--no-browser"])
    assert exc.value.code == 1
    assert "could not start login for codex: daemon offline" in caplog.text


@pytest.mark.parametrize(
    "argv", [["analyze"], ["analyze", "a.mp4", "--x"], ["360", "analyze"], ["--help"]]
)
def test_a_quiet_parser_raises_without_printing(argv, capsys):
    with pytest.raises(SystemExit):
        cli.build_parser(quiet=True).parse_args(argv)
    assert capsys.readouterr() == ("", "")
