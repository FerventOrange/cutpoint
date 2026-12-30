"""``scripts/bench.py``, the cross-category benchmark: manifest and label checks, the holdout
rules, the machine lock, the resource sampler, the runner (no real analyze: ``subprocess.run`` is
faked and writes a synthetic ``highlights.json``), the per-bucket scores, A vs B with the gate,
``--compare`` and the report. Footage, labels and projects are invented."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import signal
import struct
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from conftest import link_file, load_script

pytestmark = pytest.mark.script
bench = load_script("bench")

VIDEO = "clip-a.mp4"


# -- helpers -----------------------------------------------------------------------------------


def grid(n: int = 20) -> list[dict]:
    """``n`` candidates of 10 s: candidate i covers [i*50, i*50+10], its score falls with i."""
    return [
        {
            "id": f"h{i:03d}",
            "source": f"D:\\Videos\\{VIDEO}",
            "source_index": 0,
            "start": i * 50.0,
            "end": i * 50.0 + 10,
            "duration": 10.0,
            "score": 100.0 - i,
            "label": "x",
        }
        for i in range(n)
    ]


def write_highlights(project: Path, category: str = "gameplay", ambiguous: bool = False) -> None:
    project.mkdir(parents=True, exist_ok=True)
    data = {
        "version": 1,
        "style": "gaming",
        "detection": {
            "category": category,
            "ambiguous": ambiguous,
            "style": "gaming",
            "fallback": None,
            "decided_by": [] if ambiguous else ["hud"],
            "reason": "invented",
            "sources": [],
        },
        "settings": {"target_total": 20.0},
        "sources": [{"path": f"D:\\Videos\\{VIDEO}", "duration": 1000.0}],
        "suggested_top": 2,
        "candidates": grid(),
    }
    (project / "highlights.json").write_text(json.dumps(data), encoding="utf-8")


def source(sid: str, **over) -> dict:
    return {
        "id": sid,
        "input": f"footage/{sid}.mp4",
        "category": "gameplay",
        "bucket": "gameplay-kills",
        "holdout": False,
        **over,
    }


def write_manifest(tmp_path: Path, sources: list[dict], labels: dict | None = None, **top) -> Path:
    """A manifest in ``tmp_path/bench`` with its footage files; ``labels`` maps a label file
    name to its JSON."""
    root = tmp_path / "bench"
    (root / "footage").mkdir(parents=True, exist_ok=True)
    for s in sources:
        (root / s["input"]).write_bytes(b"x")
    for name, data in (labels or {}).items():
        (root / name).write_text(json.dumps(data), encoding="utf-8")
    held = [s for s in sources if s.get("holdout")]
    if held and "holdout_sha256" not in top:
        top["holdout_sha256"] = bench.holdout_hash(
            [bench.Source(s["id"], Path(), "", "", True) for s in held]
        )
    path = root / "manifest.json"
    path.write_text(json.dumps({"schema": 1, **top, "sources": sources}), encoding="utf-8")
    return path


class FakeProc:
    """A finished ``subprocess.Popen``; ``communicate`` may raise ``raises`` instead."""

    def __init__(self, returncode: int, stdout: str, raises: BaseException | None = None):
        self.returncode, self.stdout, self.raises = returncode, stdout, raises
        self.actions: list[str] = []
        self.running = raises is not None

    def communicate(self):
        if self.raises is not None:
            raise self.raises
        return self.stdout, None

    def poll(self):
        return None if self.running else self.returncode

    def wait(self, timeout=None):
        self.actions.append("wait")
        if self.running:
            raise subprocess.TimeoutExpired("analyze", timeout)
        return self.returncode

    def terminate(self):
        self.actions.append("terminate")

    def kill(self):
        self.actions.append("kill")
        self.running = False


class FakeRun:
    """``subprocess.Popen`` for ``analyze``: writes the project's highlights.json with the
    detection ``results`` gives the input's stem (default: gameplay, sure). Stems in ``fail``
    exit 1, in ``missing`` cannot start, in ``interrupt`` get a Ctrl+C, in ``stop`` a SIGTERM to the
    bench."""

    def __init__(self) -> None:
        self.results: dict = {}
        self.fail: set = set()
        self.message = "boom"  # the message of the CLI's own error of a failed stem
        self.missing: set = set()
        self.interrupt: set = set()
        self.stop: set = set()
        self.calls: list[tuple[list[str], dict]] = []
        self.procs: list[FakeProc] = []

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), kw.get("env") or {}))
        stem = Path(argv[argv.index("analyze") + 1]).stem
        if stem in self.missing:
            raise FileNotFoundError(2, "No such file or directory", argv[0])
        if stem in self.interrupt:
            proc = FakeProc(0, "", KeyboardInterrupt())
        elif stem in self.stop:
            proc = FakeProc(0, "", bench.StopRequested())
        elif stem in self.fail:
            err = {"ok": False, "error": {"code": "error", "message": self.message}, "warnings": []}
            proc = FakeProc(1, json.dumps(err) + "\n")
        else:
            project = Path(argv[argv.index("--out") + 1])
            write_highlights(project, *self.results.get(stem, ("gameplay", False)))
            env = {"ok": True, "error": None, "warnings": [{"code": "style_ambiguous"}]}
            proc = FakeProc(0, "note\n" + json.dumps(env) + "\n")
        self.procs.append(proc)
        return proc

    def analyzed(self) -> list[str]:
        return [Path(a[a.index("analyze") + 1]).stem for a, _ in self.calls]


@pytest.fixture
def fake_run(monkeypatch, tmp_path):
    for name in ("CUTPOINT_HOME", "CUTPOINT_CACHE_DIR", "CUTPOINT_MODELS_DIR", "CUTPOINT_CONFIG"):
        monkeypatch.delenv(name, raising=False)  # main sets them; restored afterwards
    monkeypatch.setattr(bench, "_git", lambda *a: None)
    monkeypatch.setattr(bench, "machine_lock", lambda: tmp_path / "machine" / "bench.lock")
    run = FakeRun()
    monkeypatch.setattr(bench.subprocess, "Popen", run)
    return run


def results_files(manifest: Path) -> dict[str, dict]:
    out = manifest.parent / "results"
    return {p.name: json.loads(p.read_text()) for p in out.glob("*.json")}


# -- manifest and labels -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sources", "labels", "message"),
    [
        ([source("a", category="sport")], None, "category 'sport'"),
        ([source("a", bucket="kills")], None, "bucket 'kills'"),
        ([source("a", also=["sport"])], None, "'also' must list categories"),
        ([source("a", also="action")], None, "'also' must list categories"),
        ([source("a"), source("a")], None, "duplicate id"),
        (
            [source("a", labels="a.json")],
            {"a.json": {"video": VIDEO, "keep": [[1, 2]], "holdout": True}},
            "label file says holdout true",
        ),
    ],
)
def test_manifest_errors(tmp_path, sources, labels, message):
    path = write_manifest(tmp_path, sources, labels)
    with pytest.raises(bench.ManifestError, match=message):
        bench.load_manifest(path)


def test_manifest_loads_labels_with_time_strings_and_without_holdout(tmp_path):
    labels = {
        "a.json": {
            "video": VIDEO,
            "duration": "16:40",
            "keep": [["1:40", "1:50"], [300, 310]],
            "reference": [["0:20:00", "0:21:00.5"]],
        }
    }
    m = bench.load_manifest(write_manifest(tmp_path, [source("a", labels="a.json")], labels))
    lab = m.sources[0].labels
    assert lab["duration"] == 1000.0
    assert lab["keep"] == [(100.0, 110.0), (300.0, 310.0)]
    assert lab["reference"] == [(1200.0, 1260.5)]
    assert lab["holdout"] is False
    assert [v.name for v in m.variants] == ["base"]


@pytest.mark.parametrize(
    ("value", "seconds"),
    [(75, 75), ("75.5", 75.5), ("1:15", 75.0), ("1:00:01", 3601.0), ("1:75", None), ("x", None)],
)
def test_time_strings(value, seconds):
    if seconds is None:
        with pytest.raises(ValueError, match="mm:ss"):
            bench.to_seconds(value, "here")
    else:
        assert bench.to_seconds(value, "here") == seconds


# -- holdout -----------------------------------------------------------------------------------


def test_holdout_hash_missing_wrong_and_rehash(tmp_path, capsys, caplog, fake_run):
    sources = [source("a"), source("h", holdout=True)]
    good = bench.holdout_hash([bench.Source("h", Path(), "", "", True)])
    missing = write_manifest(tmp_path, sources, holdout_sha256=None)
    with pytest.raises(bench.ManifestError, match=good):
        bench.check_holdout_hash(bench.load_manifest(missing))
    wrong = write_manifest(tmp_path, sources, holdout_sha256="00" * 32)
    assert bench.main([str(wrong), "--sample-interval", "0"]) == 2
    assert "--rehash" in caplog.text
    assert fake_run.calls == []  # refused before any run
    assert bench.main([str(wrong), "--rehash"]) == 0
    assert capsys.readouterr().out.strip() == good
    assert fake_run.calls == []


def test_holdout_hidden_by_default_and_shown_with_flag(tmp_path, fake_run):
    labels = {"h.json": {"video": VIDEO, "keep": [[0, 10]]}}
    sources = [source("a"), source("h", holdout=True, labels="h.json")]
    manifest = write_manifest(tmp_path, sources, labels)
    assert bench.main([str(manifest), "--sample-interval", "0", "--runs", "10"]) == 0
    assert fake_run.analyzed() == ["a"]
    (res,) = results_files(manifest).values()
    assert [s["id"] for s in res["sources"]] == ["a"]
    assert res["holdout_viewed"] is False and "holdout" not in res["summary"]
    report = next((manifest.parent / "results").glob("*-report.md")).read_text()
    assert "HOLDOUT" not in report

    for p in (manifest.parent / "results").iterdir():
        p.unlink()
    argv = [str(manifest), "--sample-interval", "0", "--runs", "10", "--holdout"]
    assert bench.main(argv) == 0
    assert fake_run.analyzed()[-1] == "h"  # a is reused, h runs
    (res,) = results_files(manifest).values()
    assert res["holdout_viewed"] is True
    held = res["summary"]["holdout"]
    assert held["ranking"]["gameplay-kills"]["metrics"]["keep_top10"]["value"] == 1
    assert res["summary"]["tune"]["detection"][bench.ALL]["sources"] == 1  # a only
    report = next((manifest.parent / "results").glob("*-report.md")).read_text()
    assert "HOLDOUT" in report and "Holdout viewed" in report


# -- lock --------------------------------------------------------------------------------------


def test_lock_contention_and_stale_pid(tmp_path, monkeypatch):
    assert bench.machine_lock().parent == Path(bench.tempfile.gettempdir())  # one per machine
    path = tmp_path / "locks" / "bench.lock"
    with bench.bench_lock(path) as lock:
        assert lock.read_text() == str(os.getpid())
        with (
            pytest.raises(bench.BenchBusyError, match="another bench run"),
            bench.bench_lock(path),
        ):
            pass
    assert not lock.exists()
    alive = {4242: True}
    monkeypatch.setattr(bench.folders.procs, "pid_alive", lambda pid, not_after=None: alive[pid])
    lock.write_text("4242")
    with pytest.raises(bench.BenchBusyError, match="pid 4242"), bench.bench_lock(path):
        pass
    assert lock.read_text() == "4242"  # another live bench's lock is left alone
    alive[4242] = False
    with bench.bench_lock(path):
        assert lock.read_text() == str(os.getpid())  # the stale lock was replaced
    assert not lock.exists()


# -- sampler -----------------------------------------------------------------------------------


def test_sampler_parsing_and_unavailable(monkeypatch):
    smi = "0, 5120, 24576, 87\n1, [N/A], 8192, 0\n"

    def run(argv, **kw):
        assert argv == bench.SMI_QUERY
        return subprocess.CompletedProcess(argv, 0, stdout=smi)

    monkeypatch.setattr(bench.subprocess, "run", run)
    assert bench.sample_gpu() == [
        {"index": 0, "memory_used_mib": 5120, "memory_total_mib": 24576, "util_pct": 87}
    ]

    def missing(argv, **kw):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(bench.subprocess, "run", missing)
    assert bench.sample_gpu() is None

    class Resp:
        status_code = 200

        def json(self):
            return {"models": [{"name": "qwen3.5:9b", "size_vram": 6 * 2**30, "size": 7}]}

    monkeypatch.setattr(bench.requests, "get", lambda url, **kw: Resp())
    assert bench.sample_ollama("http://127.0.0.1:11434")[0]["name"] == "qwen3.5:9b"
    assert bench.sample_ollama(None) is None

    def down(url, **kw):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(bench.requests, "get", down)
    assert bench.sample_ollama("http://127.0.0.1:11434") is None

    samples = [
        {"t": 0, "gpu": [{"index": 0, "memory_used_mib": 1000, "memory_total_mib": 8000,
                          "util_pct": 10}],
         "ollama": [{"name": "m", "size_vram": 2**30}]},
        {"t": 5, "gpu": [{"index": 0, "memory_used_mib": 3000, "memory_total_mib": 8000,
                          "util_pct": 30}],
         "ollama": None},
        {"t": 10, "gpu": None, "ollama": []},
    ]  # fmt: skip
    s = bench.summarize_samples(samples)
    assert (s["samples"], s["gpu_available"], s["ollama_available"]) == (3, 2, 2)
    assert s["gpu"]["0"]["memory_used_mib"] == {"min": 1000, "max": 3000, "mean": 2000.0}
    assert s["ollama_vram_mib"] == {"min": 0, "max": 1024, "mean": 512.0}
    assert s["ollama_models"] == ["m"]


def test_sampler_thread_samples_while_the_run_goes(monkeypatch):
    monkeypatch.setattr(bench, "take_sample", lambda t, url: {"t": t, "gpu": None, "ollama": None})
    with bench.Sampler(0.01, None) as s:
        while len(s.samples) < 2:
            pass
    assert s.result()["summary"]["samples"] >= 2
    with bench.Sampler(0, None) as s:
        pass
    assert s.samples == []


# -- runner ------------------------------------------------------------------------------------


def test_runner_argv_env_and_stamp_reuse(tmp_path, fake_run, monkeypatch, caplog):
    monkeypatch.setenv("CUTPOINT_CONFIG", str(tmp_path / "own-config.json"))
    manifest = write_manifest(tmp_path, [source("a")])
    root = manifest.parent
    argv = [str(manifest), "--sample-interval", "0", "--variant", "nov:--no-vision --top 3"]
    assert bench.main(argv) == 0
    ((call, env),) = fake_run.calls
    project = root / "runs" / "nov" / "a"
    assert call[-10:] == [
        "analyze", str(root / "footage" / "a.mp4"), "--style", "auto", "--out", str(project),
        "--json", "--no-vision", "--top", "3",
    ]  # fmt: skip
    assert call[:-10] == [sys.executable, "-m", "cutpoint"]
    assert env["CUTPOINT_HOME"] == str(root / "home")
    assert env["CUTPOINT_CACHE_DIR"] == str(root / "cache")
    assert env["CUTPOINT_MODELS_DIR"]
    assert "CUTPOINT_CONFIG" not in env  # the bench home's config.json, not the user's
    assert "CUTPOINT_CONFIG is set and ignored" in caplog.text and "own-config" not in caplog.text
    assert (project.parent / "a.stamp.json").is_file()
    (res,) = results_files(manifest).values()
    assert res["sources"][0]["run"]["warnings"] == ["style_ambiguous"]

    assert bench.main(argv) == 0
    assert len(fake_run.calls) == 1  # same stamp: reused
    assert bench.main([*argv, "--rerun"]) == 0
    assert len(fake_run.calls) == 2
    other = [str(manifest), "--sample-interval", "0", "--variant", "nov:--no-vision"]
    assert bench.main(other) == 0
    assert len(fake_run.calls) == 3  # other args: a new run
    footage = root / "footage" / "a.mp4"
    footage.write_bytes(b"longer")
    assert bench.main(other) == 0
    assert len(fake_run.calls) == 4  # the input changed


def test_failed_run_keeps_no_stamp_and_reuse_takes_a_folder(tmp_path, fake_run):
    manifest = write_manifest(tmp_path, [source("a"), source("b")])
    fake_run.fail = {"a"}
    given = tmp_path / "earlier"
    write_highlights(given, "talk")
    argv = [str(manifest), "--sample-interval", "0", "--reuse", f"b={given}"]
    assert bench.main(argv) == 0
    assert fake_run.analyzed() == ["a"]
    assert not (manifest.parent / "runs" / "base" / "a.stamp.json").exists()
    (res,) = results_files(manifest).values()
    a, b = res["sources"]
    assert a["run"]["status"] == "failed" and a["run"]["error"] == {"code": "error"}
    assert b["run"]["status"] == "given" and b["detection"]["verdict"] == "sure_wrong"
    assert bench.main([str(manifest), "--reuse", "zzz=x"]) == 2


def test_bench_next_to_a_source_is_refused(tmp_path, fake_run):
    manifest = write_manifest(tmp_path, [source("a", input="a.mp4")])
    (manifest.parent / "a.mp4").write_bytes(b"x")
    assert bench.main([str(manifest), "--sample-interval", "0"]) == 2
    assert fake_run.calls == []
    assert (
        bench.main([str(manifest), "--sample-interval", "0", "--bench", str(tmp_path / "o")]) == 0
    )


# -- scoring -----------------------------------------------------------------------------------


def test_per_bucket_detection_and_ranking(tmp_path):
    keeps = {"video": VIDEO, "keep": [[0, 10], [50, 60], [900, 910]], "skip": [[100, 110]]}
    labels = {"k.json": keeps}
    sources = [
        source("g1", labels="k.json"),
        source("g2", labels="k.json"),
        source("t1", category="talk", bucket="talk"),
        source("t2", category="talk", bucket="talk"),
    ]
    m = bench.load_manifest(write_manifest(tmp_path, sources, labels))
    detected = {"g1": ("gameplay", False), "g2": ("gameplay", True), "t1": ("gameplay", False),
                "t2": ("talk", False)}  # fmt: skip
    entries = []
    for s in m.sources:
        project = tmp_path / "p" / s.id
        write_highlights(project, *detected[s.id])
        entries.append(bench.source_entry(s) | bench.score_source(s, project, 20, 7, 0.5))
    det = bench.summarize(entries)["tune"]["detection"]
    assert (det["gameplay-kills"]["right"], det["gameplay-kills"]["ambiguous"]) == (1, 1)
    assert det["gameplay-kills"]["ambiguous_rate"] == 0.5
    assert det["talk"]["sure_wrong"] == ["t1"] and det["talk"]["accuracy"] == 0.5
    assert det["talk"]["confusion"] == {
        "gameplay": {"sure": 1, "ambiguous": 0},
        "talk": {"sure": 1, "ambiguous": 0},
    }
    assert det[bench.ALL]["sources"] == 4
    rank = bench.ranking_summary(entries)
    assert set(rank) == {"gameplay-kills", bench.ALL}  # talk has no labels
    k10 = rank["gameplay-kills"]["metrics"]["keep_top10"]
    assert (k10["value"], k10["of"], k10["videos"]) == (4, 6, 2)  # 2 of 3 keeps per video
    assert rank["gameplay-kills"]["metrics"]["skip_top10"]["value"] == 2


def test_also_categories_count_right_and_mark_the_source_entry(tmp_path):
    """A detection of a category in ``also`` counts right; ``also`` is recorded (only when
    given) and a source labelled with it is compared only with runs labelled the same."""
    sources = [
        source("g1", also=["action", "action", "gameplay"]),
        source("g2", also=["action"]),
        source("g3"),
    ]
    m = bench.load_manifest(write_manifest(tmp_path, sources))
    assert [s.also for s in m.sources] == [("action",), ("action",), ()]
    detected = {"g1": ("action", False), "g2": ("talk", False), "g3": ("action", False)}
    verdicts, entries = {}, []
    for s in m.sources:
        project = tmp_path / "p" / s.id
        write_highlights(project, *detected[s.id])
        verdicts[s.id] = bench.score_detection(s, json.loads(
            (project / "highlights.json").read_text(encoding="utf-8")))["verdict"]  # fmt: skip
        entries.append(bench.source_entry(s))
    assert verdicts == {"g1": "right", "g2": "sure_wrong", "g3": "sure_wrong"}
    assert entries[0]["also"] == ["action"] and "also" not in entries[2]
    old = {**entries[0]}
    del old["also"]
    assert bench.label_mismatches({"sources": [old]}, {"sources": [entries[0]]}) == {"g1": ["also"]}
    assert bench.label_mismatches({"sources": [entries[2]]}, {"sources": [entries[2]]}) == {}


# -- compare and gate --------------------------------------------------------------------------


def entry(
    sid,
    bucket="gameplay-kills",
    det=("gameplay", False),
    keep20=8,
    keep30=8,
    skip20=1,
    noise=True,
    holdout=False,
):
    category = "gameplay" if bucket.startswith("gameplay") else "talk"
    d = None
    if det is not None:
        verdict = "ambiguous" if det[1] else "right" if det[0] == category else "sure_wrong"
        d = {"category": det[0], "ambiguous": det[1], "verdict": verdict}
    metrics = {
        "keep_top20": {"value": keep20, "beats_noise": noise},
        "keep_30": {"value": keep30, "beats_noise": noise},
        "skip_top20": {"value": skip20, "beats_noise": False},
    }
    return {
        "id": sid,
        "bucket": bucket,
        "category": category,
        "holdout": holdout,
        "detection": d,
        "ranking": {"labels": {"keep": 10, "skip": 5, "reference": 0}, "metrics": metrics},
    }


def run_result(name, sources, edition="full", holdout=False):
    return {
        "kind": bench.KIND,
        "schema": bench.SCHEMA,
        "created": "20261111-120000",
        "variant": {"name": name, "args": [], "cutpoint": ["cutpoint"]},
        "cutpoint": {"cutpoint": ["cutpoint"], "version": "0.5.0", "git": None, "edition": edition},
        "edition": edition,
        "manifest": "m.json",
        "settings": {"runs": 1000, "seed": 7, "min_overlap": 0.5},
        "holdout_viewed": holdout,
        "sources": sources,
        "summary": bench.summarize(sources),
    }


BASE = [entry(f"g{i}") for i in range(5)] + [
    entry(f"t{i}", "talk", ("talk", False)) for i in range(2)
]


@pytest.mark.parametrize(
    ("change", "failure"),
    [
        ({"t0": {"det": ("gameplay", False)}}, "t0: new sure-wrong"),
        ({"g0": {"det": ("gameplay", True)}}, "gameplay-kills: ambiguous rate up 20.0"),
        ({"g0": {"keep20": 3}, "g1": {"keep20": 4}}, "keep_top20 down 9"),
        ({"g0": {"skip20": 3}}, "skip_top20 up 2"),
        ({"g4": {"det": None}}, "g4: scored in A, failed"),
    ],
)
def test_gate_rules(change, failure):
    a = run_result("A", BASE)
    new = []
    for s in BASE:
        kw = {"bucket": s["bucket"]}
        if s["detection"]:
            kw["det"] = (s["detection"]["category"], s["detection"]["ambiguous"])
        kw |= change.get(s["id"], {})
        new.append(entry(s["id"], **kw))
    cmp = bench.compare_results(a, run_result("B", new), bench.GateRules())
    assert cmp["gate"]["verdict"] == "fail"
    assert any(failure in f for f in cmp["gate"]["failures"]), cmp["gate"]["failures"]


def same(sources, **change):
    """``sources`` again, with the ``entry`` keywords of ``change[id]`` applied."""
    out = []
    for s in sources:
        kw = {"bucket": s["bucket"]}
        if s["detection"]:
            kw["det"] = (s["detection"]["category"], s["detection"]["ambiguous"])
        out.append(entry(s["id"], **kw | change.get(s["id"], {})))
    return out


def test_gate_tolerances_pass():
    a = run_result("A", BASE)
    # 40 keeps in the bucket: 10% is 4, so a drop of 4 passes; one more skip passes; g0's own
    # keep_30 may drop by 2 (the larger of 2 and 25% of 8)
    small = same(BASE, g0={"keep20": 4, "keep30": 6, "skip20": 2})
    cmp = bench.compare_results(a, run_result("B", small), bench.GateRules())
    assert cmp["gate"] == {"verdict": "pass", "failures": []}
    rows = {r["id"]: r for r in cmp["tune"]["sources"]}
    assert rows["g0"]["ranking"] == {"keep_top20": -4, "keep_30": -2, "skip_top20": 1}
    tight = bench.GateRules(keep_drop_share=0.05)
    assert bench.compare_results(a, run_result("B", small), tight)["gate"]["verdict"] == "fail"


@pytest.mark.parametrize(
    ("before", "after", "failure"),
    [
        (8, 6, None),  # 2 of 8: the floor of 2
        (8, 5, "g0: keep_30 down 3 in this source, from 8 to 5 (allowed 2)"),
        (12, 9, None),  # 3 of 12: 25%
        (12, 8, "g0: keep_30 down 4 in this source, from 12 to 8 (allowed 3)"),
    ],
)
def test_one_source_may_not_lose_more_than_two_or_a_quarter_of_its_keeps(before, after, failure):
    """A bucket's sum hid one source's collapse: g0 may lose max(2, 25%) of its keep_30."""
    a = run_result("A", same(BASE, g0={"keep30": before}))
    cmp = bench.compare_results(
        a, run_result("B", same(BASE, g0={"keep30": after})), bench.GateRules()
    )
    assert cmp["gate"]["failures"] == ([failure] if failure else [])


def test_a_source_that_collapses_fails_though_its_bucket_holds():
    """g0 8 -> 0 and g1 8 -> 16: the bucket's keep_30 sum is the same, the gate still fails."""
    b = same(BASE, g0={"keep30": 0}, g1={"keep30": 16})
    cmp = bench.compare_results(run_result("A", BASE), run_result("B", b), bench.GateRules())
    assert cmp["gate"] == {
        "verdict": "fail",
        "failures": ["g0: keep_30 down 8 in this source, from 8 to 0 (allowed 2)"],
    }
    loose = bench.compare_results(
        run_result("A", BASE), run_result("B", b), bench.GateRules(source_drop=8)
    )
    assert loose["gate"]["verdict"] == "pass"


def test_small_drops_in_every_bucket_fail_on_the_sum_over_all_buckets():
    """Six buckets each lose one keep_30: each is within its limit, the sum of 48 lost 6."""
    six = [entry(f"s{i}", bucket, det=None) for i, bucket in enumerate(bench.BUCKETS[:6])]
    worse = [entry(s["id"], s["bucket"], det=None, keep30=7) for s in six]
    cmp = bench.compare_results(run_result("A", six), run_result("B", worse), bench.GateRules())
    assert cmp["gate"] == {"verdict": "fail", "failures": ["all: keep_30 down 6 (allowed 4.8)"]}
    own = bench.GateRules(all_keep_drop_share=0.125)  # its own limit: 6 of 48
    cmp = bench.compare_results(run_result("A", six), run_result("B", worse), own)
    assert cmp["gate"]["verdict"] == "pass"


def test_a_reference_only_source_that_loses_its_references_fails():
    def result(run, hits):
        s = entry("r6", "vlog", det=None)
        s["ranking"] = {
            "labels": {"keep": 0, "skip": 0, "reference": 15},
            "metrics": {"ref_30": {"value": hits, "beats_noise": False}},
        }
        return run_result(run, [*BASE, s])

    cmp = bench.compare_results(result("A", 15), result("B", 0), bench.GateRules())
    assert cmp["gate"]["verdict"] == "fail"
    fails = cmp["gate"]["failures"]
    assert "vlog: ref_30 down 15 (allowed 1.5)" in fails
    assert "r6: ref_30 down 15 in this source, from 15 to 0 (allowed 3.75)" in fails
    one = bench.compare_results(result("A", 15), result("B", 14), bench.GateRules())
    assert one["gate"] == {"verdict": "pass", "failures": []}


@pytest.mark.parametrize(
    ("name", "value", "warning"),
    [
        ("keep_top10", 3, "keep_top10 down 2, from 5/10 in A to 3/10 in B (more than 1;"),
        ("keep_top10", 4, None),
        ("keep_15", 3, "keep_15 down 2, from 5/10 in A to 3/10 in B (more than 1;"),
        ("keep_15", 4, None),
        ("skip_top10", 7, "skip_top10 up 2, from 5/10 in A to 7/10 in B (more than 1;"),
        ("skip_top10", 6, None),
        ("ref_15", 3, "ref_15 down 2, from 5/10 in A to 3/10 in B (more than 1;"),
        ("ref_15", 4, None),
    ],
)
def test_worse_best_moments_warn_with_both_values_and_pass(name, value, warning):
    """#1502: the top 10 and the best 15% can get worse while the gated metrics hold. The
    baseline may be the odd one, so this only warns."""

    def result(run, n, edition="full"):
        source = entry("g0")
        source["ranking"]["labels"] |= {"skip": 10, "reference": 10}
        source["ranking"]["metrics"][name] = {"value": n, "beats_noise": False}
        return run_result(run, [source], edition)

    cmp = bench.compare_results(result("A", 5), result("B", value), bench.GateRules())
    assert cmp["gate"] == {"verdict": "pass", "failures": []}
    assert len(cmp["warnings"]) == (1 if warning else 0)
    if warning:
        assert cmp["warnings"][0].startswith(f"gameplay-kills: {warning}")
        assert f"- WARNING: {cmp['warnings'][0]}" in bench.compare_lines(cmp)
    lite = bench.compare_results(result("A", 5), result("B", value, "lite"), bench.GateRules())
    assert not any(name in w for w in lite["warnings"])  # runs that are not comparable


@pytest.mark.parametrize(("value", "warned"), [(27, False), (26, True)])
def test_a_large_top_10_sum_may_drop_by_a_tenth_before_it_warns(value, warned):
    def result(run, n):
        source = entry("g0")
        source["ranking"]["labels"]["keep"] = 40
        source["ranking"]["metrics"]["keep_top10"] = {"value": n, "beats_noise": False}
        return run_result(run, [source])

    cmp = bench.compare_results(result("A", 30), result("B", value), bench.GateRules())
    assert any("(more than 3;" in w for w in cmp["warnings"]) is warned


def test_lite_against_full_gives_deltas_but_no_gate(tmp_path):
    worse = [entry(s["id"], s["bucket"], ("general", False)) for s in BASE]
    cmp = bench.compare_results(
        run_result("A", BASE), run_result("B", worse, "lite"), bench.GateRules()
    )
    assert cmp["gate"]["verdict"] == "refused"
    assert any("edition differs" in r for r in cmp["refusals"])
    assert len(cmp["tune"]["sources"]) == len(BASE)
    text = "\n".join(bench.compare_lines(cmp))
    assert "NOT GIVEN" in text and "lite baseline" in text
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(run_result("A", BASE)))
    b.write_text(json.dumps(run_result("B", worse, "lite")))
    assert bench.main(["--compare", str(a), str(b)]) == 4  # refused: no gate, not a pass
    assert bench.main(["--compare", str(a), str(b), "--advice"]) == 0


@pytest.mark.parametrize(
    ("verdicts", "advice", "code"),
    [
        (["fail", "refused"], False, 3),
        (["no_coverage"], False, 3),
        (["refused", "pass"], False, 4),
        (["pass"], False, 0),
        (["fail", "refused"], True, 0),
    ],
)
def test_gate_exit_a_failure_wins_over_a_refusal(verdicts, advice, code):
    assert bench.gate_exit(verdicts, advice) == code


def test_compare_files_exit_3_on_a_failed_gate_unless_advice(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    held = [entry("h0", holdout=True)]
    a.write_text(json.dumps(run_result("A", BASE + held, holdout=True)))
    worse = [entry(s["id"], s["bucket"], keep20=0) for s in BASE[:5]] + BASE[5:]
    worse.append(entry("h0", keep30=0, holdout=True))
    b.write_text(json.dumps(run_result("B", worse, holdout=True)))
    assert bench.main(["--compare", str(a), str(b)]) == 3
    out = capsys.readouterr().out
    assert "## B (20261111-120000) vs A" in out
    assert "Gate (tune split only): FAIL" in out
    assert "| gameplay-kills | 8 -> 8" not in out and "40 -> 0 (-40)" in out
    assert "HOLDOUT" not in out and "h0" not in out  # the holdout needs --holdout
    assert bench.main(["--compare", str(a), str(b), "--holdout"]) == 3
    out = capsys.readouterr().out
    assert "HOLDOUT" in out and "h0 (gameplay-kills): keep_30 -8" in out
    assert bench.main(["--compare", str(a), str(b), "--advice"]) == 0
    assert bench.main(["--compare", str(a), str(a)]) == 0
    with pytest.raises(SystemExit):  # removed, not aliased
        bench.main(["--compare", str(a), str(b), "--strict-gate"])
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"schema": 2, "videos": []}))  # a moment_eval file
    assert bench.main(["--compare", str(a), str(other)]) == 2


def test_relabelled_sources_are_left_out_and_fail_the_gate_unless_accepted(tmp_path, capsys):
    a = run_result("A", [{**s, "labels_sha256": "aa"} for s in BASE])
    new = [{**s, "labels_sha256": "aa"} for s in BASE]
    new[0] = {**entry("g0", keep20=0, keep30=0), "labels_sha256": "bb"}  # relabelled, worse
    new[1] = {**entry("g1", bucket="gameplay-nokills"), "labels_sha256": "aa"}  # new bucket
    b = run_result("B", new)
    cmp = bench.compare_results(a, b, bench.GateRules())
    assert cmp["gate"]["verdict"] == "fail"
    assert [f.split(";")[0] for f in cmp["gate"]["failures"]] == [
        "g0: labels_sha256 differ between the runs",
        "g1: bucket differ between the runs",
    ]
    assert any(w.startswith("g0: labels_sha256 differ") for w in cmp["warnings"])
    assert any(w.startswith("g1: bucket differ") for w in cmp["warnings"])
    assert cmp["tune"]["detection"]["b"][bench.ALL]["sources"] == len(BASE) - 2
    accepted = bench.compare_results(a, b, bench.GateRules(accept_relabel=True))
    assert accepted["gate"] == {"verdict": "pass", "failures": []}
    assert accepted["warnings"] == cmp["warnings"]  # still named
    fa, fb = tmp_path / "a.json", tmp_path / "b.json"
    fa.write_text(json.dumps(a))
    fb.write_text(json.dumps(b))
    assert bench.main(["--compare", str(fa), str(fb)]) == 3
    assert bench.main(["--compare", str(fa), str(fb), "--accept-relabel"]) == 0
    assert "WARNING: g0: labels_sha256 differ" in capsys.readouterr().out


def test_a_holdout_flag_that_differs_refuses_the_gate_without_naming_the_source():
    held = {**entry("h0", holdout=True), "labels_sha256": "aa"}
    a = run_result("A", [*BASE, held], holdout=True)
    # moved into the tune split (and relabelled): kept out of the tune deltas, and no gate
    b = run_result("B", [*BASE, {**entry("h0"), "labels_sha256": "bb"}], holdout=True)
    for flag in (False, True):
        cmp = bench.compare_results(a, b, bench.GateRules(), holdout=flag)
        assert cmp["gate"] == {"verdict": "refused", "failures": []}
        assert cmp["refusals"] == ["a source's holdout flag differs between the runs"]
        assert any("h0" in w for w in cmp["warnings"]) is flag
        assert "h0" not in json.dumps(cmp["tune"])
        assert ("h0" in "\n".join(bench.compare_lines(cmp))) is flag


def test_a_holdout_flag_that_differs_exits_4_through_main(tmp_path, capsys):
    """The refusal reaches ``--compare``'s exit code: 4, not a pass, and no holdout id named."""
    held = {**entry("h0", holdout=True), "labels_sha256": "aa"}
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(run_result("A", [*BASE, held], holdout=True)))
    b.write_text(json.dumps(run_result("B", [*BASE, {**held, "holdout": False}], holdout=True)))
    assert bench.main(["--compare", str(a), str(b)]) == 4
    out = capsys.readouterr().out
    assert "a source's holdout flag differs between the runs" in out and "h0" not in out


# -- the default edit --------------------------------------------------------------------------


def edit_of(keep=8, skip=1, clips=5, seconds=60.0, keeps=10, skips=5) -> dict:
    """A moment_eval ``edit`` record: the first ``keep`` of ``keeps`` keep ranges contained, ..."""
    return {
        "max_total": None,
        "clips": clips,
        "clips_all": clips,
        "seconds": seconds,
        "keep": {"contained": [[i, i + 1.0] for i in range(keep)], "total": keeps},
        "skip": {"contained": [[i, i + 1.0] for i in range(skip)], "total": skips},
        "reference": {"contained": [], "total": 0},
    }


def with_edits(sources, edit=None, highlights=None, only=()):
    """``sources`` (``entry`` dicts) with the same ranking and these edits; the keywords of
    ``edit_of`` are applied to the sources in ``only`` (all when empty)."""
    out = []
    for s in sources:
        mine = not only or s["id"] in only
        ranking = s["ranking"] | {
            "edit": edit_of(**(edit if mine and edit else {})),
            "edit_highlights": edit_of(**(highlights if mine and highlights else {})),
        }
        out.append({**s, "ranking": ranking})
    return out


@pytest.mark.parametrize(
    ("change", "failure"),
    [
        # the bucket's edits contain 40 keeps: 10% is 4
        (
            {"keep": 3},
            "gameplay-kills: edit_keep down 5, from 40/50 to 35/50 (keeps the default edit",
        ),
        ({"keep": 4}, None),  # 4 of 40 lost: within the allowance
        ({"skip": 3}, "gameplay-kills: edit_skip up 2, from 5/25 to 7/25 (skips the default edit"),
        ({"skip": 2}, None),
    ],
)
def test_the_default_edit_fails_and_the_highlights_edit_warns(change, failure):
    """The ranking holds but what plain ``clips`` exports loses keeps or gains skips: a FAIL.
    The same change in the 180 s highlights edit only warns (owner decision, 2026-12-23)."""
    a = run_result("A", with_edits(BASE))
    only = ["g0"]
    b = run_result("B", with_edits(BASE, edit=change, only=only))
    cmp = bench.compare_results(a, b, bench.GateRules())
    assert cmp["tune"]["ranking"]["a"] == cmp["tune"]["ranking"]["b"]
    if failure:
        assert cmp["gate"]["verdict"] == "fail"
        assert cmp["gate"]["failures"][0].startswith(failure), cmp["gate"]["failures"]
    else:
        assert cmp["gate"] == {"verdict": "pass", "failures": []}
    assert not any("edit" in w for w in cmp["warnings"])
    high = bench.compare_results(
        a, run_result("B", with_edits(BASE, highlights=change, only=only)), bench.GateRules()
    )
    assert high["gate"] == {"verdict": "pass", "failures": []}
    warned = [w for w in high["warnings"] if "edit_highlights_" in w]
    assert bool(warned) is bool(failure)
    if failure:
        assert warned[0].startswith(failure.replace("edit_", "edit_highlights_").split(" (")[0])
        assert warned[0].endswith("does not fail the gate)")
    text = "\n".join(bench.compare_lines(cmp))
    assert "Default edit (clips) / highlights (180 s)" in text
    assert "| gameplay-kills | 5 | 40 -> " in text


def test_the_default_edit_is_gated_on_the_sum_over_all_buckets():
    """Six buckets each lose one contained keep: each is within its limit, the sum of 48 lost 6."""
    six = [entry(f"s{i}", bucket, det=None) for i, bucket in enumerate(bench.BUCKETS[:6])]
    cmp = bench.compare_results(
        run_result("A", with_edits(six)),
        run_result("B", with_edits(six, edit={"keep": 7})),
        bench.GateRules(),
    )
    assert cmp["gate"]["failures"] == [
        "all: edit_keep down 6, from 48/60 to 42/60 (keeps the default edit contains; allowed 4.8)"
    ]


def test_results_files_without_the_edits_show_a_question_mark_and_do_not_fail(tmp_path, capsys):
    """A results file whose rankings have no edits (older than them): the table shows ``?``,
    the edit rules are skipped, and a source without them in one run is left out of both."""
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(run_result("A", BASE)))  # entry() stores no edits
    b.write_text(json.dumps(run_result("B", with_edits(BASE, edit={"keep": 0}))))
    assert bench.main(["--compare", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "Gate (tune split only): PASS" in out
    assert "| gameplay-kills | 0 +5? | ? | ? |" in out
    assert "?: the edits are not in this results file; re-run the bench" in out
    old = bench.render_report([run_result("A", BASE)], [])
    assert "| all | 0 +7? | ? |" in old and "re-run the bench" in old
    mixed = with_edits(BASE, edit={"keep": 0})
    mixed[0] = BASE[0]  # g0 has no edits in B: left out of A's sums too
    cmp = bench.compare_results(run_result("A", with_edits(BASE)), run_result("B", mixed),
                                bench.GateRules())  # fmt: skip
    edit = cmp["tune"]["edit"]
    assert edit["a"]["gameplay-kills"]["edit"]["keep"]["contained"] == 32
    assert edit["b"]["gameplay-kills"]["unknown"] == 1
    assert cmp["gate"]["verdict"] == "fail"  # the other four sources still count


def test_two_variants_report(tmp_path, fake_run):
    labels = {"k.json": {"video": VIDEO, "keep": [[0, 10], [900, 910]]}}
    manifest = write_manifest(
        tmp_path,
        [source("g", labels="k.json"), source("t", category="talk", bucket="talk")],
        labels,
        variants=[{"name": "base", "args": []}, {"name": "cand", "args": ["--no-vision"]}],
    )
    assert bench.main([str(manifest), "--sample-interval", "0", "--runs", "10"]) == 0
    assert len(fake_run.calls) == 4
    files = results_files(manifest)
    assert sorted(n.split("-", 2)[-1] for n in files) == ["base.json", "cand.json"]
    report = next((manifest.parent / "results").glob("*-report.md")).read_text()
    for part in (
        "## base: detection (tune)",
        "## cand: ranking (tune)",
        "| talk | 1 | 0 | 0 | 1 |",  # detected gameplay: sure-wrong
        "Sure-wrong: t",
        "| gameplay-kills | 1 | 1/2 |",
        "vs base",
        "Gate (tune split only): PASS",
        "## Resources",
    ):
        assert part in report, part


# -- review fixes ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "windows", "argv"),
    [
        (
            "uv run --project ../old cutpoint",
            False,
            ["uv", "run", "--project", "../old", "cutpoint"],
        ),
        ("'/opt/my tools/cutpoint' -v", False, ["/opt/my tools/cutpoint", "-v"]),
        (
            r"H:\cp-main\.venv\Scripts\cutpoint.exe",
            True,
            [r"H:\cp-main\.venv\Scripts\cutpoint.exe"],
        ),
        (r'"C:\My Tools\cutpoint.exe" --x', True, [r"C:\My Tools\cutpoint.exe", "--x"]),
    ],
)
def test_split_cmdline_keeps_windows_backslashes(text, windows, argv):
    assert bench.split_cmdline(text, windows=windows) == argv


def test_ctrl_c_stops_analyze_and_frees_the_lock(tmp_path, fake_run):
    manifest = write_manifest(tmp_path, [source("a"), source("b")])
    fake_run.interrupt = {"a"}
    assert bench.main([str(manifest), "--sample-interval", "0"]) == 130
    (proc,) = fake_run.procs
    # the child got the Ctrl+C too: waited for (not terminated), then killed when it hangs
    assert proc.actions == ["wait", "kill", "wait"]
    assert fake_run.analyzed() == ["a"]  # the bench stopped
    assert not bench.machine_lock().exists()
    other = FakeProc(0, "", RuntimeError())  # any other error terminates it first
    bench.stop_analyze(other, RuntimeError())
    assert other.actions[0] == "terminate"


def test_a_command_that_cannot_start_is_a_failed_job(tmp_path, fake_run):
    manifest = write_manifest(tmp_path, [source("a"), source("b")])
    fake_run.missing = {"a"}
    assert bench.main([str(manifest), "--sample-interval", "0"]) == 0
    assert fake_run.analyzed() == ["a", "b"]  # the bench went on
    (res,) = results_files(manifest).values()
    a, b = res["sources"]
    assert a["run"]["status"] == "failed" and a["run"]["error"]["code"] == "start_failed"
    assert a["errors"] == ["analyze failed: could not start (FileNotFoundError, errno 2)"]
    assert a["run"]["error"]["message"] == "could not start (FileNotFoundError, errno 2)"
    seen = json.dumps(
        [a["run"]["error"], a["errors"]]
    )  # the rest of the file names the bench's own paths
    assert "No such file" not in seen and fake_run.calls[0][0][0] not in seen
    assert b["run"]["status"] == "ok"


def test_an_analyze_error_keeps_its_code_and_never_its_message(tmp_path, fake_run):
    """The CLI's own error message may name a path: results and report keep only its code."""
    manifest = write_manifest(tmp_path, [source("a")])
    fake_run.fail = {"a"}
    fake_run.message = "cannot read /QxPathH/QxFileH.mp4"
    assert bench.main([str(manifest), "--sample-interval", "0"]) == 0
    (res,) = results_files(manifest).values()
    (a,) = res["sources"]
    assert a["run"]["error"] == {"code": "error"}
    assert a["errors"] == ["analyze failed (error)"]
    assert "QxPathH" not in json.dumps(res) and "QxFileH" not in json.dumps(res)


def bench_logs(manifest: Path) -> list[Path]:
    return sorted((manifest.parent / "logs").glob("*.log"))


def test_a_run_writes_its_log_file_with_the_full_message_and_nowhere_else(tmp_path, fake_run):
    """The run's log file holds the CLI's full error; results and report never name it."""
    manifest = write_manifest(tmp_path, [source("a")])
    fake_run.fail = {"a"}
    fake_run.message = "cannot read /QxPathH/QxFileH.mp4"
    assert bench.main([str(manifest), "--sample-interval", "0"]) == 0
    (log,) = bench_logs(manifest)
    text = log.read_text(encoding="utf-8")
    assert "analyze failed (exit 1)" in text and "cannot read /QxPathH/QxFileH.mp4" in text
    assert "INFO" in text and "ERROR" in text
    out = manifest.parent / "results"
    for f in out.iterdir():
        seen = f.read_text(encoding="utf-8")
        assert "QxPathH" not in seen and log.name not in seen and "logs" not in seen


def test_the_log_file_holds_a_traceback_logged_with_exc_info(tmp_path, fake_run, monkeypatch):
    """A traceback logged for a source reaches the log file."""

    def boom(*args, **kw):
        raise RuntimeError("QxTraceH")

    monkeypatch.setattr(bench.me, "evaluate_video", boom)
    labels = {"a.json": {"video": VIDEO, "keep": [[1, 2]]}}
    manifest = write_manifest(tmp_path, [source("a", labels="a.json")], labels)
    assert bench.main([str(manifest), "--sample-interval", "0"]) == 0
    (log,) = bench_logs(manifest)
    text = log.read_text(encoding="utf-8")
    assert "a: ranking not scored" in text and "RuntimeError: QxTraceH" in text


def test_an_unwritable_log_location_does_not_fail_the_run(tmp_path, fake_run, caplog):
    """A file where the logs folder should be: one warning, and the run goes on."""
    manifest = write_manifest(tmp_path, [source("a")])
    (manifest.parent / "logs").write_text("not a folder")
    assert bench.main([str(manifest), "--sample-interval", "0"]) == 0
    assert caplog.text.count("No log file") == 1
    assert len(results_files(manifest)) == 1


def test_two_runs_in_one_process_do_not_duplicate_log_lines(tmp_path, fake_run):
    """The file handler is removed after each run."""
    manifest = write_manifest(tmp_path, [source("a")])
    fake_run.fail = {"a"}
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    root.setLevel(logging.WARNING)  # a level the run lowers: it must put it back
    try:
        for _ in range(2):
            assert bench.main([str(manifest), "--sample-interval", "0"]) == 0
        assert root.level == logging.WARNING
    finally:
        root.setLevel(level)
    assert root.handlers == handlers
    text = "".join(f.read_text(encoding="utf-8") for f in bench_logs(manifest))
    assert text.count("analyze failed (exit 1)") == 2  # once per run


def test_the_log_handler_and_level_are_cleaned_up_when_the_run_raises(tmp_path):
    """An exception inside run_log still removes and closes the handler and restores the level."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    root.setLevel(logging.WARNING)
    seen = []
    try:
        with pytest.raises(RuntimeError, match="QxStopH"), bench.run_log(tmp_path, logging.INFO):
            seen = [h for h in root.handlers if h not in handlers]
            assert len(seen) == 1 and root.level == logging.INFO
            raise RuntimeError("QxStopH")
        assert root.level == logging.WARNING
    finally:
        root.setLevel(level)
    assert root.handlers == handlers
    assert seen[0].stream is None  # closed


def test_a_malformed_log_record_does_not_drop_the_log_file(tmp_path, monkeypatch):
    """A record that cannot be formatted is logging's own error: the file gets the next line."""
    monkeypatch.setattr(logging, "raiseExceptions", False)
    root = logging.getLogger()
    with bench.run_log(tmp_path, logging.INFO) as path:
        assert path is not None
        logging.getLogger("bench-test").info("bad %d", "text")
        logging.getLogger("bench-test").info("the next line")
        kept = [h for h in root.handlers if isinstance(h, logging.FileHandler)]
    assert kept, "the file handler was dropped"
    assert "the next line" in path.read_text(encoding="utf-8")


def test_a_log_file_that_cannot_be_written_never_ends_the_run(
    tmp_path, fake_run, monkeypatch, capsys, caplog
):
    """A full disk: the write or flush fails, once warned, and results, report and exit code stand."""

    class FullDisk:
        def write(self, text):
            return len(text)

        def flush(self):
            raise OSError(28, "No space left on device")

        def close(self):
            pass

    monkeypatch.setattr(logging.FileHandler, "_open", lambda self: FullDisk())
    manifest = write_manifest(tmp_path, [source("a"), source("b")])
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    root.setLevel(logging.WARNING)
    try:
        assert bench.main([str(manifest), "--sample-interval", "0"]) == 0
        assert root.level == logging.WARNING
    finally:
        root.setLevel(level)
    assert root.handlers == handlers
    assert len(results_files(manifest)) == 1
    assert list((manifest.parent / "results").glob("*-report.md"))
    assert caplog.text.count("Log file write failed") == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err and "No space left" not in err  # no logging error per line


def test_git_state_hashes_untracked_files(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "REPO", tmp_path)
    (tmp_path / "src").mkdir()
    new = tmp_path / "src" / "new.py"
    new.write_text("A = 1\n")
    answers = {
        "rev-parse": "abc123\n",
        "status": "?? src/new.py\n",
        "diff": "",
        "ls-files": "src/new.py\0",
    }
    monkeypatch.setattr(bench, "_git", lambda *a: answers[a[0]])
    first = bench.git_state()
    assert first.startswith("abc123+dirty.")
    new.write_text("A = 2\n")
    assert bench.git_state() != first  # same status and diff, other bytes
    answers["status"] = ""
    assert bench.git_state() == "abc123"


def test_config_and_cache_are_part_of_the_stamp(tmp_path, fake_run):
    manifest = write_manifest(
        tmp_path,
        [source("a")],
        variants=[{"name": "base"}, {"name": "own", "args": [], "cache": "cache-own"}],
    )
    root = manifest.parent
    argv = [str(manifest), "--sample-interval", "0"]
    assert bench.main(argv) == 0
    envs = {Path(c[c.index("--out") + 1]).parent.name: e for c, e in fake_run.calls}
    assert envs["base"]["CUTPOINT_CACHE_DIR"] == str(root / "cache")
    assert envs["own"]["CUTPOINT_CACHE_DIR"] == str(root / "cache-own")
    assert bench.main(argv) == 0
    assert len(fake_run.calls) == 2  # reused
    (root / "home").mkdir(exist_ok=True)
    (root / "home" / "config.json").write_text('{"vision": true}')
    assert bench.main(argv) == 0
    assert len(fake_run.calls) == 4  # the config changed
    assert bench.main([*argv, "--cache", str(tmp_path / "elsewhere")]) == 0
    assert len(fake_run.calls) == 5  # base has another cache now; own keeps its own
    assert fake_run.calls[-1][1]["CUTPOINT_CACHE_DIR"] == str(tmp_path / "elsewhere")


@pytest.mark.parametrize(
    ("platform", "hooked", "raised"),
    [("win32", "break", KeyboardInterrupt), ("linux", "term", "stop")],
)
def test_stop_signals_are_a_ctrl_c_while_the_bench_runs(monkeypatch, platform, hooked, raised):
    fake_break = signal.SIGINT  # stands in for signal.SIGBREAK, which only Windows has
    monkeypatch.setattr(bench.signal, "SIGBREAK", fake_break, raising=False)
    monkeypatch.setattr(bench.sys, "platform", platform)
    sigs = {"break": fake_break, "term": signal.SIGTERM}
    before = {k: signal.getsignal(v) for k, v in sigs.items()}
    raised = bench.StopRequested if raised == "stop" else raised
    with bench.stop_signals_as_interrupt():
        for name, sig in sigs.items():
            handler = signal.getsignal(sig)
            if name != hooked:
                assert handler is before[name]  # the other platform's signal is left alone
                continue
            with pytest.raises(raised) as caught:
                handler(sig, None)
            assert isinstance(caught.value, KeyboardInterrupt)
            # Ctrl+Break reached the child too; a SIGTERM to the bench did not
            assert isinstance(caught.value, bench.StopRequested) is (name == "term")
    assert {k: signal.getsignal(v) for k, v in sigs.items()} == before  # restored


def test_sigterm_stops_the_child_actively_and_frees_the_lock(tmp_path, fake_run):
    manifest = write_manifest(tmp_path, [source("a"), source("b")])
    fake_run.stop = {"a"}
    assert bench.main([str(manifest), "--sample-interval", "0"]) == 130  # as cutpoint's CLI
    (proc,) = fake_run.procs
    assert proc.actions[0] == "terminate"  # not only a wait for a child that got nothing
    assert fake_run.analyzed() == ["a"]
    assert not bench.machine_lock().exists()


def test_interrupt_while_taking_the_lock_or_writing_the_report_frees_it(
    tmp_path, monkeypatch, fake_run
):
    lock = tmp_path / "x.lock"

    def broken_fdopen(fd, *a, **kw):
        os.close(fd)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(bench.os, "fdopen", broken_fdopen)
        with pytest.raises(KeyboardInterrupt), bench.bench_lock(lock):
            pass
    assert not lock.exists()

    manifest = write_manifest(tmp_path, [source("a")])

    def interrupted(*a, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(bench, "render_report", interrupted)
    assert bench.main([str(manifest), "--sample-interval", "0"]) == 130
    assert not bench.machine_lock().exists()


# -- menu time ---------------------------------------------------------------------------------


def menus_file(video: str = "a.mp4", menus: list | None = None, **top) -> dict:
    spans = [
        {"start": "0:10", "end": 30, "category": "lobby"},
        {"start": 30, "end": 40, "category": "replay", "unsure": True, "why": "x"},
        {"start": 60, "end": "1:20", "category": "select"},
    ]
    return {"schema": 1, "video": video, "duration": 100, "reviewed": False,
            "menus": spans if menus is None else menus, **top}  # fmt: skip


def menu_source(sid: str, data: dict, **over) -> tuple[dict, dict]:
    """A manifest source with the menu file ``data`` (pinned by its sha256) and the labels
    dict for :func:`write_manifest`."""
    name = f"{sid}.menus.json"
    digest = hashlib.sha256(json.dumps(data).encode()).hexdigest()
    return source(sid, menus=name, menus_sha256=digest, **over), {name: data}


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (menus_file(schema=2), '"schema": 1'),
        (menus_file("b.mp4"), "not the source's file 'a.mp4'"),
        (menus_file(reviewed="no"), "'reviewed' must be"),
        (menus_file(menus=[{"start": 5, "end": 5, "category": "lobby"}]), "not before end"),
        (menus_file(menus=[{"start": "1:75", "end": 9, "category": "lobby"}]), "mm:ss"),
        (menus_file(menus=[{"start": 90, "end": 110, "category": "lobby"}]), "after the duration"),
        (menus_file(menus=[{"start": 1, "end": 9, "category": "gameplay"}]), "category 'gameplay'"),
        (
            menus_file(menus=[{"start": 1, "end": 9, "category": "lobby", "unsure": "y"}]),
            "'unsure' must be",
        ),
        (
            menus_file(
                menus=[
                    {"start": 10, "end": 20, "category": "lobby"},
                    {"start": 15, "end": 25, "category": "loading"},
                ]
            ),
            "sort them, no overlaps",
        ),
        (
            menus_file(
                menus=[
                    {"start": 30, "end": 40, "category": "lobby"},
                    {"start": 10, "end": 20, "category": "loading"},
                ]
            ),
            "sort them, no overlaps",
        ),
    ],
)
def test_menu_file_errors(tmp_path, data, message):
    src, labels = menu_source("a", data)
    with pytest.raises(bench.ManifestError, match=message):
        bench.load_manifest(write_manifest(tmp_path, [src], labels))


def test_menu_file_hash_and_manifest_keys(tmp_path):
    src, labels = menu_source("a", menus_file())
    m = bench.load_manifest(write_manifest(tmp_path, [src], labels))
    spans = m.sources[0].menus
    assert [(s["start"], s["end"], s["menu"]) for s in spans] == [
        (10.0, 30.0, True),
        (30.0, 40.0, False),
        (60.0, 80.0, True),
    ]
    assert bench.source_entry(m.sources[0])["menus_sha256"] == src["menus_sha256"]
    assert "menus" not in bench.source_entry(bench.Source("b", Path(), "", "", False))
    for i, (bad, message) in enumerate(
        [
            ({**src, "menus_sha256": "00"}, "the menus file's sha256 is " + src["menus_sha256"]),
            ({**src, "menus_sha256": None}, "'menus_sha256' is None"),
            ({**source("a"), "menus_sha256": "00"}, "'menus_sha256' without 'menus'"),
        ]
    ):
        with pytest.raises(bench.ManifestError, match=message):
            bench.load_manifest(write_manifest(tmp_path / str(i), [bad], labels))


def test_menu_labels_need_one_file(tmp_path):
    src, labels = menu_source("a", menus_file("folder"), input="footage/folder")
    path = write_manifest(tmp_path, [src], labels)
    (path.parent / "footage" / "folder").unlink()
    (path.parent / "footage" / "folder").mkdir()
    with pytest.raises(bench.ManifestError, match="input of one file, not a folder"):
        bench.load_manifest(path)


def labels_of(*spans) -> list[dict]:
    return [
        {"start": a, "end": b, "category": c, "menu": c in bench.MENU_CATEGORIES}
        for a, b, c in spans
    ]


def test_score_menus_seconds_and_tolerance():
    labels = labels_of((10, 30, "lobby"), (30, 40, "replay"), (60, 80, "select"), (90, 91, "map"))
    # 9.5-29: an early start (in the tolerance) and a late end; 35-45: neutral, then 4 s on
    # gameplay past the tolerance; 70-72 inside the select
    m = bench.score_menus([(9.5, 29.0), (35.0, 45.0), (70.0, 72.0)], labels)
    assert m["menu_s"] == 41 and m["neutral_s"] == 10 and m["detected_s"] == 31.5
    assert m["menu_tp_s"] == 21  # 10-29 and 70-72
    assert m["menu_fp_s"] == 4  # 41-45; 9.5-10 lies in the tolerance
    # missed: 61-70 and 72-79 of the select (narrowed by 1 s); 29-30 of the lobby and the 1 s
    # map lie in the tolerance
    assert m["menu_fn_s"] == 16
    assert m["menu_precision"] == pytest.approx(21 / 25)
    assert m["menu_recall"] == pytest.approx(1 - 16 / 36)  # narrowed lobby and select
    assert m["fp_spans"] == [[41.0, 45.0]] and m["fn_spans"] == [[61.0, 70.0], [72.0, 79.0]]
    exact = bench.score_menus([(9.5, 29.0)], labels, tolerance=0)
    assert (exact["menu_fp_s"], exact["menu_fn_s"]) == (0.5, 22)
    none = bench.score_menus([], labels_of((5, 9, "cutscene")))
    assert none["menu_precision"] is None and none["menu_recall"] is None
    assert none["menu_tp_s"] == none["menu_fp_s"] == 0.0


def write_events(project: Path, spans, ocr: bool = True, sources: int = 1) -> None:
    project.mkdir(parents=True, exist_ok=True)
    names = [f"{i}{VIDEO}" for i in range(sources)]
    stats = {"ocr": {n: {"menu_spans": spans} for n in names}}
    data = {"sources": [f"D:/Videos/{n}" for n in names], "stats": stats if ocr else {}}
    (project / "events.json").write_text(json.dumps(data), encoding="utf-8")


def test_menu_scores_per_source_and_bucket_from_events_json(tmp_path):
    a, la = menu_source("a", menus_file())
    b, lb = menu_source("b", menus_file("b.mp4"), bucket="gameplay-nokills")
    m = bench.load_manifest(write_manifest(tmp_path, [a, b, source("c")], la | lb))
    write_events(tmp_path / "p" / "a", [[10.0, 30.0], [60.0, 70.0]])
    write_events(tmp_path / "p" / "b", [[50.0, 58.0]])
    write_events(tmp_path / "p" / "c", [[0.0, 99.0]])  # no menu labels: not scored
    entries = []
    for s in m.sources:
        project = tmp_path / "p" / s.id
        write_highlights(project)
        entries.append(bench.source_entry(s) | bench.score_source(s, project, 5, 7, 0.5))
    assert entries[0]["menus"]["menu_fn_s"] == 9 and entries[0]["errors"] == []
    assert entries[1]["menus"]["menu_fp_s"] == 8  # 50-58: past the tolerance of 60
    assert "menus" not in entries[2]
    menus = bench.summarize(entries)["tune"]["menus"]
    assert set(menus) == {"gameplay-kills", "gameplay-nokills", bench.ALL}
    total = menus[bench.ALL]
    assert (total["sources"], total["menu_s"], total["menu_tp_s"]) == (2, 80, 30)
    assert (total["menu_fp_s"], total["menu_fn_s"]) == (8, 9 + 36)
    assert total["menu_precision"] == pytest.approx(30 / 38)
    assert total["menu_recall"] == pytest.approx(1 - 45 / 72)  # narrowed base, as fn
    result = run_result("A", entries) | {"holdout_viewed": False}
    report = "\n".join(bench._menu_table(result["summary"]["tune"]["menus"], entries))
    assert "| a | 40 | 30 | 0 | 9 | 100% |" in report
    assert "- b: false menu 50-58; missed 11-29, 61-79" in report
    # no events.json, no OCR stats, or a project of two sources: an error, no score
    for name, write in [
        ("none", None),
        ("noocr", lambda p: write_events(p, [], ocr=False)),
        ("two", lambda p: write_events(p, [], sources=2)),
    ]:
        project = tmp_path / "q" / name
        write_highlights(project)
        if write:
            write(project)
        out = bench.score_source(m.sources[0], project, 5, 7, 0.5)
        assert out["menus"] is None and out["errors"][0].startswith("menus: ")


def menu_entry(sid, bucket="gameplay-kills", tp=100.0, fp=0.0, fn=20.0, menu=120.0):
    m = {"menu_s": menu, "menu_tp_s": tp, "menu_fp_s": fp, "menu_fn_s": fn}
    return {**entry(sid, bucket), "menus": m, "menus_sha256": "aa"}


MENU_BASE = [menu_entry("g0"), menu_entry("g1", fp=60.0)]


@pytest.mark.parametrize(
    ("b", "failure"),
    [
        ([menu_entry("g0", fp=7.0), MENU_BASE[1]], "menu_fp_s up 7.0 s (allowed 6.0)"),
        ([menu_entry("g0", fn=34.0), MENU_BASE[1]], "menu_recall down 0.06"),
        ([MENU_BASE[0], {**entry("g1"), "menus": None, "menus_sha256": "aa"}], "g1: scored in A"),
        ([menu_entry("g0", fp=6.0, fn=31.0), MENU_BASE[1]], None),  # within both limits
    ],
)
def test_menu_gate_rules(b, failure):
    cmp = bench.compare_results(run_result("A", MENU_BASE), run_result("B", b), bench.GateRules())
    fails = cmp["gate"]["failures"]
    if failure is None:
        assert fails == []
    else:
        assert any(failure in f for f in fails), fails


def test_menu_compare_lines_and_relabelled_menus(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(run_result("A", MENU_BASE)))
    b.write_text(json.dumps(run_result("B", [menu_entry("g0", fp=12.0, fn=10.0), MENU_BASE[1]])))
    assert bench.main(["--compare", str(a), str(b), "--gate-menu-fp-rise", "20"]) == 0
    out = capsys.readouterr().out
    assert "Menu time (sources with menu labels scored in both; A -> B):" in out
    assert "| gameplay-kills | 200 -> 200 | 60 -> 72 | 40 -> 30 | 77% -> 74% | 83% -> 88% |" in out
    assert "g0 (gameplay-kills): menu_fp_s +12, menu_fn_s -10" in out
    assert "Gate (tune split only): PASS" in out
    assert bench.main(["--compare", str(a), str(b), "--gate-menu-fp-rise", "20"]) == 0
    assert bench.main(["--compare", str(a), str(b)]) == 3
    relabelled = [{**menu_entry("g0", fp=50.0), "menus_sha256": "bb"}, MENU_BASE[1]]
    for accept, verdict in ((False, "fail"), (True, "pass")):
        cmp = bench.compare_results(
            run_result("A", MENU_BASE),
            run_result("B", relabelled),
            bench.GateRules(accept_relabel=accept),
        )
        assert cmp["gate"]["verdict"] == verdict
        assert any(w.startswith("g0: menus_sha256 differ") for w in cmp["warnings"])


def test_a_source_dropped_from_b_is_lost_and_fails_the_gate():
    a = run_result("A", [entry("g0")])
    b = run_result("B", [])  # the candidate run lists no source at all
    cmp = bench.compare_results(a, b, bench.GateRules())
    assert cmp["tune"]["lost"] == ["g0"]
    assert cmp["gate"]["verdict"] == "fail"
    assert any("g0: scored in A" in f for f in cmp["gate"]["failures"])
    # a dropped holdout source is not named without --holdout, and a source A never scored
    # does not count
    held = run_result(
        "A",
        [entry("h0", holdout=True), {**entry("g1"), "detection": None, "ranking": None}],
        holdout=True,
    )
    assert bench.compare_results(held, b, bench.GateRules())["gate"]["verdict"] == "no_coverage"


def test_no_comparable_coverage_is_its_own_verdict(tmp_path):
    unscored = {**entry("g0"), "detection": None, "ranking": None}
    cmp = bench.compare_results(
        run_result("A", [unscored]), run_result("B", [unscored]), bench.GateRules()
    )
    assert cmp["gate"]["verdict"] == "no_coverage"
    assert "NOT GIVEN (no source scored in both runs)" in "\n".join(bench.compare_lines(cmp))
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(run_result("A", [unscored])))
    b.write_text(json.dumps(run_result("B", [unscored])))
    assert bench.main(["--compare", str(a), str(b)]) == 3
    assert bench.main(["--compare", str(a), str(b), "--advice"]) == 0


def _labelled(sid, ranked=True, **over):
    return {**entry(sid, **over), "labels": f"{sid}.json", **({} if ranked else {"ranking": None})}


def test_labelled_sources_without_a_ranking_in_both_runs_are_named_not_gated(capsys, tmp_path):
    """The gate passes, and says how many labelled sources it could not compare on ranking."""
    both = [_labelled("u0", ranked=False), _labelled("u1", ranked=False)]
    rest = [_labelled("g0"), _labelled("g1"), entry("g2")]  # g2 has no labels: not counted
    a, b = run_result("A", [*rest, *both]), run_result("B", [*rest, *both])
    cmp = bench.compare_results(a, b, bench.GateRules())
    assert cmp["gate"] == {"verdict": "pass", "failures": []}
    assert cmp["ranking_not_compared"] == {"ids": ["u0", "u1"], "labelled": 4}
    lines = bench.compare_lines(cmp)
    assert "- ranking not compared for 2 of 4 labelled sources: u0, u1" in lines
    assert lines.index("### Gate (tune split only): PASS") < len(lines) - 1
    fa, fb = tmp_path / "a.json", tmp_path / "b.json"
    fa.write_text(json.dumps(a))
    fb.write_text(json.dumps(b))
    assert bench.main(["--compare", str(fa), str(fb)]) == 0
    assert "ranking not compared for 2 of 4 labelled sources: u0, u1" in capsys.readouterr().out
    # the verdict and the exit code are those of the same runs without the line
    plain = [{k: v for k, v in s.items() if k != "labels"} for s in (*rest, *both)]
    same = bench.compare_results(run_result("A", plain), run_result("B", plain), bench.GateRules())
    assert same["gate"] == cmp["gate"] and same["ranking_not_compared"]["ids"] == []
    assert not any("ranking not compared" in line for line in bench.compare_lines(same))


def test_no_ranking_line_when_every_labelled_source_is_scored():
    """Nothing to say: no line."""
    run = [_labelled("g0"), _labelled("g1")]
    cmp = bench.compare_results(run_result("A", run), run_result("B", run), bench.GateRules())
    assert cmp["ranking_not_compared"] == {"ids": [], "labelled": 2}
    assert not any("ranking not compared" in line for line in bench.compare_lines(cmp))


def test_a_source_scored_in_a_and_lost_in_b_is_in_the_failure_not_the_ranking_line():
    """A source only A ranked fails the gate by its own rule; it is not listed twice."""
    a = run_result("A", [_labelled("g0"), _labelled("g1"), _labelled("g2", ranked=False)])
    b = run_result("B", [_labelled("g0"), _labelled("g1", ranked=False), _labelled("g2")])
    cmp = bench.compare_results(a, b, bench.GateRules())
    assert cmp["gate"]["verdict"] == "fail"
    assert any(f.startswith("g1: scored in A") for f in cmp["gate"]["failures"])
    assert cmp["ranking_not_compared"] == {"ids": ["g2"], "labelled": 3}  # A had none for g2


def test_a_holdout_source_is_named_in_the_ranking_line_only_with_the_holdout_viewed():
    """Without --holdout (or a run that did not view it) no holdout id or count appears."""
    held = _labelled("h0", ranked=False, holdout=True)
    a, b = (
        run_result("A", [_labelled("g0"), held], holdout=True),
        run_result("B", [_labelled("g0"), held], holdout=True),
    )
    cmp = bench.compare_results(a, b, bench.GateRules())
    assert cmp["ranking_not_compared"] == {"ids": [], "labelled": 1}
    assert "h0" not in "\n".join(bench.compare_lines(cmp))
    viewed = bench.compare_results(a, b, bench.GateRules(), holdout=True)
    assert viewed["ranking_not_compared"] == {"ids": ["h0 (holdout)"], "labelled": 2}
    assert (
        "- ranking not compared for 1 of 2 labelled sources: h0 (holdout)"
        in bench.compare_lines(viewed)
    )
    assert viewed["gate"] == cmp["gate"]
    one = run_result("B", [_labelled("g0"), held])  # B did not view the holdout
    assert bench.compare_results(a, one, bench.GateRules(), holdout=True)[
        "ranking_not_compared"
    ] == {"ids": [], "labelled": 1}


def test_menu_recall_uses_the_narrowed_base_of_fn():
    labels = [
        {"start": 10.0, "end": 30.0, "category": "select", "menu": True},
    ]
    assert bench.score_menus([], labels)["menu_recall"] == 0
    m = bench.score_menus([(11.0, 29.0)], labels)
    assert m["menu_fn_s"] == 0 and m["menu_recall"] == 1
    # a label as short as the tolerance has no narrowed span: no recall to give
    short = [{"start": 10.0, "end": 11.5, "category": "select", "menu": True}]
    assert bench.score_menus([], short)["menu_recall"] is None


def test_a_short_menu_label_found_then_missed_fails_the_gate():
    """Recall cannot see a label of 2 s or less (no narrowed span): a lost one is counted."""
    labels = labels_of((10, 12, "lobby"), (40, 60, "select"))
    found = bench.score_menus([(10.5, 11.0), (40.0, 60.0)], labels)
    lost = bench.score_menus([(40.0, 60.0)], labels)
    assert (found["menu_short_missed"], lost["menu_short_missed"]) == (0, 1)
    assert found["menu_recall"] == lost["menu_recall"] == 1

    def result(run, menus):
        return run_result(run, [{**entry("g0"), "menus": menus, "menus_sha256": "aa"}])

    cmp = bench.compare_results(result("A", found), result("B", lost), bench.GateRules())
    assert cmp["gate"]["verdict"] == "fail"
    assert cmp["gate"]["failures"][0].startswith(
        "gameplay-kills: menu_short_missed up 1, from 0 to 1 (menu labels of 2 s or less"
    )
    assert "| 0 -> 1 |" in "\n".join(bench.compare_lines(cmp))
    back = bench.compare_results(result("A", lost), result("B", found), bench.GateRules())
    assert back["gate"]["verdict"] == "pass"


def test_results_files_without_the_new_fields_compare(tmp_path, capsys):
    """A results file from before menu_short_missed and ref_30 gating loads and compares: the
    unknown count is shown as such and does not fail the gate."""
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(run_result("A", MENU_BASE)))  # no menu_short_missed, no ref_*
    new = [{**s, "menus": s["menus"] | {"menu_short_missed": 1}} for s in MENU_BASE]
    b.write_text(json.dumps(run_result("B", new)))
    assert bench.main(["--compare", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "Gate (tune split only): PASS" in out
    assert "| ? -> 2 |" in out and "not in this results file; re-run the bench" in out


# -- kill credit -------------------------------------------------------------------------------

# planted in events.json; none of them may reach the results, the logs or the report
TAG, KILLER, VICTIM, LABEL, DESC = "QxTagOwn", "QxKillerB", "QxVictimC", "QxLabelD", "QxDescE"
NOTE = "QxNoteF"  # a kill file's free-text note: never copied either


def kills_file(video: str = "a.mp4", kills: list | None = None, **top) -> dict:
    marks = [{"t": "1:00", "replay": False}, {"t": 70, "replay": True, "unsure": True}]
    return {"schema": 1, "video": video, "duration": 600, "labelled_by": "draft",
            "reviewed": False, "covered": [[0, 300]],
            "kills": marks if kills is None else kills, **top}  # fmt: skip


def kill_source(sid: str, data: dict, **over) -> tuple[dict, dict]:
    """A manifest source with the kill file ``data`` (pinned by its sha256) and the labels
    dict for :func:`write_manifest`."""
    name = f"{sid}.kills.json"
    digest = hashlib.sha256(json.dumps(data).encode()).hexdigest()
    return source(sid, kills=name, kills_sha256=digest, **over), {name: data}


def ocr_event(
    t: float, kind: str = "kill", end: float | None = None, video: str = VIDEO, **details
) -> dict:
    return {"source": f"D:/Videos/{video}", "start": t, "end": t + 1 if end is None else end,
            "kind": "ocr", "type": kind, "label": LABEL, "description": DESC,
            "details": {"killer": KILLER, "victim": VICTIM, **details}}  # fmt: skip


def write_kill_events(project: Path, events: list[dict], tags: list | None = None) -> None:
    project.mkdir(parents=True, exist_ok=True)
    data = {"settings": {"ocr": {"tags": [TAG] if tags is None else tags}},
            "sources": [f"D:/Videos/{VIDEO}"], "events": events}  # fmt: skip
    (project / "events.json").write_text(json.dumps(data), encoding="utf-8")


def found_kills(tmp_path: Path, events: list[dict], tags: list | None = None) -> dict:
    write_kill_events(tmp_path / "p", events, tags)
    return bench.kill_events(tmp_path / "p", {VIDEO})


@pytest.mark.parametrize(
    ("labels", "kills", "pairs"),
    [
        ([10.0, 10.5], [10.2], [(0, 0)]),  # two labels near one kill: one match
        ([10.0], [11.6], []),  # beyond the tolerance
        ([5.0], [3.5], [(0, 0)]),  # exactly the tolerance
        ([0.0, 1.4], [1.0, 2.8], [(0, 0), (1, 1)]),  # nearest-first would leave 0.0 unmatched
    ],
)
def test_kill_labels_match_kills_one_to_one(labels, kills, pairs):
    """A label and a kill read match once, within the tolerance, as many pairs as can be."""
    assert bench.match_times(labels, kills, 1.5) == pairs


def test_kill_counts_skip_multikills_show_popup_credit_apart_and_never_credit_a_replay(tmp_path):
    """Multikills are no kills, popup credit is counted apart, and a replay kill is no credit."""
    events = [
        ocr_event(10, player_kill=True),
        ocr_event(20, player_kill=True, credit="popup"),
        ocr_event(20.5, "multikill", player=True),
        ocr_event(30, player_kill=True, entry="popup"),
        ocr_event(40, player_kill=False),
        ocr_event(48, "replay", end=49, sightings=3),
        ocr_event(50, player_kill=True, replay=True),  # a replay keeps no credit
        ocr_event(52, replay=True, replay_of=10),
        ocr_event(100, "replay", end=100.5, sightings=1),  # too short and seen once: no replay
    ]
    labels = {"covered": [(0.0, 600.0)], "kills": [{"t": 10.0, "replay": False},
                                                    {"t": 50.0, "replay": True}]}  # fmt: skip
    k = bench.score_kills(found_kills(tmp_path, events), labels)
    counts = {n: k[n] for n in (*bench.KILL_METRICS, "replay_s", "tags_set")}
    assert counts == {"kills_read": 4, "credited": 3, "credited_tags": 1, "credited_popup": 2,
                      "replay_kills": 2, "replay_spans": 1, "replay_s": 1.0, "tags_set": True}  # fmt: skip
    lab = k["labels"]
    assert (lab["credit_recall"], lab["replay_marked"], lab["replay_credited"]) == (1, 1, 0)
    assert bench.score_kills(found_kills(tmp_path, events, tags=[]), None)["tags_set"] is False


def test_kill_credit_precision_counts_only_credited_kills_inside_covered(tmp_path):
    """A credited kill outside the stretches the labels cover is neither right nor wrong."""
    events = [ocr_event(t, player_kill=True) for t in (10.5, 80.0, 200.0)]
    labels = {"covered": [(0.0, 100.0)], "kills": [{"t": 10.0, "replay": False},
                                                    {"t": 60.0, "replay": False}]}  # fmt: skip
    lab = bench.score_kills(found_kills(tmp_path, events), labels)["labels"]
    assert (lab["credit_hits"], lab["live_labels"], lab["credit_recall"]) == (1, 2, 0.5)
    assert (lab["credited_covered_hits"], lab["credited_covered"]) == (1, 2)
    assert lab["credit_precision"] == 0.5  # 1 of 3 if the kill at 200 counted
    # the label at 10.2 may take the kill at 9.0 for recall; precision pairs it with 11.0 inside
    edge = {"covered": [(10.0, 100.0)], "kills": [{"t": 10.2, "replay": False}]}
    events = [ocr_event(t, player_kill=True) for t in (9.0, 11.0)]
    assert bench.score_kills(found_kills(tmp_path, events), edge)["labels"]["credit_precision"] == 1


def test_replay_seconds_of_a_folder_input_add_up_per_video(tmp_path):
    """Replays of two videos are not merged on one timeline."""
    events = [ocr_event(10, "replay", end=20, video=v, sightings=3) for v in ("a.mp4", "b.mp4")]
    events[1] |= {"start": 12, "end": 22}
    write_kill_events(tmp_path / "p", events)
    k = bench.score_kills(bench.kill_events(tmp_path / "p", None), None)
    assert (k["replay_spans"], k["replay_s"]) == (2, 20.0)


@pytest.mark.parametrize("path", [f"D:/Videos/{VIDEO}", f"C:\\clips\\{VIDEO}"])
def test_kills_are_matched_by_file_name_on_any_system(tmp_path, path):
    """A project made on Windows names its source with backslashes."""
    write_kill_events(tmp_path / "p", [ocr_event(10, player_kill=True) | {"source": path}])
    assert len(bench.kill_events(tmp_path / "p", {VIDEO})["kills"]) == 1


def test_kills_of_a_linked_input_are_those_of_its_target(tmp_path):
    """events.json names the target of a symlinked input, which may have another name."""
    target = tmp_path / "store" / VIDEO
    target.parent.mkdir()
    target.write_bytes(b"x")
    link = tmp_path / "a.mp4"
    link_file(link, target)
    write_kill_events(tmp_path / "p", [ocr_event(10, player_kill=True)])
    src = bench.Source("a", link, "gameplay", "gameplay-kills", False)
    assert bench.score_source(src, tmp_path / "p", 1, 7, 0.5)["kills"]["credited"] == 1


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"start": None}, "TypeError"),
        ({"start": "QxStartG"}, "ValueError"),
        ({"details": ["QxStartG"]}, "AttributeError"),
        ({"settings": ["QxStartG"]}, "AttributeError"),
        ({"events": [7]}, "AttributeError"),
    ],
)
def test_a_malformed_events_json_neither_stops_the_bench_nor_leaks_its_content(
    tmp_path, change, error
):
    """A malformed events.json gives a fixed problem line and no kill score."""
    event = ocr_event(10, player_kill=True)
    top = {k: v for k, v in change.items() if k in ("settings", "events")}
    event |= {k: v for k, v in change.items() if k not in top}
    project = tmp_path / "p"
    write_kill_events(project, [event])
    doc = json.loads((project / "events.json").read_text(encoding="utf-8")) | top
    (project / "events.json").write_text(json.dumps(doc), encoding="utf-8")
    labels = {"covered": [(0.0, 600.0)], "kills": []}
    src = bench.Source("a", tmp_path / "none", "gameplay", "gameplay-kills", False, kills=labels)
    out = bench.score_source(src, project, 1, 7, 0.5)
    assert out["kills"] is None
    assert out["errors"][0] == f"kills: events.json not readable ({error})"
    assert "QxStartG" not in json.dumps(out)


def test_a_missing_events_json_is_named_without_the_project_path(tmp_path):
    """The problem line of a project without events.json holds no path (a --reuse folder is the
    user's own and may be named after the footage)."""
    project = tmp_path / "QxFolderH"
    project.mkdir()
    labels = {"covered": [(0.0, 600.0)], "kills": []}
    src = bench.Source("a", tmp_path / "none", "gameplay", "gameplay-kills", False, kills=labels)
    out = bench.score_source(src, project, 1, 7, 0.5)
    assert out["kills"] is None
    kills = [e for e in out["errors"] if e.startswith("kills:")]
    assert kills == ["kills: events.json not readable (FileNotFoundError, errno 2)"]
    assert "QxFolderH" not in json.dumps(out)


def planted_source(tmp_path):
    """A gameplay source with kill labels, as the problem-line tests score it."""
    kills = {"covered": [(0.0, 600.0)], "kills": []}
    return bench.Source("a", tmp_path / "none", "gameplay", "gameplay-kills", False, kills=kills)


def test_a_project_without_highlights_json_is_named_without_its_path(tmp_path):
    """The highlights.json problem line of a project folder holds no path."""
    project = tmp_path / "QxFolderH"
    project.mkdir()
    out = bench.score_source(planted_source(tmp_path), project, 1, 7, 0.5)
    assert "highlights.json: not readable (FileNotFoundError, errno 2)" in out["errors"]
    assert "QxFolderH" not in json.dumps(out)


def test_a_highlights_json_that_is_not_json_does_not_leak_its_content(tmp_path):
    """The problem line of a highlights.json that is not JSON holds only the error type."""
    project = tmp_path / "QxFolderH"
    project.mkdir()
    (project / "highlights.json").write_text("QxContentH {", encoding="utf-8")
    out = bench.score_source(planted_source(tmp_path), project, 1, 7, 0.5)
    assert "highlights.json: not readable (JSONDecodeError)" in out["errors"]
    assert "QxFolderH" not in json.dumps(out) and "QxContentH" not in json.dumps(out)


@pytest.mark.parametrize(
    ("events", "line"),
    [
        (None, "menus: events.json not readable (FileNotFoundError, errno 2)"),
        ("QxContentH {", "menus: events.json not readable (JSONDecodeError)"),
        ('{"stats": "QxContentH"}', "menus: events.json not readable (AttributeError)"),
    ],
)
def test_menu_problem_lines_hold_no_path_and_no_file_content(tmp_path, events, line):
    """A project with menu labels and a missing or malformed events.json: a fixed line."""
    a, la = menu_source("a", menus_file())
    m = bench.load_manifest(write_manifest(tmp_path, [a], la))
    project = tmp_path / "QxFolderH"
    write_highlights(project)
    if events is not None:
        (project / "events.json").write_text(events, encoding="utf-8")
    out = bench.score_source(m.sources[0], project, 1, 7, 0.5)
    assert out["menus"] is None
    got = [e for e in out["errors"] if e.startswith("menus:")]
    assert got == [line]
    assert "QxFolderH" not in json.dumps(out) and "QxContentH" not in json.dumps(out)


def test_the_benchs_own_menu_text_is_kept_and_content_cannot_enter_it(tmp_path):
    """The fixed texts of the bench's own checks reach the line; planted content does not."""
    a, la = menu_source("a", menus_file())
    m = bench.load_manifest(write_manifest(tmp_path, [a], la))
    project = tmp_path / "QxFolderH"
    write_highlights(project)
    write_events(project, [], sources=2)
    doc = json.loads((project / "events.json").read_text(encoding="utf-8"))
    doc["sources"] = ["QxContentH", "QxContentH2"]
    (project / "events.json").write_text(json.dumps(doc), encoding="utf-8")
    out = bench.score_source(m.sources[0], project, 1, 7, 0.5)
    assert out["errors"][0] == (
        "menus: events.json not readable (it must list one source for menu labels)"
    )
    assert "QxContentH" not in json.dumps(out) and "QxFolderH" not in json.dumps(out)


def test_no_player_name_reaches_the_results_or_report_and_kills_never_gate(
    tmp_path, capsys, caplog
):
    """Tags, killer, victim, label and description never leave events.json; a baseline without
    kills compares with one that has them and passes."""
    caplog.set_level(logging.DEBUG)
    marks = [{"t": "1:00", "replay": False, "note": NOTE}, {"t": 70, "replay": True}]
    src, labels = kill_source("a", kills_file(VIDEO, marks), input=f"footage/{VIDEO}")
    m = bench.load_manifest(write_manifest(tmp_path, [src], labels))
    project = tmp_path / "p" / "a"
    write_highlights(project)
    write_kill_events(project, [ocr_event(60, player_kill=True), ocr_event(70, replay=True)])
    entry_b = bench.source_entry(m.sources[0]) | bench.score_source(
        m.sources[0], project, 1, 7, 0.5
    )
    assert entry_b["kills"]["labels"]["credit_recall"] == 1 and entry_b["errors"] == []
    entry_a = {k: v for k, v in entry_b.items() if k not in ("kills", "kills_sha256")}
    a, b = run_result("A", [entry_a]), run_result("B", [entry_b])
    old, same = (bench.compare_results(x, b, bench.GateRules()) for x in (a, b))
    assert old["gate"]["verdict"] == same["gate"]["verdict"] == "pass"
    assert old["refusals"] == old["warnings"] == []
    report = bench.render_report([a, b], [old, same])
    assert "## B: kill credit (tune)" in report and "| a | yes | 1 | 1 | 1 | 0 | 1 |" in report
    assert "Kill credit (sources with kills in both" in report
    c = bench.compare_results(
        b, run_result("C", [entry_b | {"kills_sha256": "0" * 64}]), bench.GateRules()
    )
    assert c["refusals"] == [] and c["gate"]["verdict"] == "pass"
    assert "kill labels not compared (another kill file or tolerance): a" in c["warnings"]
    assert "Kill labels not compared" in bench.render_report([b, b], [c])
    for name, r in (("a.json", a), ("b.json", b)):
        (tmp_path / name).write_text(json.dumps(r), encoding="utf-8")
    files = [str(tmp_path / "a.json"), str(tmp_path / "b.json")]
    assert bench.main(["--compare", *files]) == bench.main(["--compare", *files[::-1]]) == 0
    captured = capsys.readouterr()
    seen = json.dumps([b, old, same, c]) + report + captured.out + captured.err + caplog.text
    assert [s for s in (TAG, KILLER, VICTIM, LABEL, DESC, NOTE) if s in seen] == []


def test_kill_file_errors(tmp_path):
    """A kill file with a bad time, a kill outside ``covered``, a bad note, of another video,
    for a folder or with a wrong hash is refused."""
    for i, (data, over, message) in enumerate(
        [
            (kills_file(kills=[{"t": "1:75"}]), {}, "mm:ss"),
            (kills_file(kills=[{"t": 9, "replya": True}]), {}, "kills 1: unknown key 'replya'"),
            (kills_file(killers=[]), {}, "unknown key 'killers'"),
            (kills_file(kills=[{"t": 9}, {"t": 301}]), {}, "kills 2: t 301 is outside every"),
            (kills_file(kills=[{"t": 9, "note": 3}]), {}, "'note' must be text of one line"),
            (kills_file(kills=[{"t": 9, "note": "a\nb"}]), {}, "'note' must be text of one line"),
            (kills_file("b.mp4"), {}, "not the source's file 'a.mp4'"),
            (kills_file("folder"), {"input": "footage/folder"}, "input of one file, not a folder"),
            (kills_file(), {"kills_sha256": "00"}, "the kills file's sha256 is "),
        ]
    ):
        src, labels = kill_source("a", data)
        path = write_manifest(tmp_path / str(i), [src | over], labels)
        if "input" in over:
            (path.parent / over["input"]).unlink()
            (path.parent / over["input"]).mkdir()
        with pytest.raises(bench.ManifestError, match=message):
            bench.load_manifest(path)


# -- labels from the user's edits (ui_labels, #1077) --------------------------------------------

CLIP_B = "clip-b.mp4"
HELD = "QxHeld9"  # a holdout id: never named without --holdout


def ui_row(label: str, video: str, start: float, end: float) -> dict:
    """A row as ``cutpoint ui`` writes it (``why``, ``rank`` and the like are never read)."""
    return {"label": label, "video": video, "start": start, "end": end, "candidate": "h001",
            "rank": 1, "score": 90.0, "labelled_by": "ui", "exported_at": "2026-12-01T10:00:00",
            "cutpoint_version": "0.9.0"}  # fmt: skip


def ui_file(rows: list[dict], **top) -> dict:
    return {"schema": 1, "labelled_by": "ui", "exported_at": "2026-12-01T10:00:00",
            "cutpoint_version": "0.9.0", **top, "rows": rows, "pairs": []}  # fmt: skip


def ui_source(sid: str, video: str, **over) -> dict:
    return source(sid, input=f"footage/{video}", ui_labels="ui.json", **over)


def test_ui_labels_give_each_source_the_rows_of_its_own_video(tmp_path):
    """A two-video file gives each source only its own rows, by name in any case; a one-video
    file gives exactly its top-level keep and skip."""
    rows = [ui_row("keep", "CLIP-A.MP4", 10, 20), ui_row("skip", "CLIP-A.MP4", 30, 40),
            ui_row("keep", CLIP_B, 50, 60), ui_row("skip", CLIP_B, 70, 80)]  # fmt: skip
    m = bench.load_manifest(
        write_manifest(
            tmp_path / "two",
            [ui_source("a", VIDEO), ui_source("b", CLIP_B)],
            {"ui.json": ui_file(rows)},
        )
    )
    a, b = (s.ui_labels for s in m.sources)
    assert (a["keep"], a["skip"], a["duration"]) == ([(10.0, 20.0)], [(30.0, 40.0)], None)
    assert (b["keep"], b["skip"]) == ([(50.0, 60.0)], [(70.0, 80.0)])
    assert m.sources[0].labels is None  # hand labels stay apart
    one = [
        ui_row("keep", VIDEO, 300, 310),
        ui_row("keep", VIDEO, 10, 20),
        ui_row("skip", VIDEO, 30, 40),
    ]
    top = {"video": VIDEO, "duration": 1000.0, "keep": [[300, 310], [10, 20]], "skip": [[30, 40]]}
    m = bench.load_manifest(
        write_manifest(tmp_path / "one", [ui_source("a", VIDEO)], {"ui.json": ui_file(one, **top)})
    )
    got = m.sources[0].ui_labels
    assert [list(r) for r in got["keep"]] == top["keep"]
    assert [list(r) for r in got["skip"]] == top["skip"] and got["duration"] == 1000.0


def test_holdout_ui_labels_are_not_scored_or_named_and_other_rows_keep_the_hash(tmp_path, fake_run):
    """Without --holdout a holdout source's labels from edits leave no trace; a re-export that
    changes only another video's rows keeps a source's ui_labels_sha256."""
    rows = [ui_row("keep", VIDEO, 0, 10), ui_row("skip", VIDEO, 500, 510),
            ui_row("keep", CLIP_B, 0, 10)]  # fmt: skip
    sources = [ui_source("a", VIDEO), ui_source(HELD, CLIP_B, holdout=True)]
    manifest = write_manifest(tmp_path, sources, {"ui.json": ui_file(rows)})
    before = {s.id: s.ui_labels_sha256 for s in bench.load_manifest(manifest).sources}
    assert bench.main([str(manifest), *ARGV, "--runs", "10"]) == 0
    (res,) = results_files(manifest).values()
    report = next((manifest.parent / "results").glob("*-report.md")).read_text()
    assert res["sources"][0]["ranking_ui"]["metrics"]["keep_top10"]["value"] == 1
    assert "holdout" not in res["summary"] and "ranking_ui" in res["summary"]["tune"]
    assert "ranking on labels from your edits" in report
    assert HELD not in json.dumps(res) + report
    changed = [*rows[:2], ui_row("keep", CLIP_B, 20, 30)]
    (manifest.parent / "ui.json").write_text(
        json.dumps(ui_file(changed, exported_at="2026-12-02T09:00:00")), encoding="utf-8"
    )
    after = {s.id: s.ui_labels_sha256 for s in bench.load_manifest(manifest).sources}
    assert after["a"] == before["a"] and after[HELD] != before[HELD]


@pytest.mark.parametrize(
    ("sources", "data", "message"),
    [
        (
            [ui_source("a", VIDEO), ui_source("b", "CLIP-A.mp4")],
            ui_file([ui_row("keep", VIDEO, 0, 10)]),
            "rows of its input are another source's too",
        ),
        ([ui_source("a", "clip-c.mp4")], None, "no row of the input's file 'clip-c.mp4'"),
        ([ui_source("a", "folder")], None, "input of one file, not a folder"),
        (
            [source("a", input=f"footage/{VIDEO}", labels="ui.json")],
            None,
            "give it as 'ui_labels'",
        ),
        (
            [ui_source("a", VIDEO)],
            {**ui_file([]), "labelled_by": "owner"},
            "not a file of cutpoint",
        ),
        (
            [ui_source("a", VIDEO)],
            ui_file([ui_row("keep", VIDEO, 0, 10), ui_row("skip", "Clip-A.MP4", 20, 30)]),
            "more than one video named like the input",
        ),
        (
            [ui_source("a", VIDEO)],
            ui_file([ui_row("keep", "QxOtherV.mp4", 0, 1), ui_row("maybe", VIDEO, 0, 10)]),
            "row 2: 'label' must be keep or skip",
        ),
        (
            [ui_source("a", VIDEO)],
            ui_file([ui_row("keep", VIDEO, 0, 10), ui_row("skip", VIDEO, 10, 10)]),
            "row 2: needs 'start' and 'end'",
        ),
    ],
)
def test_ui_labels_refusals(tmp_path, sources, data, message):
    """A manifest is refused for rows two sources would read, a source without rows, a folder
    input, a ui file as hand labels, another file as ui labels and a bad row (named by number)."""
    data = data or ui_file([ui_row("keep", VIDEO, 0, 10), ui_row("keep", "QxOtherV.mp4", 0, 1)])
    path = write_manifest(tmp_path, sources, {"ui.json": data})
    if sources[0]["input"].endswith("folder"):
        (path.parent / sources[0]["input"]).unlink()
        (path.parent / sources[0]["input"]).mkdir()
    with pytest.raises(bench.ManifestError, match=message) as err:
        bench.load_manifest(path)
    assert "QxOtherV" not in str(err.value) and "maybe" not in str(err.value)


def ui_entry(sid: str, keep30: float, digest: str = "u1", **over) -> dict:
    """:func:`entry` with a ranking on labels from edits of ``keep30`` and group hash ``digest``."""
    e = entry(sid, **over)
    ui = json.loads(json.dumps(e["ranking"]))
    ui["metrics"]["keep_30"]["value"] = keep30
    return e | {"ranking_ui": ui, "ui_labels_sha256": digest}


def test_ui_labels_never_gate_and_a_changed_group_leaves_only_their_delta(tmp_path):
    """A collapse on labels from edits passes the gate; another group of a source drops only
    its ranking_ui from the comparison, with a warning, and older results compare both ways."""
    a = run_result("A", [ui_entry(f"g{i}", 8) for i in range(5)] + BASE[5:])
    b = run_result("B", [ui_entry(f"g{i}", 0) for i in range(5)] + BASE[5:])
    cmp = bench.compare_results(a, b, bench.GateRules())
    assert cmp["gate"]["verdict"] == "pass" and cmp["warnings"] == cmp["refusals"] == []
    ui = cmp["tune"]["ranking_ui"]
    assert [ui[r][bench.ALL]["metrics"]["keep_30"]["value"] for r in "ab"] == [40, 0]
    assert "40 -> 0 (-40)" in "\n".join(bench.compare_lines(cmp))
    c = run_result("C", [ui_entry("g0", 0, "u2"), *b["sources"][1:]])
    cmp = bench.compare_results(a, c, bench.GateRules())
    assert cmp["gate"]["verdict"] == "pass" and cmp["refusals"] == []
    why = "other keeps and skips, or in one run only"
    assert cmp["warnings"] == [f"labels from your edits not compared ({why}): g0"]
    assert cmp["tune"]["ranking_ui"]["b"][bench.ALL]["videos"] == 4
    assert cmp["tune"]["detection"]["b"][bench.ALL]["sources"] == 7  # g0 still compared
    assert cmp["tune"]["ranking"]["b"][bench.ALL]["videos"] == 7
    old = run_result("O", BASE)
    for x, y in ((old, b), (b, old)):
        assert bench.compare_results(x, y, bench.GateRules())["gate"]["verdict"] == "pass"


def test_ui_labels_of_a_linked_input_are_its_targets_rows(tmp_path):
    """cutpoint ui names a symlinked input's target, which may have another name: its rows are
    read and scored; rows of both names are two videos, refused."""
    target = tmp_path / "store" / VIDEO
    target.parent.mkdir()
    target.write_bytes(b"x")
    rows = [ui_row("keep", "CLIP-A.mp4", 0, 10), ui_row("skip", "CLIP-A.mp4", 500, 510)]
    path = write_manifest(tmp_path, [ui_source("a", "link.mp4")], {"ui.json": ui_file(rows)})
    (path.parent / "footage" / "link.mp4").unlink()
    link_file(path.parent / "footage" / "link.mp4", target)
    (src,) = bench.load_manifest(path).sources
    assert (src.ui_labels["keep"], src.ui_labels["skip"]) == ([(0.0, 10.0)], [(500.0, 510.0)])
    write_highlights(tmp_path / "p")
    assert bench.score_source(src, tmp_path / "p", 10, 7, 0.5)["ranking_ui"] is not None
    both = [*rows, ui_row("keep", "link.mp4", 0, 10)]
    (path.parent / "ui.json").write_text(json.dumps(ui_file(both)), encoding="utf-8")
    with pytest.raises(bench.ManifestError, match="more than one video named like the input"):
        bench.load_manifest(path)


@pytest.mark.parametrize(
    ("highlights", "line"),
    [
        (True, "ranking_ui: the labels say 50.0 s but the project's source is 1000.0 s "
               "(labels for another file?)"),
        (False, "ranking_ui: could not be scored (FileNotFoundError, errno 2)"),
    ],
)  # fmt: skip
def test_a_ranking_ui_problem_line_names_no_path_or_video(tmp_path, highlights, line):
    """A duration that is not the project's gives moment_eval's fixed text, any other error its
    type: neither holds the project's path or the video's name."""
    project = tmp_path / "QxFolderH"
    project.mkdir()
    if highlights:
        write_highlights(project)  # 1000 s
    labels = {"video": VIDEO, "duration": 50.0, "keep": [(0.0, 10.0)], "skip": [],
              "reference": [], "holdout": False, "note": ""}  # fmt: skip
    src = bench.Source("a", tmp_path / VIDEO, "gameplay", "gameplay-kills", False, ui_labels=labels)
    out = bench.score_source(src, project, 10, 7, 0.5)
    assert out["ranking_ui"] is None
    (got,) = [e for e in out["errors"] if e.startswith("ranking_ui:")]
    assert got == line and "QxFolderH" not in got and VIDEO not in got


def test_a_holdout_source_with_other_ui_labels_is_named_only_with_holdout():
    """Another hash of a holdout source's labels from edits is named only in the holdout delta,
    and only with --holdout."""
    held = ui_entry(HELD, 8, holdout=True)
    a = run_result("A", [ui_entry("g0", 8), held], holdout=True)
    b = run_result("B", [ui_entry("g0", 8), held | {"ui_labels_sha256": "u2"}], holdout=True)
    cmp = bench.compare_results(a, b, bench.GateRules())
    assert HELD not in json.dumps(cmp) + "\n".join(bench.compare_lines(cmp))
    cmp = bench.compare_results(a, b, bench.GateRules(), holdout=True)
    assert cmp["holdout"]["ranking_ui"]["relabelled"] == [HELD]
    assert cmp["tune"]["ranking_ui"]["relabelled"] == [] and HELD not in str(cmp["warnings"])


def test_ui_labels_written_by_cutpoint_ui_give_each_source_its_rows(tmp_path):
    """The package's writer and this reader agree: trimmed pieces, removed and rejected skips
    and a range of the user's own, per video."""
    from cutpoint.segments import moment_id  # noqa: PLC0415
    from cutpoint.ui.labels import document  # noqa: PLC0415

    a, b = f"D:\\Videos\\{VIDEO}", f"/videos/{CLIP_B}"
    cands = [{"id": f"h{i}", "source": src, "start": t, "end": t + 10, "score": 90.0 - i}
             for i, (src, t) in enumerate([(a, 0), (a, 100), (a, 200), (b, 0), (b, 300)])]  # fmt: skip

    def seg(c, **over):
        return {"id": moment_id(c["source"], c["start"], c["end"]), "source": c["source"],
                "start": c["start"], "end": c["end"], **over}  # fmt: skip

    piece = seg(cands[2]) | {"id": "p1", "start": 202.0, "end": 207.0}
    piece["piece_of"] = seg(cands[2])["id"]
    own = {"id": "mine", "source": b, "start": 400.0, "end": 420.0}
    state = {"removed": [seg(cands[1])["id"]], "rejected": [seg(cands[4])["id"]]}
    doc = document([seg(cands[0]), piece, seg(cands[3]), own], {"candidates": cands}, state,
                   exported_at="2026-12-29T10:00:00")  # fmt: skip
    assert any(r["candidate"] is None for r in doc["rows"])  # the user's own range
    sources = [ui_source("a", VIDEO), ui_source("b", CLIP_B)]
    got = bench.load_manifest(write_manifest(tmp_path, sources, {"ui.json": doc})).sources
    assert (got[0].ui_labels["keep"], got[0].ui_labels["skip"]) == (
        [(0.0, 10.0), (202.0, 207.0)],
        [(100.0, 110.0)],
    )
    assert (got[1].ui_labels["keep"], got[1].ui_labels["skip"]) == (
        [(0.0, 10.0), (400.0, 420.0)],
        [(300.0, 310.0)],
    )


def test_git_state_looks_at_scripts_too():
    assert "scripts" in bench.GIT_STATE_PATHS and "src" in bench.GIT_STATE_PATHS


def test_git_state_hashes_scripts_and_src(monkeypatch):
    calls = []
    out = {"rev-parse": "abc", "status": " M scripts/x.py", "diff": "d", "ls-files": ""}

    def fake(*args):
        calls.append(args)
        return out[args[0]]

    monkeypatch.setattr(bench, "_git", fake)
    state = bench.git_state()
    assert state.startswith("abc+dirty.")
    for cmd in ("status", "diff", "ls-files"):
        (args,) = [c for c in calls if c[0] == cmd]
        assert "scripts" in args and "src" in args
    calls.clear()
    bench.git_state(bench.STAMP_GIT_PATHS)
    assert all("scripts" not in c for c in calls)


def test_reuse_stamp_ignores_scripts_but_the_identity_records_them(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(
        bench,
        "git_state",
        lambda paths=bench.GIT_STATE_PATHS: seen.append(paths) or "x".join(paths),
    )
    ident = bench.identify(bench.Variant(name="v", args=[], cutpoint=None), {})
    assert ident["git"] == "srcxscripts" and ident["git_src"] == "src"
    src = bench.Source("a", tmp_path / "a.mp4", "gameplay", "gameplay-kills", False)
    (tmp_path / "a.mp4").write_bytes(b"x")
    stamp = bench.job_stamp(ident, bench.Variant(name="v", args=[], cutpoint=None), src, tmp_path)
    assert stamp["git"] == "src"


def test_results_of_an_older_schema_are_refused_by_the_gate():
    old = {**run_result("A", BASE), "schema": 1}
    cmp = bench.compare_results(old, run_result("B", BASE), bench.GateRules())
    assert cmp["gate"]["verdict"] == "refused"
    assert any("schema differs" in r for r in cmp["refusals"])


# -- reuse of the baseline's transcript and dialogue caches (#1084) -----------------------------


def reuse_manifest(tmp_path, reuse=("transcript", "dialogue"), args=()):
    return write_manifest(
        tmp_path,
        [source("a")],
        variants=[
            {"name": "base"},
            {"name": "branch", "cache": "cache-b", "reuse": list(reuse), "args": list(args)},
        ],
    )


def baseline_cache_files(manifest, names):
    """Write ``names`` into the baseline's per-source cache folder of source ``a``."""
    root = manifest.parent
    src = bench.Source("a", root / "footage" / "a.mp4", "gameplay", "gameplay-kills", False)
    (folder,) = bench._cache_folders(src, root / "cache")
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        (folder / n).write_text(n)
    return folder


def branch_folder(manifest):
    root = manifest.parent
    src = bench.Source("a", root / "footage" / "a.mp4", "gameplay", "gameplay-kills", False)
    return bench._cache_folders(src, root / "cache-b")[0]


ARGV = ["--sample-interval", "0"]


def test_reuse_copies_the_transcript_and_dialogue_files_into_the_variants_cache(tmp_path, fake_run):
    manifest = reuse_manifest(tmp_path)
    folder = baseline_cache_files(
        manifest,
        ["transcript-medium.json", "fallback-transcript-small.json", "dialogue-k1.json",
         "loudness.json"],
    )  # fmt: skip
    assert bench.main([str(manifest), *ARGV]) == 0
    mine = branch_folder(manifest)
    assert sorted(p.name for p in mine.iterdir()) == [
        "dialogue-k1.json", "fallback-transcript-small.json", "transcript-medium.json",
    ]  # fmt: skip
    assert (mine / "transcript-medium.json").read_text() == "transcript-medium.json"
    assert (folder / "transcript-medium.json").exists()  # a copy: the baseline keeps its own
    stamp = json.loads((manifest.parent / "runs/branch/a.stamp.json").read_text())
    assert sorted(stamp["reuse"]) == sorted(f"{folder.name}/{p.name}" for p in mine.iterdir())
    assert not (manifest.parent / "runs/base/a.stamp.json").read_text().count('"reuse"')


def test_reuse_of_one_kind_copies_only_that_kind(tmp_path, fake_run):
    manifest = reuse_manifest(tmp_path, reuse=["dialogue"])
    baseline_cache_files(manifest, ["transcript-medium.json", "dialogue-k1.json"])
    assert bench.main([str(manifest), *ARGV]) == 0
    assert [p.name for p in branch_folder(manifest).iterdir()] == ["dialogue-k1.json"]


def test_reuse_warns_when_a_transcription_option_differs(tmp_path, fake_run, caplog):
    manifest = reuse_manifest(tmp_path, args=["--model", "small"])
    baseline_cache_files(manifest, ["transcript-medium.json"])
    with caplog.at_level("WARNING"):
        assert bench.main([str(manifest), *ARGV]) == 0
    warned = [r.getMessage() for r in caplog.records if "--model small" in r.getMessage()]
    assert warned and "baseline's transcript is reused" in warned[0]
    assert len(fake_run.analyzed()) == 2  # it ran anyway


def test_reuse_does_not_warn_when_the_options_match(tmp_path):
    base = bench.Variant("base", ["--model=small"])
    same = bench.Variant("v", ["--model", "small"], reuse=["transcript"])
    other = bench.Variant("w", ["--language", "de"], reuse=["transcript"])
    assert bench.reuse_warnings(same, base) == []
    assert any("--language de" in w for w in bench.reuse_warnings(other, base))
    dialogue_only = bench.Variant("d", ["--model", "tiny"], reuse=["dialogue"])
    assert bench.reuse_warnings(dialogue_only, base) == []


def test_a_changed_baseline_file_runs_the_variant_again(tmp_path, fake_run):
    manifest = reuse_manifest(tmp_path)
    folder = baseline_cache_files(manifest, ["transcript-medium.json"])
    argv = [str(manifest), *ARGV]
    assert bench.main(argv) == 0
    assert len(fake_run.calls) == 2
    assert bench.main(argv) == 0
    assert len(fake_run.calls) == 2  # same hashes: reused
    (folder / "transcript-medium.json").write_text("a new transcript")
    assert bench.main(argv) == 0
    assert fake_run.analyzed() == ["a", "a", "a"]  # base reused, the branch again
    assert len(fake_run.calls) == 3


def test_reuse_without_baseline_files_fails_the_source_clearly(tmp_path, fake_run):
    manifest = reuse_manifest(tmp_path)
    assert bench.main([str(manifest), *ARGV]) == 3  # the lost source fails the gate
    assert len(fake_run.calls) == 1  # the baseline's; the branch never started
    res = {r["variant"]["name"]: r for r in results_files(manifest).values()}
    run = res["branch"]["sources"][0]
    assert run["run"]["status"] == "failed"
    assert run["run"]["error"]["code"] == "reuse_missing"
    assert "baseline's cache" in run["errors"][0]
    seen = json.dumps([run["run"]["error"], run["errors"]])  # the rest names the bench's own paths
    assert str(tmp_path) not in seen and "stamp" not in seen
    assert run["run"]["error"]["message"] == bench.reuse_missing_text(
        bench.Variant("branch", reuse=["transcript", "dialogue"])
    )


def test_a_seeding_error_is_its_type_and_errno_only(tmp_path, fake_run, monkeypatch):
    """An OSError while seeding the cache gives its type and errno, not its text."""

    def refuse(*args, **kw):
        raise PermissionError(13, "QxPlantedH")

    monkeypatch.setattr(bench, "seed_cache", refuse)
    manifest = reuse_manifest(tmp_path)
    bench.main([str(manifest), *ARGV])
    res = {r["variant"]["name"]: r for r in results_files(manifest).values()}
    run = res["branch"]["sources"][0]
    msg = "could not seed the cache (PermissionError, errno 13)"
    assert run["run"]["error"] == {"code": "reuse_missing", "message": msg}
    assert run["errors"] == [f"analyze failed: {msg}"]
    assert "QxPlantedH" not in json.dumps(res)


def test_reuse_is_validated():
    with pytest.raises(ValueError, match="reuse must be a list of transcript, dialogue"):
        bench.parse_variant({"name": "v", "reuse": ["audio"]}, "variant 1")
    with pytest.raises(ValueError, match="reuse must be a list"):
        bench.parse_variant({"name": "v", "reuse": "transcript"}, "variant 1")
    assert bench.parse_variant({"name": "v", "reuse": ["dialogue", "dialogue"]}, "v").reuse == [
        "dialogue"
    ]
    with pytest.raises(ValueError, match="baseline"):
        bench.check_variants([bench.Variant("base", reuse=["transcript"])])


def test_reuse_with_a_shared_cache_is_a_noop_with_a_warning(tmp_path, fake_run, caplog):
    manifest = write_manifest(
        tmp_path,
        [source("a")],
        variants=[{"name": "base"}, {"name": "b2", "reuse": ["transcript"]}],
    )
    with caplog.at_level("WARNING"):
        assert bench.main([str(manifest), *ARGV]) == 0
    assert any("reuse has no effect" in r.getMessage() for r in caplog.records)
    assert len(fake_run.calls) == 2


def folder_source(tmp_path):
    root = tmp_path / "set"
    (root / "sub").mkdir(parents=True)
    (root / "a.mp4").write_bytes(b"aa")
    (root / "sub" / "b.mp4").write_bytes(b"bbb")
    return bench.Source("set", root, "gameplay", "gameplay-kills", False)


def test_reuse_seeds_every_video_of_a_folder_source_and_follows_recursive(tmp_path):
    src = folder_source(tmp_path)
    base, mine = tmp_path / "cache", tmp_path / "cache-b"
    for recursive in (False, True):
        for folder in bench._cache_folders(src, base, recursive):
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "transcript-medium.json").write_text(folder.name)
    flat = bench.Variant("v", reuse=["transcript"])
    deep = bench.Variant("v", ["--recursive"], reuse=["transcript"])
    assert len(bench.seed_cache(flat, src, base, mine)) == 1
    seeded = bench.seed_cache(deep, src, base, mine)
    assert len(seeded) == 2
    names = {k.split("/")[0] for k in seeded}
    assert names == {f.name for f in bench._cache_folders(src, mine, True)}
    for folder in bench._cache_folders(src, mine, True):
        assert (folder / "transcript-medium.json").read_text() == folder.name


def test_reuse_error_for_a_wiped_baseline_cache_says_how_to_run_it_again(tmp_path):
    src = folder_source(tmp_path)
    stamp = tmp_path / "runs" / "base" / "set.stamp.json"
    with pytest.raises(ValueError) as err:
        bench.seed_cache(
            bench.Variant("v", reuse=["transcript", "dialogue"]),
            src,
            tmp_path / "cache",
            tmp_path / "cache-b",
            stamp,
        )
    msg = str(err.value)
    assert "its run failed, or its cache was cleared after it ran" in msg
    assert "--rerun" in msg and str(stamp) in msg and "transcript or dialogue" in msg
    assert "did its run fail" not in msg


def test_reuse_from_a_source_without_audio_seeds_nothing_and_is_not_an_error(
    tmp_path, monkeypatch, caplog
):
    src = folder_source(tmp_path)
    base, mine = tmp_path / "cache", tmp_path / "cache-b"
    variant = bench.Variant("v", reuse=["transcript"])
    monkeypatch.setattr(bench, "probe", lambda p: SimpleNamespace(audio_streams=0))
    with pytest.raises(ValueError, match="cache was cleared"):
        bench.seed_cache(variant, src, base, mine)
    for folder in bench._cache_folders(src, base):
        folder.mkdir(parents=True)
    with caplog.at_level("INFO", logger=bench.logger.name):
        assert bench.seed_cache(variant, src, base, mine) == {}
    assert [r.getMessage() for r in caplog.records if "no audio" in r.getMessage()] == [
        f"v / {src.id}: no audio, nothing to reuse from the baseline's cache; it runs without reuse"
    ]
    monkeypatch.setattr(bench, "probe", lambda p: SimpleNamespace(audio_streams=1))
    with pytest.raises(ValueError, match="cache was cleared"):
        bench.seed_cache(variant, src, base, mine)


@pytest.mark.parametrize("bad", [[["transcript"]], [{"a": 1}], [None], [3]])
def test_reuse_entries_that_are_not_strings_are_a_value_error(bad):
    with pytest.raises(ValueError, match="reuse must be a list of"):
        bench.parse_variant({"name": "v", "reuse": bad}, "variant 1")


# -- paired A-vs-B test ------------------------------------------------------------------------


def paired_entry(sid, auc, category="gameplay", keep=5, skip=5, keep30=3, length=20.0):
    """A ranked source with the fields of the paired test (``entry`` has none, as old files)."""
    s = entry(sid, keep30=keep30)
    s["category"] = category
    s["ranking"]["labels"] = {"keep": keep, "skip": skip, "reference": 0}
    s["ranking"]["auc_keep_skip"] = auc
    s["ranking"]["candidate_mean_s"] = length
    return s


def paired_compare(d, rules=None, categories=None, **over):
    """A against B where source i's AUC goes from 0.6 to 0.6 + d[i]."""
    cats = categories or ["gameplay"] * len(d)
    a = [paired_entry(f"v{i}", 0.6, c, **over) for i, c in enumerate(cats)]
    b = [
        paired_entry(f"v{i}", 0.6 + x, c, **over)
        for i, (x, c) in enumerate(zip(d, cats, strict=True))
    ]
    return bench.compare_results(run_result("A", a), run_result("B", b), rules or bench.GateRules())


def paired_fails(cmp):
    return [f for f in cmp["gate"]["failures"] if f.startswith("paired test")]


CLEAN = [0.05, 0.06, 0.07, 0.05, 0.06, 0.07]  # mean 0.06, all positive: exact p = 2/64
CLAIM = bench.GateRules(claim_gain=True)


def test_paired_section_prints_auc_interval_p_and_secondary_lines():
    cmp = paired_compare(CLEAN, length=21.5)
    paired = cmp["paired"]
    assert paired["status"] == "ok" and paired["graded"] == 60
    assert paired["p"] == 0.03125
    assert paired["auc"]["mean"] == pytest.approx(0.06)
    text = "\n".join(bench.compare_lines(cmp))
    assert (
        "- Paired (n=6 videos, 60 graded): mean delta AUC +0.060 [+0.053, +0.067], p=0.031" in text
    )
    assert "delta keep_30 share (hits / keeps): +0.00 [+0.00, +0.00]" in text
    assert "per category (mean delta AUC, videos): gameplay +0.060 (6)" in text
    assert "mean candidate length: A 21.5 s, B 21.5 s" in text
    assert "no-harm: pass" in text
    assert cmp["gate"] == {"verdict": "pass", "failures": []}


@pytest.mark.parametrize(
    ("d", "low"),
    [
        ([-0.1] * 32, "-0.100"),  # a clear regression
        ([0.2, -0.2] * 16, "-0.075"),  # a mean of 0 with an interval too wide
    ],
)
def test_no_harm_fails_from_32_videos(d, low):
    """Non-inferiority: from 32 videos, B must show it is not worse by more than 0.03; an
    interval too wide to rule that out fails as well as a clear regression."""
    cmp = paired_compare(d)
    assert cmp["gate"]["verdict"] == "fail"
    assert len(paired_fails(cmp)) == 1 and "non-inferiority" in paired_fails(cmp)[0]
    text = "\n".join(bench.compare_lines(cmp))
    assert f"- no-harm: FAIL, the interval's low end {low} is below -0.03" in text
    assert "an interval too wide to rule out harm fails" in text


@pytest.mark.parametrize(
    "d", [[-0.1] * 10, [0.2, -0.2] * 5, [-0.1] * 15, [0.2, -0.2] * 7 + [0.0], [-0.1] * 31]
)
def test_no_harm_only_warns_below_32_videos(d):
    """Below 32 videos a change with no real effect often cannot show no harm, so the rule
    warns and the other gate rules decide; the flag moves the boundary."""
    cmp = paired_compare(d)
    assert cmp["gate"] == {"verdict": "pass", "failures": []}
    text = "\n".join(bench.compare_lines(cmp))
    assert "- WARNING: no harm not shown (lower end -0." in text
    assert "a warning while fewer than 32 videos are graded" in text
    n = len(d)
    at_n = paired_compare(d, bench.GateRules(paired_block_videos=n))
    assert at_n["gate"]["verdict"] == "fail" and paired_fails(at_n)
    above = bench.GateRules(paired_block_videos=n + 1)
    assert paired_compare(d, above)["gate"]["verdict"] == "pass"


def test_a_warning_does_not_change_the_exit_code(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(run_result("A", [paired_entry(f"v{i}", 0.6) for i in range(10)])))
    b.write_text(json.dumps(run_result("B", [paired_entry(f"v{i}", 0.5) for i in range(10)])))
    assert bench.main(["--compare", str(a), str(b)]) == 0
    assert "WARNING: no harm not shown" in capsys.readouterr().out
    assert bench.main(["--compare", str(a), str(b), "--gate-paired-block-videos", "10"]) == 3


def test_a_claimed_gain_is_judged_in_full_below_32_videos():
    """10 videos: the claim still needs the gain, the p and no worse category of 3 or more."""
    good = paired_compare([0.05, 0.06, 0.07, 0.06, 0.06] * 2, CLAIM)
    assert good["gate"] == {"verdict": "pass", "failures": []}
    noisy = paired_compare([0.25, -0.13] * 5, CLAIM)  # mean 0.06, p 0.43, low end -0.054
    assert noisy["gate"]["verdict"] == "fail"
    assert len(paired_fails(noisy)) == 1 and "p=0.434 is not below 0.05" in paired_fails(noisy)[0]
    assert "WARNING: no harm not shown" in "\n".join(bench.compare_lines(noisy))
    small = paired_compare([0.03, 0.04, 0.05, 0.04, 0.04] * 2, CLAIM)
    assert "mean delta AUC +0.040 is below 0.05" in paired_fails(small)[0]
    one = paired_compare([0.08] * 9 + [-0.05], CLAIM, ["gameplay"] * 9 + ["talk"])
    assert one["gate"] == {"verdict": "pass", "failures": []}  # one talk video: too few
    assert "talk -0.050 (1, too few to judge)" in "\n".join(bench.compare_lines(one))
    three = paired_compare([0.12] * 7 + [-0.05] * 3, CLAIM, ["gameplay"] * 7 + ["talk"] * 3)
    assert three["paired"]["p"] < 0.05 and three["paired"]["auc"]["mean"] >= 0.05
    assert len(paired_fails(three)) == 1
    assert "talk mean delta AUC -0.050" in paired_fails(three)[0]
    loose = bench.GateRules(claim_gain=True, paired_category_videos=4)
    assert (
        paired_compare([0.12] * 7 + [-0.05] * 3, loose, ["gameplay"] * 7 + ["talk"] * 3)["gate"][
            "verdict"
        ]
        == "pass"
    )


@pytest.mark.parametrize(
    ("d", "cats", "failure"),
    [
        (CLEAN, None, None),  # mean 0.06, p 0.03125
        ([0.12, 0.10, 0.09, 0.08, 0.0, -0.03], None, "p=0.125 is not below 0.05"),
        ([0.03, 0.04, 0.05, 0.03, 0.04, 0.05], None, "mean delta AUC +0.040 is below 0.05"),
    ],
)
def test_a_claimed_gain_needs_the_gain_the_p_and_no_worse_category(d, cats, failure):
    cmp = paired_compare(d, CLAIM, cats)
    if failure is None:
        assert cmp["gate"] == {"verdict": "pass", "failures": []}
        assert "claimed gain (--claim-gain): shown" in "\n".join(bench.compare_lines(cmp))
    else:
        assert len(paired_fails(cmp)) == 1 and failure in paired_fails(cmp)[0]
        # the same numbers without the claim: no-harm alone, which they pass
        assert paired_compare(d, None, cats)["gate"]["verdict"] == "pass"


def test_a_worse_category_without_the_claim_is_a_warning_only():
    cmp = paired_compare([0.12] * 7 + [-0.05] * 3, None, ["gameplay"] * 7 + ["talk"] * 3)
    assert cmp["gate"]["verdict"] == "pass"
    assert "WARNING: talk below -0.03 on average" in "\n".join(bench.compare_lines(cmp))


def test_five_qualifying_videos_are_not_enough_labels_to_judge():
    """5 videos with 3 keeps and 3 skips, a sixth with 2 skips: advisory without the claim,
    a FAIL with it."""
    a = [paired_entry(f"v{i}", 0.6, skip=3 if i < 5 else 2) for i in range(6)]
    b = [paired_entry(f"v{i}", 0.7, skip=3 if i < 5 else 2) for i in range(6)]
    ra, rb = run_result("A", a), run_result("B", b)
    cmp = bench.compare_results(ra, rb, bench.GateRules())
    assert cmp["paired"]["status"] == "not_enough" and len(cmp["paired"]["videos"]) == 5
    assert cmp["gate"]["verdict"] == "pass"
    text = "\n".join(bench.compare_lines(cmp))
    assert (
        "not enough labels to judge: 5 videos with at least 3 keeps and 3 "
        "skips (6 are needed) (advisory: the other gate rules decide)"
    ) in text
    claimed = bench.compare_results(ra, rb, CLAIM)
    assert claimed["gate"]["verdict"] == "fail"
    assert "not enough labels to judge a claimed gain" in paired_fails(claimed)[0]
    assert "(a FAIL, as --claim-gain was given)" in "\n".join(bench.compare_lines(claimed))


def test_results_files_without_the_auc_get_a_note_and_no_failure(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(run_result("A", BASE)))  # entry() has no auc_keep_skip
    b.write_text(json.dumps(run_result("B", BASE)))
    assert bench.main(["--compare", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert "Gate (tune split only): PASS" in out
    assert "- not in this results file; re-run the bench (advisory" in out
    assert bench.main(["--compare", str(a), str(b), "--claim-gain"]) == 3
    assert "the claimed gain cannot be checked" in capsys.readouterr().out


def test_nine_against_nine_keeps_no_longer_fails_on_a_beats_noise_flip():
    """The flip-count rule failed B when keep_30 stayed 9 but no longer beat the control's
    p95; the paired test replaced it."""
    a = run_result("A", same(BASE, t0={"keep30": 9}))
    b = run_result("B", same(BASE, t0={"keep30": 9, "noise": False}))
    assert bench.compare_results(a, b, bench.GateRules())["gate"]["verdict"] == "pass"


def test_ranking_table_counts_what_cannot_be_judged():
    """2 keeps and a p95 of 2: even hitting both is not above it."""
    s = entry("g0")
    s["ranking"]["labels"] = {"keep": 2, "skip": 0, "reference": 0}
    s["ranking"]["metrics"]["keep_30"] |= {"value": 2, "control_p95": 2.0, "beats_noise": False}
    k30 = bench.ranking_summary([s])["gameplay-kills"]["metrics"]["keep_30"]
    assert (k30["beats_noise"], k30["unjudged"]) == (0, 1)
    assert "| 0/1 (1 cannot be judged) |" in "\n".join(
        bench._ranking_table(bench.ranking_summary([s]))
    )


def test_paired_flags_reach_the_rules(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    six = [paired_entry(f"v{i}", 0.6) for i in range(6)]
    a.write_text(json.dumps(run_result("A", six)))
    b.write_text(json.dumps(run_result("B", [paired_entry(f"v{i}", 0.66) for i in range(6)])))
    assert bench.main(["--compare", str(a), str(b), "--claim-gain"]) == 0  # +0.06, p 0.03125
    capsys.readouterr()
    assert (
        bench.main(["--compare", str(a), str(b), "--claim-gain", "--gate-paired-gain", "0.07"]) == 3
    )
    assert bench.main(["--compare", str(a), str(b), "--gate-paired-min-videos", "7"]) == 0
    assert "not enough labels to judge: 6 videos with" in capsys.readouterr().out


# -- whether two compared runs scored the same transcript --------------------------------------

SEGMENTS = [
    {
        "start": 0.0,
        "end": 2.0,
        "text": "nice shot",
        "words": [
            {"start": 0.0, "end": 1.0, "word": "nice", "probability": 0.9},
            {"start": 1.0, "end": 2.0, "word": "shot", "probability": 0.8},
        ],
    }
]


def record_of(
    tmp_path, files: dict[str, str], parts: dict | None = None, dialogue=True, args=(), call=None
) -> dict:
    """``transcript_record`` of one source whose base cache folder holds ``files`` (name:
    text) and whose recovered parts (``parts``: offset -> files) follow it through
    ``read_errors.json``; ``dialogue``: the project's events.json has a dialogue stretch."""
    (tmp_path / "a.mp4").write_bytes(b"x")
    src = bench.Source("a", tmp_path / "a.mp4", "gameplay", "gameplay-kills", False)
    root = tmp_path / "cache"
    if root.exists():
        shutil.rmtree(root)
    offsets = [0.0, *(parts or {})]
    monkey = pytest.MonkeyPatch()
    monkey.setenv("CUTPOINT_CACHE_DIR", str(root))
    try:
        for i, offset in enumerate(offsets):
            folder = bench.source_cache.source_folder(src.input, offset)
            folder.mkdir(parents=True, exist_ok=True)
            for name, text in (files if not offset else parts[offset]).items():
                (folder / name).write_text(text, encoding="utf-8")
            if i + 1 < len(offsets):
                resumed = json.dumps({"resumed_at": offsets[i + 1]})
                (folder / "read_errors.json").write_text(resumed, encoding="utf-8")
    finally:
        monkey.undo()
    write_highlights(tmp_path / "project")
    talk = [{"kind": "text", "type": "dialogue", "start": 1.0}] if dialogue else []
    events = json.dumps({"events": talk})
    (tmp_path / "project" / "events.json").write_text(events, encoding="utf-8")
    return (call or bench.transcript_record)(
        bench.Variant("base", list(args)), src, tmp_path / "project", root
    )


def test_the_transcript_hash_ignores_key_order_and_layout_and_sees_one_word(tmp_path):
    flat = record_of(tmp_path, {"transcript-medium.json": json.dumps(SEGMENTS)})
    shuffled = [{k: s[k] for k in reversed(list(s))} for s in SEGMENTS]
    pretty = record_of(
        tmp_path, {"transcript-medium.json": json.dumps(shuffled, indent=4, sort_keys=True)}
    )
    assert flat["transcript_sha256"] and flat["transcript_sha256"] == pretty["transcript_sha256"]
    assert flat["transcript_words"] == 2 and flat["transcript_reused"] is False
    assert flat["dialogue_sha256"] is None  # no dialogue file: null
    changed = json.loads(json.dumps(SEGMENTS))
    changed[0]["words"][1]["word"] = "shots"
    other = record_of(tmp_path, {"transcript-medium.json": json.dumps(changed)})
    assert other["transcript_sha256"] != flat["transcript_sha256"]
    assert other["transcript_text_sha256"] != flat["transcript_text_sha256"]
    moved = json.loads(json.dumps(SEGMENTS))
    moved[0]["words"][1]["start"] = 1.1  # same words, another time
    timed = record_of(tmp_path, {"transcript-medium.json": json.dumps(moved)})
    assert timed["transcript_sha256"] != flat["transcript_sha256"]
    assert timed["transcript_text_sha256"] == flat["transcript_text_sha256"]


def test_every_recovered_part_of_a_source_is_in_its_transcript_hash(tmp_path):
    """Regression (review of #2080): only the first part folder was hashed, so two caches with
    the same first part and another part at 600 s gave the same hash and too few words."""
    first = {"transcript-medium.json": json.dumps(SEGMENTS)}
    changed = json.loads(json.dumps(SEGMENTS))
    changed[0]["words"][1]["word"] = "shots"
    same = record_of(tmp_path, first, {600.0: {"transcript-medium.json": json.dumps(SEGMENTS)}})
    again = record_of(tmp_path, first, {600.0: {"transcript-medium.json": json.dumps(SEGMENTS)}})
    other = record_of(tmp_path, first, {600.0: {"transcript-medium.json": json.dumps(changed)}})
    alone = record_of(tmp_path, first)
    assert same["transcript_sha256"] == again["transcript_sha256"] is not None
    assert same["transcript_words"] == 4  # both parts, as the product reads them
    assert other["transcript_sha256"] != same["transcript_sha256"]
    assert alone["transcript_sha256"] != same["transcript_sha256"]
    missing = record_of(tmp_path, first, {600.0: {}})  # the chain names a part without one
    assert missing["transcript_sha256"] is None and missing["transcript_words"] is None


def test_the_dialogue_hash_is_only_given_for_the_one_reading_the_run_can_have_used(tmp_path):
    """Regression (review of #2080): every dialogue-*.json in the folder was hashed, also for a
    run without the dialogue step and when the cache held several readings."""
    tx = {"transcript-medium.json": json.dumps(SEGMENTS)}
    dlg = {"version": 1, "model": "m", "stretches": [[1, 2]]}
    one = record_of(tmp_path, {**tx, "dialogue-k1.json": json.dumps(dlg)})
    unfinished = {"dialogue-k2.pieces.json": "{}"}  # an unfinished reading does not count
    pretty = record_of(
        tmp_path, {**tx, "dialogue-k1.json": json.dumps(dlg, indent=1), **unfinished}
    )
    assert one["dialogue_sha256"] == pretty["dialogue_sha256"] is not None
    two = record_of(tmp_path, {**tx, "dialogue-k1.json": "{}", "dialogue-k2.json": "{}"})
    assert two["dialogue_sha256"] is None
    off = record_of(tmp_path, {**tx, "dialogue-k1.json": "{}"}, args=["--skip", "dialogue"])
    assert off["dialogue_sha256"] is None
    unread = record_of(tmp_path, {**tx, "dialogue-k1.json": "{}"}, dialogue=False)
    assert unread["dialogue_sha256"] is None
    assert bench._skips_dialogue(["--skip", "keyframes", "dialogue", "--model", "x"])
    assert bench._skips_dialogue(["--skip=dialogue"])
    assert not bench._skips_dialogue(["--skip", "keyframes", "--model", "dialogue"])


def test_a_missing_or_unreadable_cache_file_is_null_and_never_fails_the_run(tmp_path, caplog):
    with caplog.at_level("DEBUG", logger=bench.logger.name):
        missing = record_of(tmp_path, {})
        broken = record_of(
            tmp_path, {"transcript-medium.json": "{not json", "dialogue-k.json": "["}
        )
    for rec in (missing, broken):
        assert rec == dict.fromkeys(bench.TRANSCRIPT_KEYS) | {"transcript_reused": False}
    notes = [r for r in caplog.records if "hash is null" in r.getMessage()]
    assert len(notes) == 2 and all(r.levelname == "DEBUG" for r in notes)  # one per source


def test_malformed_files_never_stop_the_bench_after_the_analysis(tmp_path):
    """Regression (review of #2080): valid JSON of another shape raised out of run_bench."""
    odd = {"transcript-medium.json": json.dumps([{"words": 5}, 3])}
    assert record_of(tmp_path, odd, call=bench.recorded_transcript) == dict.fromkeys(
        bench.TRANSCRIPT_KEYS
    )
    with pytest.raises(TypeError):
        record_of(tmp_path, odd)  # what the call site now catches

    def bad_settings(variant, src, project, cache):
        (project / "highlights.json").write_text('{"settings": "x"}', encoding="utf-8")
        return bench.recorded_transcript(variant, src, project, cache)

    tx = {"transcript-medium.json": json.dumps(SEGMENTS)}
    assert record_of(tmp_path, tx, call=bad_settings) == dict.fromkeys(bench.TRANSCRIPT_KEYS)


def test_a_variant_that_reuses_records_the_baselines_transcript(tmp_path, fake_run):
    manifest = reuse_manifest(tmp_path)
    folder = baseline_cache_files(manifest, ["dialogue-k1.json"])  # unreadable: null
    (folder / "transcript-medium.json").write_text(json.dumps(SEGMENTS), encoding="utf-8")
    write_wav(folder / "audio16k.wav", [0, 1, -1])  # the fake run makes no WAV of its own
    assert bench.main([str(manifest), *ARGV]) == 0
    runs = {r["variant"]["name"]: r["sources"][0] for r in results_files(manifest).values()}
    base, branch = runs["base"], runs["branch"]
    assert branch["run"]["status"] == "ok" and base["run"]["status"] == "ok"
    assert base["transcript_reused"] is False and branch["transcript_reused"] is True
    assert branch["transcript_sha256"] == base["transcript_sha256"] is not None
    assert branch["transcript_words"] == 2
    assert base["dialogue_sha256"] is None and branch["dialogue_sha256"] is None
    assert base["audio16k_frames"] == 3 and base["audio16k_pcm_sha256"]
    assert branch["audio16k_pcm_sha256"] is None  # reuse copies no analysis audio


def own_transcripts(monkeypatch, fake_run, manifest):
    """The analysis of the branch variant makes its own transcript when its cache has none."""
    own = [{**SEGMENTS[0], "words": [{**SEGMENTS[0]["words"][0], "word": "mine"}]}]

    def run(argv, **kw):
        proc = fake_run(argv, **kw)
        folder = branch_folder(manifest)
        folder.mkdir(parents=True, exist_ok=True)
        if "cache-b" in kw["env"]["CUTPOINT_CACHE_DIR"] and not list(folder.glob("transcript-*")):
            (folder / "transcript-medium.json").write_text(json.dumps(own), encoding="utf-8")
        return proc

    monkeypatch.setattr(bench.subprocess, "Popen", run)


def branch_result(manifest) -> dict:
    runs = results_files(manifest)
    name = max(n for n, r in runs.items() if r["variant"]["name"] == "branch")
    return runs[name]["sources"][0]


def test_a_rerun_without_reuse_removes_the_copied_transcript_and_makes_its_own(
    tmp_path, fake_run, monkeypatch
):
    manifest = reuse_manifest(tmp_path)
    folder = baseline_cache_files(manifest, ["dialogue-k1.json"])
    (folder / "transcript-medium.json").write_text(json.dumps(SEGMENTS), encoding="utf-8")
    own_transcripts(monkeypatch, fake_run, manifest)
    assert bench.main([str(manifest), *ARGV]) == 0
    first = branch_result(manifest)
    assert first["transcript_reused"] is True
    marker = bench.load_seeded(manifest.parent / "cache-b")
    mine = branch_folder(manifest)
    assert sorted(marker) == sorted(
        f"{mine.name}/{n}" for n in ("transcript-medium.json", "dialogue-k1.json")
    )
    # the same cache, without reuse: the manifest says so, the copies must not be read again
    video = manifest.parent / "footage" / "a.mp4"
    stamp = video.stat().st_mtime_ns  # the cache folder follows the file: write_manifest touches it
    reuse_manifest(tmp_path, reuse=())
    os.utime(video, ns=(stamp, stamp))
    seen: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = seen.append  # type: ignore[method-assign]
    bench.logger.setLevel(logging.INFO)
    bench.logger.addHandler(handler)  # an own handler: the root logger's is not ours
    try:
        assert bench.main([str(manifest), *ARGV]) == 0
    finally:
        bench.logger.removeHandler(handler)
    assert [
        r.getMessage()
        for r in seen
        if "removed 2 transcript file(s) copied from the baseline from branch's cache"
        in r.getMessage()
        and "this run makes its own" in r.getMessage()
    ]
    second = branch_result(manifest)
    assert second["transcript_reused"] is False
    assert second["transcript_sha256"] != first["transcript_sha256"] is not None
    assert second["transcript_words"] == 1
    assert not (mine / "dialogue-k1.json").exists()
    assert bench.load_seeded(manifest.parent / "cache-b") == {}
    # with reuse again: the baseline's transcript is read, and said so
    reuse_manifest(tmp_path)
    os.utime(video, ns=(stamp, stamp))
    assert bench.main([str(manifest), *ARGV]) == 0
    third = branch_result(manifest)
    assert third["transcript_reused"] is True
    assert third["transcript_sha256"] == first["transcript_sha256"]


def test_a_copy_still_in_the_cache_is_recorded_as_a_reused_transcript(tmp_path):
    src = folder_source(tmp_path)
    base, mine = tmp_path / "cache", tmp_path / "cache-b"
    (base_folder,) = bench._cache_folders(src, base)[:1]
    base_folder.mkdir(parents=True)
    (base_folder / "transcript-medium.json").write_text("[]", encoding="utf-8")
    bench.seed_cache(bench.Variant("v", reuse=["transcript"]), src, base, mine)
    (f,) = (bench._cache_folders(src, mine)[0]).glob("transcript-*.json")
    marker = bench.load_seeded(mine)
    assert bench.is_seeded(marker, f)
    f.write_text("[1]", encoding="utf-8")  # the variant's own, same name
    assert not bench.is_seeded(marker, f)


NOSTAMP = Path("no-such.stamp.json")


def seeded_pair(tmp_path, reuse=("transcript", "dialogue")):
    """A folder source with a transcript and a dialogue file in the baseline's cache for each
    of its two videos, seeded into the variant's cache; returns (source, base, mine, variant)."""
    src = folder_source(tmp_path)
    base, mine = tmp_path / "cache", tmp_path / "cache-b"
    for folder in bench._cache_folders(src, base, True):
        folder.mkdir(parents=True)
        (folder / "transcript-medium.json").write_text(f"t {folder.name}", encoding="utf-8")
        (folder / "dialogue-k.json").write_text(f"d {folder.name}", encoding="utf-8")
    variant = bench.Variant("v", ["--recursive"], reuse=list(reuse))
    assert len(bench.seed_cache(variant, src, base, mine)) == 4
    return src, base, mine, variant


def test_the_marker_covers_every_video_and_source_and_survives_merging(tmp_path):
    src, base, mine, variant = seeded_pair(tmp_path)
    assert len(bench.load_seeded(mine)) == 4
    other = bench.Source("one", src.input / "a.mp4", "gameplay", "gameplay-kills", False)
    (folder,) = bench._cache_folders(other, base)
    assert bench.seed_cache(variant, other, base, mine)  # a.mp4 is one of the two videos
    assert len(bench.load_seeded(mine)) == 4
    assert not list(mine.glob("*.tmp"))  # written atomically
    dropped = bench.drop_seeded(bench.Variant("v"), other, mine, NOSTAMP)
    assert dropped == 2 and len(bench.load_seeded(mine)) == 2  # the other video keeps its own
    assert (folder.name + "/transcript-medium.json") not in bench.load_seeded(mine)


def test_without_reuse_every_seeded_file_goes_but_a_file_the_variant_made_stays(tmp_path):
    src, _, mine, _ = seeded_pair(tmp_path)
    own = next(iter(bench._cache_folders(src, mine, True))) / "transcript-medium.json"
    own.write_text("made by the variant", encoding="utf-8")
    assert bench.drop_seeded(bench.Variant("v", ["--recursive"]), src, mine, NOSTAMP) == 3
    assert own.read_text(encoding="utf-8") == "made by the variant"
    assert bench.load_seeded(mine) == {}
    assert bench.drop_seeded(bench.Variant("v", ["--recursive"]), src, mine, NOSTAMP) == 0


def test_reusing_one_kind_removes_only_the_copies_of_the_other_kind(tmp_path):
    src, _, mine, _ = seeded_pair(tmp_path)
    variant = bench.Variant("v", ["--recursive"], reuse=["transcript"])
    assert bench.drop_seeded(variant, src, mine, NOSTAMP) == 2  # the dialogue files
    names = {p.name for f in bench._cache_folders(src, mine, True) for p in f.iterdir()}
    assert names == {"transcript-medium.json"}
    assert len(bench.load_seeded(mine)) == 2
    assert (
        bench.drop_seeded(bench.Variant("v", reuse=["transcript", "dialogue"]), src, mine, NOSTAMP)
        == 0
    )


def test_a_cache_seeded_before_the_marker_is_known_by_the_previous_stamp_only(tmp_path):
    src, _, mine, _ = seeded_pair(tmp_path)
    folders = bench._cache_folders(src, mine, True)
    stamp = tmp_path / "v.stamp.json"
    copied = {
        f"{f.name}/{p.name}": bench.file_sha256(p) for f in folders for p in sorted(f.iterdir())
    }
    stamp.write_text(json.dumps({"reuse": copied}), encoding="utf-8")
    (mine / bench.SEEDED_MARKER).unlink()
    (folders[0] / "transcript-medium.json").write_text("changed", encoding="utf-8")
    plain = bench.Variant("v", ["--recursive"])
    assert bench.drop_seeded(plain, src, mine, stamp) == 3  # the changed one is the variant's
    assert (folders[0] / "transcript-medium.json").exists()
    assert bench.drop_seeded(plain, src, mine, stamp) == 0
    stamp.write_text(json.dumps({"variant": 1}), encoding="utf-8")  # the run without reuse
    assert bench.drop_seeded(plain, src, mine, stamp) == 0


def test_an_own_transcript_equal_to_the_baselines_is_never_removed(tmp_path, fake_run, monkeypatch):
    """Two code versions, each with its own cache and no ``reuse``: the same audio gives the same
    transcript bytes (#2084), and they are the variant's own."""
    manifest = reuse_manifest(tmp_path, reuse=())
    folder = baseline_cache_files(manifest, [])
    (folder / "transcript-medium.json").write_text(json.dumps(SEGMENTS), encoding="utf-8")
    mine = branch_folder(manifest)
    mine.mkdir(parents=True)
    (mine / "transcript-medium.json").write_text(json.dumps(SEGMENTS), encoding="utf-8")
    src = bench.Source("a", manifest.parent / "footage" / "a.mp4", "gameplay", "x", False)
    stamp = tmp_path / "none.stamp.json"
    for _ in range(3):
        assert (
            bench.drop_seeded(bench.Variant("branch"), src, manifest.parent / "cache-b", stamp) == 0
        )
    assert (mine / "transcript-medium.json").exists()
    assert not (manifest.parent / "cache-b" / bench.SEEDED_MARKER).exists()
    for _ in range(3):
        assert bench.main([str(manifest), *ARGV, "--rerun"]) == 0
        branch = branch_result(manifest)
        assert branch["transcript_reused"] is False
        assert branch["transcript_sha256"] is not None
        assert (mine / "transcript-medium.json").exists()


def test_a_marker_entry_whose_file_is_gone_is_forgotten(tmp_path):
    src, _, mine, _ = seeded_pair(tmp_path)
    folders = bench._cache_folders(src, mine, True)
    gone = folders[0] / "transcript-medium.json"
    text = gone.read_text(encoding="utf-8")
    gone.unlink()  # pruned, or deleted by hand
    plain = bench.Variant("v", ["--recursive"])
    assert bench.drop_seeded(plain, src, mine, NOSTAMP) == 3
    assert bench.load_seeded(mine) == {}
    gone.write_text(text, encoding="utf-8")  # the variant's own, the same bytes
    assert not bench.is_seeded(bench.load_seeded(mine), gone)
    assert bench.drop_seeded(plain, src, mine, NOSTAMP) == 0 and gone.exists()


def heard(sources, tx=None, **over):
    """``sources`` with transcript fields: hash ``h-<id>`` unless ``tx`` maps the id to another."""
    out = []
    for s in sources:
        h = (tx or {}).get(s["id"], f"h-{s['id']}")
        rec = {"transcript_sha256": h, "dialogue_sha256": f"d-{s['id']}", "transcript_words": 100}
        out.append({**s, **rec, "transcript_reused": False, **over.get(s["id"], {})})
    return out


NOISE = "scored different transcripts of"


def test_identical_transcripts_say_the_ranking_is_not_transcription_noise():
    cmp = bench.compare_results(
        run_result("A", sounded(BASE)), run_result("B", sounded(BASE)), bench.GateRules()
    )
    text = "\n".join(bench.compare_lines(cmp))
    assert "- transcripts identical on 7 of 7 sources (0 unknown)" in text
    assert "ranking differences are not transcription noise" in text
    assert NOISE not in text and bench.TRANSCRIPT_OLD not in text


def test_a_labelled_source_with_another_transcript_warns_and_keeps_the_exit_code():
    a = run_result("A", heard(BASE))
    plain = bench.compare_results(a, run_result("B", heard(BASE)), bench.GateRules())
    b = run_result("B", heard(BASE, {"g1": "other"}, g1={"transcript_words": 90}))
    cmp = bench.compare_results(a, b, bench.GateRules())
    warned = [w for w in cmp["warnings"] if NOISE in w]
    assert warned == [
        "the two runs scored different transcripts of 1 labelled source(s) (g1): ranking "
        "differences on them include transcription noise; compare with "
        '`reuse: ["transcript", "dialogue"]` to remove it'
    ]
    assert cmp["gate"] == plain["gate"]  # a warning, never a failure
    assert bench.gate_exit([cmp["gate"]["verdict"]], False) == bench.gate_exit(
        [plain["gate"]["verdict"]], False
    )
    text = "\n".join(bench.compare_lines(cmp))
    assert "- transcripts identical on 6 of 7 sources (0 unknown)" in text
    assert (
        "- g1 (gameplay-kills): transcript identical: no, dialogue identical: yes, "
        "words 100 -> 90, reused no -> no"
    ) in text
    assert "not transcription noise" not in text


def test_an_unlabelled_source_with_another_transcript_is_reported_without_a_warning():
    unlabelled = {**entry("u0"), "ranking": None}
    a = run_result("A", heard([*BASE, unlabelled]))
    b = run_result("B", heard([*BASE, unlabelled], {"u0": "other"}))
    cmp = bench.compare_results(a, b, bench.GateRules())
    assert not [w for w in cmp["warnings"] if NOISE in w]
    text = "\n".join(bench.compare_lines(cmp))
    assert "- u0 (gameplay-kills): transcript identical: no" in text
    assert "ranking differences are not transcription noise" in text  # every ranked one same


def test_a_holdout_source_with_another_transcript_is_counted_without_its_id():
    held = entry("secret-h", holdout=True)
    a = run_result("A", heard([*BASE, held]), holdout=True)
    b = run_result("B", heard([*BASE, held], {"secret-h": "other"}), holdout=True)
    cmp = bench.compare_results(a, b, bench.GateRules())
    warned = [w for w in cmp["warnings"] if NOISE in w]
    assert len(warned) == 1 and "1 labelled holdout source(s):" in warned[0]
    assert "secret-h" not in "\n".join(bench.compare_lines(cmp))
    viewed = bench.compare_results(a, b, bench.GateRules(), holdout=True)
    assert any("holdout source(s) (secret-h)" in w for w in viewed["warnings"])


def test_old_results_files_are_unknown_without_a_warning():
    a = run_result("A", BASE)  # from before the fields
    cmp = bench.compare_results(a, run_result("B", heard(BASE, {"g1": "x"})), bench.GateRules())
    assert not [w for w in cmp["warnings"] if NOISE in w or "dialogue" in w]
    text = "\n".join(bench.compare_lines(cmp))
    assert "- transcripts identical on 0 of 7 sources (7 unknown)" in text
    assert "- unknown: not in this results file; re-run the bench" in text
    assert "not transcription noise" not in text
    assert cmp["gate"] == bench.compare_results(a, run_result("B", BASE), bench.GateRules())["gate"]


def test_a_failed_gate_notes_labelled_sources_with_other_transcripts_outside_the_gate():
    """Review of #2080: the note stands next to the failures, not in the gate's record."""
    a = run_result("A", heard(BASE))
    worse = same(BASE, g0={"keep20": 0, "keep30": 0}, g1={"keep20": 0})
    plain = bench.compare_results(a, run_result("B", heard(worse)), bench.GateRules())
    noisy = bench.compare_results(
        a, run_result("B", heard(worse, {"g0": "x", "u": "y"})), bench.GateRules()
    )
    assert plain["gate"]["verdict"] == "fail"
    assert noisy["gate"] == plain["gate"]  # the gate's record is the same
    assert bench.gate_exit([noisy["gate"]["verdict"]], False) == bench.gate_exit(
        [plain["gate"]["verdict"]], False
    )
    note = (
        "- note: 1 labelled source(s) scored different transcripts (g0); these failures may be "
        'transcription noise; compare with reuse: ["transcript", "dialogue"]'
    )
    lines = bench.compare_lines(noisy)
    assert note in lines and lines.index(note) > lines.index(f"- {plain['gate']['failures'][-1]}")
    assert "- note:" not in "\n".join(bench.compare_lines(plain))  # identical transcripts
    old = bench.compare_results(run_result("A", BASE), run_result("B", worse), bench.GateRules())
    assert old["gate"]["verdict"] == "fail" and not old.get("transcript_notes")  # unknown
    passing = bench.compare_results(a, run_result("B", heard(BASE, {"g0": "x"})), bench.GateRules())
    assert passing["gate"]["verdict"] == "pass" and "transcript_notes" not in passing


def test_a_different_transcript_says_whether_its_words_are_the_same():
    a = run_result("A", heard(BASE, g0={"transcript_text_sha256": "w"}))
    b = run_result("B", heard(BASE, {"g0": "x"}, g0={"transcript_text_sha256": "w"}))
    text = "\n".join(bench.compare_lines(bench.compare_results(a, b, bench.GateRules())))
    assert "- g0 (gameplay-kills): transcript identical: no (same words), dialogue" in text
    b = run_result("B", heard(BASE, {"g0": "x"}, g0={"transcript_text_sha256": "v"}))
    text = "\n".join(bench.compare_lines(bench.compare_results(a, b, bench.GateRules())))
    assert "transcript identical: no (different words)," in text


def two_video_record(tmp_path, second: dict[float, dict[str, str]]) -> dict:
    """``transcript_record`` of a folder of two videos: ``a.mp4`` with a transcript, ``b.mp4``
    with ``second`` (offset -> files; each part links the next by ``read_errors.json``)."""
    folder = tmp_path / "two"
    folder.mkdir(parents=True)
    for name in ("a.mp4", "b.mp4"):
        (folder / name).write_bytes(b"x")
    src = bench.Source("two", folder, "gameplay", "gameplay-kills", False)
    root = tmp_path / "cache"
    monkey = pytest.MonkeyPatch()
    monkey.setenv("CUTPOINT_CACHE_DIR", str(root))
    try:
        base = bench.source_cache.source_folder(folder / "a.mp4")
        base.mkdir(parents=True)
        (base / "transcript-medium.json").write_text(json.dumps(SEGMENTS), encoding="utf-8")
        offsets = list(second)
        for i, offset in enumerate(offsets):
            part = bench.source_cache.source_folder(folder / "b.mp4", offset)
            part.mkdir(parents=True)
            for name, text in second[offset].items():
                (part / name).write_text(text, encoding="utf-8")
            if i + 1 < len(offsets):
                link = json.dumps({"resumed_at": offsets[i + 1]})
                (part / "read_errors.json").write_text(link, encoding="utf-8")
    finally:
        monkey.undo()
    write_highlights(tmp_path / "project")
    return bench.transcript_record(bench.Variant("base"), src, tmp_path / "project", root)


def test_a_recovered_video_without_a_first_part_transcript_makes_the_record_unknown(tmp_path):
    """Regression (review of #2080): a video whose first part had no transcript was left out
    though its later parts have one (the product reads them), so the other videos' hash could
    read as identical."""
    later = {0.0: {}, 600.0: {"transcript-medium.json": json.dumps(SEGMENTS)}}
    rec = two_video_record(tmp_path / "later", later)
    assert rec["transcript_sha256"] is None and rec["transcript_words"] is None
    silent = two_video_record(tmp_path / "silent", {0.0: {}})  # one part, no speech
    (tmp_path / "alone").mkdir()
    alone = record_of(tmp_path / "alone", {"transcript-medium.json": json.dumps(SEGMENTS)})
    assert silent["transcript_sha256"] == alone["transcript_sha256"] is not None
    assert silent["transcript_words"] == 2


def write_wav(path: Path, samples, rate=16000, extra=False) -> None:
    """A mono 16-bit WAV of ``samples``; ``extra``: written by hand with a LIST chunk before
    the data, as ffmpeg writes it (Python's ``wave`` writes none)."""
    data = struct.pack(f"<{len(samples)}h", *samples)
    if not extra:
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(data)
        return
    fmt = struct.pack("<HHIIHH", 1, 1, rate, rate * 2, 2, 16)
    info = b"INFOISFT" + struct.pack("<I", 14) + b"Lavf61.7.100\0\0"
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"LIST" + struct.pack("<I", len(info)) + info
    body += b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def audio_of(tmp_path, parts: dict, clock=None) -> dict:
    """``audio_record`` of one source ``a.mp4`` whose parts (offset -> samples, or None: no
    WAV) link through ``read_errors.json``; ``clock``: the text of each part's
    ``audio16k-clock.json`` (None: no record)."""
    (tmp_path / "a.mp4").write_bytes(b"x")
    src = bench.Source("a", tmp_path / "a.mp4", "gameplay", "gameplay-kills", False)
    root = tmp_path / "cache"
    if root.exists():
        shutil.rmtree(root)
    offsets = list(parts)
    monkey = pytest.MonkeyPatch()
    monkey.setenv("CUTPOINT_CACHE_DIR", str(root))
    try:
        for i, offset in enumerate(offsets):
            folder = bench.source_cache.source_folder(src.input, offset)
            folder.mkdir(parents=True, exist_ok=True)
            if parts[offset] is not None:
                write_wav(folder / "audio16k.wav", parts[offset], extra=bool(i % 2))
            if clock is not None:
                (folder / "audio16k-clock.json").write_text(clock, encoding="utf-8")
            if i + 1 < len(offsets):
                link = json.dumps({"resumed_at": offsets[i + 1]})
                (folder / "read_errors.json").write_text(link, encoding="utf-8")
    finally:
        monkey.undo()
    return bench.recorded_audio(bench.Variant("base"), src, root)


def test_the_analysis_audio_hash_covers_the_samples_not_the_wav_header(tmp_path):
    """The WAV ffmpeg writes has a LIST chunk the sound files' writer does not: the same
    samples must hash the same; one sample of 45.5 million moved changes a transcript (#2100)."""
    plain, listed = tmp_path / "plain.wav", tmp_path / "listed.wav"
    samples = [0, 7, -7, 32767, -32768] * 30000  # more than one chunk
    write_wav(plain, samples)
    write_wav(listed, samples, extra=True)
    assert plain.read_bytes() != listed.read_bytes()
    digests = [bench.hashlib.sha256() for _ in range(3)]
    assert bench._wav_frames(plain, digests[0]) == bench._wav_frames(listed, digests[1]) == 150000
    assert digests[0].hexdigest() == digests[1].hexdigest()
    write_wav(listed, [*samples[:-1], samples[-1] + 1], extra=True)
    assert bench._wav_frames(listed, digests[2]) == 150000
    assert digests[2].hexdigest() != digests[0].hexdigest()
    rec = audio_of(tmp_path, {0.0: samples[:10]})
    assert rec["audio16k_frames"] == 10 and rec["audio16k_pcm_sha256"]


def test_missing_or_unreadable_analysis_audio_is_null_and_its_reader_is_read_defensively(
    tmp_path,
):
    nothing = dict.fromkeys(bench.AUDIO_KEYS)
    assert audio_of(tmp_path, {0.0: None}) == nothing  # no WAV (or no audio)
    (tmp_path / "x").mkdir()
    assert audio_of(tmp_path / "x", {0.0: [1, 2]})["audio16k_reader"] is None  # no record
    files = json.dumps({"version": 5, "sound": 2, "mix": 2, "read": "a"})
    assert audio_of(tmp_path, {0.0: [1]}, files)["audio16k_reader"] == "sound files"
    older = json.dumps({"version": 5, "sound": 2})  # made from the files before "mix"
    assert audio_of(tmp_path, {0.0: [1]}, older)["audio16k_reader"] == "sound files"
    assert audio_of(tmp_path, {0.0: [1]}, '{"version": 3}')["audio16k_reader"] == "ffmpeg"
    assert audio_of(tmp_path, {0.0: [1]}, "{oops")["audio16k_reader"] is None
    bad = tmp_path / "bad"
    bad.mkdir()
    rec = audio_of(bad, {0.0: [1]})
    (wav,) = (bad / "cache").rglob("audio16k.wav")
    wav.write_bytes(b"RIFF\0\0\0\0WAVE")  # cut short
    src = bench.Source("a", bad / "a.mp4", "gameplay", "gameplay-kills", False)
    assert rec["audio16k_pcm_sha256"]
    assert bench.recorded_audio(bench.Variant("base"), src, bad / "cache") == nothing


def test_every_recovered_part_is_in_the_analysis_audio_hash_and_a_missing_one_is_unknown(
    tmp_path,
):
    """As the transcript (review of #2080, F5): a part missing on one side is never read as
    the same audio."""
    both = audio_of(tmp_path, {0.0: [1, 2], 600.0: [3]})
    again = audio_of(tmp_path, {0.0: [1, 2], 600.0: [3]})
    first = audio_of(tmp_path, {0.0: [1, 2]})
    lost = audio_of(tmp_path, {0.0: [1, 2], 600.0: None})
    assert both["audio16k_pcm_sha256"] == again["audio16k_pcm_sha256"] is not None
    assert both["audio16k_frames"] == 3
    assert first["audio16k_pcm_sha256"] != both["audio16k_pcm_sha256"]
    assert lost["audio16k_pcm_sha256"] is None and lost["audio16k_frames"] is None
    a = run_result("A", heard(BASE, g0=both))
    b = run_result("B", heard(BASE, g0=lost))
    rows = bench.compare_results(a, b, bench.GateRules())["tune"]["transcripts"]["sources"]
    assert {r["id"]: r["audio"] for r in rows}["g0"] == "unknown"


def sounded(sources, audio=None, **over):
    """``heard(sources)`` with analysis audio ``pcm-<id>`` unless ``audio`` maps the id to
    another; ``over``: per id fields."""
    out = []
    for s in heard(sources):
        h = (audio or {}).get(s["id"], f"pcm-{s['id']}")
        rec = {"audio16k_pcm_sha256": h, "audio16k_frames": 1000, "audio16k_reader": "ffmpeg"}
        out.append({**s, **rec, **over.get(s["id"], {})})
    return out


SHARED = "the ranking was compared with a shared transcript"
FOLLOWS = "the transcript differs because the analysis audio does"
REPEAT = "speech recognition is not repeatable here"


def audio_compare(a_sources, b_sources) -> tuple[dict, str]:
    cmp = bench.compare_results(
        run_result("A", a_sources), run_result("B", b_sources), bench.GateRules()
    )
    return cmp, "\n".join(bench.compare_lines(cmp))


def fired(cmp) -> set[str]:
    return {k for k in (SHARED, FOLLOWS, REPEAT) for w in cmp["warnings"] if k in w}


REFUSAL = (
    "the analysis audio differs on 1 labelled source(s) (g1) and the transcript was shared "
    'between the runs (the variant\'s "reuse" in the manifest), which hides what this change '
    'does through speech recognition: no verdict; remove "reuse" from that variant and run '
    "again (the transcript copied into its cache is removed), so each side has its own "
    "transcript, which is what users get"
)
REUSED = {"transcript_reused": True}


def test_analysis_audio_that_differs_with_a_shared_transcript_refuses_the_gate(tmp_path):
    a = sounded(BASE)
    b = sounded(BASE, {"g1": "moved"}, g1=REUSED | {"audio16k_reader": "sound files"})
    cmp, text = audio_compare(a, b)
    assert cmp["refusals"] == [REFUSAL]
    assert cmp["gate"] == {"verdict": "refused", "failures": []}
    assert fired(cmp) == set()  # the refusal says it: no second warning
    assert f"- WARNING: {REFUSAL}; deltas only, no gate" in text
    assert (
        "### Gate (tune split only): NOT GIVEN (the analysis audio changed and the transcript "
        "was shared)"
    ) in text and "PASS" not in text
    both = bench.compare_results(run_result("A", a), run_result("B", b, "lite"), bench.GateRules())
    assert "### Gate (tune split only): NOT GIVEN (see above)" in "\n".join(
        bench.compare_lines(both)
    )
    # the information stays
    assert "- analysis audio identical on 6 of 7 sources (0 unknown); it differs on 1" in text
    assert (
        "- g1 (gameplay-kills): transcript identical: yes, dialogue identical: yes, words "
        "100 -> 100, reused no -> yes, analysis audio identical: no (frames 1000 -> 1000, read "
        "by ffmpeg -> sound files)"
    ) in text
    assert "### Tune split" in text
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(run_result("A", a)))
    pb.write_text(json.dumps(run_result("B", b)))
    assert bench.main(["--compare", str(pa), str(pb)]) == 4
    assert bench.main(["--compare", str(pa), str(pb), "--advice"]) == 0


def test_the_gate_is_not_refused_when_the_analysis_audio_cannot_hide_behind_a_transcript():
    same, _ = audio_compare(sounded(BASE), sounded(BASE, g1=REUSED))
    assert same["refusals"] == [] and same["gate"]["verdict"] == "pass"
    own, _ = audio_compare(sounded(BASE), sounded(BASE, {"g1": "moved"}))
    assert own["refusals"] == [] and own["gate"]["verdict"] == "pass"
    old, _ = audio_compare(heard(BASE), sounded(BASE, g1=REUSED))
    assert old["refusals"] == [] and old["gate"]["verdict"] == "pass"
    gone, _ = audio_compare(sounded(BASE), sounded(BASE, g1=REUSED | {"audio16k_pcm_sha256": None}))
    assert gone["refusals"] == [] and gone["gate"]["verdict"] == "pass"
    unlabelled = {**entry("u0"), "ranking": None}
    only, text = audio_compare(
        sounded([*BASE, unlabelled]), sounded([*BASE, unlabelled], {"u0": "moved"}, u0=REUSED)
    )
    assert only["refusals"] == [] and only["gate"]["verdict"] == "pass"
    assert "- u0 (gameplay-kills): " in text and "analysis audio identical: no" in text


def test_analysis_audio_and_own_transcripts_that_differ_attribute_the_transcript():
    cmp, text = audio_compare(
        sounded(BASE), sounded(BASE, {"g1": "moved"}, g1={"transcript_sha256": "x"})
    )
    assert fired(cmp) == {FOLLOWS}
    assert any(NOISE in w for w in cmp["warnings"])  # the transcript warning stays
    assert "1 labelled source(s) (g1): the transcript differs" in " ".join(cmp["warnings"])
    assert "transcript identical: no," in text and "analysis audio identical: no (" in text
    same_text, _ = audio_compare(sounded(BASE), sounded(BASE, {"g1": "moved"}))
    assert fired(same_text) == set()  # own transcripts, the same: nothing to attribute


def test_the_same_analysis_audio_with_two_own_transcripts_warns_of_unrepeatable_recognition():
    cmp, text = audio_compare(sounded(BASE), sounded(BASE, g1={"transcript_sha256": "x"}))
    assert fired(cmp) == {REPEAT}
    assert (
        "the same analysis audio gave two transcripts of 1 labelled source(s) (g1): "
        "speech recognition is not repeatable here, unless this change alters speech recognition"
    ) in cmp["warnings"]
    assert "reused no -> no, analysis audio identical: yes" in text
    unlabelled = {**entry("u0"), "ranking": None}
    quiet, text = audio_compare(
        sounded([*BASE, unlabelled]),
        sounded([*BASE, unlabelled], {"u0": "moved"}, u0={"transcript_sha256": "x"}),
    )
    assert fired(quiet) == set()  # listed, not warned: its ranking is not scored
    assert "- u0 (gameplay-kills): transcript identical: no" in text


def test_old_results_without_the_analysis_audio_read_unknown_without_a_warning():
    cmp, text = audio_compare(heard(BASE), sounded(BASE, g1={"transcript_sha256": "x"}))
    assert fired(cmp) == set()
    assert "- analysis audio identical on 0 of 7 sources (7 unknown); it differs on 0" in text
    assert "reused no -> no, analysis audio identical: unknown" in text
    assert "- unknown: not in this results file; re-run the bench" in text
    none, text = audio_compare(sounded(BASE), sounded(BASE, g1={"audio16k_pcm_sha256": None}))
    assert fired(none) == set() and bench.TRANSCRIPT_NONE in text
    assert "(1 unknown); it differs on 0" in text


def test_a_holdout_source_whose_analysis_audio_differs_is_counted_without_its_id():
    held = entry("secret-h", holdout=True)
    reused = {"secret-h": {"transcript_reused": True}}
    a = run_result("A", sounded([*BASE, held]), holdout=True)
    b = run_result("B", sounded([*BASE, held], {"secret-h": "moved"}, **reused), holdout=True)
    cmp = bench.compare_results(a, b, bench.GateRules())
    (warned,) = [w for w in cmp["warnings"] if SHARED in w]
    assert "1 labelled holdout source(s):" in warned and "secret-h" not in warned


def test_runs_that_transcribe_differently_on_purpose_get_no_audio_attribution():
    """Review of #2102 (F1): another --model gave the same audio two transcripts on purpose,
    and the transcript was said to follow the audio when the model changed it."""
    a = run_result("A", sounded(BASE))
    asr = {"transcript_sha256": "x"}
    for b_sources, case in (
        (sounded(BASE, g1=asr), REPEAT),
        (sounded(BASE, {"g1": "moved"}, g1=asr), FOLLOWS),
    ):
        b = run_result("B", b_sources)
        assert case in " ".join(bench.compare_results(a, b, bench.GateRules())["warnings"])
        b["variant"]["args"] = ["--model", "large-v3"]
        assert fired(bench.compare_results(a, b, bench.GateRules())) == set()
        del b["variant"]["args"]  # an old file: unknown
        assert fired(bench.compare_results(a, b, bench.GateRules())) == set()
    assert bench.same_transcription(
        {"variant": {"args": ["--model=x", "--top", "5"]}}, {"variant": {"args": ["--model", "x"]}}
    )


def test_a_reused_transcript_with_the_same_audio_is_not_unrepeatable_recognition():
    b = sounded(BASE, g1={"transcript_reused": True, "transcript_sha256": "x"})
    cmp, _ = audio_compare(sounded(BASE), b)
    assert REPEAT not in " ".join(cmp["warnings"]) and fired(cmp) == set()


def ranked_out(tmp_path, labels_over, edit=None):
    """``score_source`` of a ranked source in a planted folder: labels of VIDEO changed by
    ``labels_over``, the project's highlights.json changed by ``edit`` (a function of its dict)."""
    keeps = {"video": VIDEO, "keep": [[0, 10]], "skip": [[100, 110]]} | labels_over
    m = bench.load_manifest(
        write_manifest(tmp_path, [source("a", labels="k.json")], {"k.json": keeps})
    )
    project = tmp_path / "QxFolderH"
    write_highlights(project)
    if edit:
        doc = json.loads((project / "highlights.json").read_text(encoding="utf-8"))
        edit(doc)
        (project / "highlights.json").write_text(json.dumps(doc), encoding="utf-8")
    return bench.score_source(m.sources[0], project, 1, 7, 0.5)


def test_ranking_names_labels_of_another_file_without_a_name_or_path(tmp_path):
    """Labels of a video the project lacks: the fixed text, no video name, no folder."""
    out = ranked_out(tmp_path, {"video": "QxVideoH.mp4"})
    assert out["ranking"] is None
    assert out["errors"] == [
        "ranking: no candidates from the labelled source (labels for another file?)"
    ]
    assert "QxVideoH" not in json.dumps(out) and "QxFolderH" not in json.dumps(out)


def test_ranking_names_a_duration_mismatch_with_the_two_numbers_only(tmp_path):
    """Labels of another duration than the project's source: the fixed text with the seconds."""
    out = ranked_out(tmp_path, {"duration": 100})
    assert out["errors"] == [
        "ranking: the labels say 100.0 s but the project's source is 1000.0 s "
        "(labels for another file?)"
    ]
    assert "QxFolderH" not in json.dumps(out)


def test_ranking_of_any_other_error_is_its_type_only(tmp_path):
    """A malformed highlights.json the evaluation trips on: the type, no content."""

    def edit(doc):
        doc["sources"][0]["duration"] = "QxContentH"

    out = ranked_out(tmp_path, {}, edit)
    assert out["errors"] == ["ranking: could not be scored (ValueError)"]
    assert "QxContentH" not in json.dumps(out) and "QxFolderH" not in json.dumps(out)


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d.update(sources="QxContentH"),
        lambda d: d.update(sources=["QxContentH"]),
        lambda d: d.update(candidates="QxContentH"),
        lambda d: d.update(candidates=["QxContentH"]),
        lambda d: d.update(candidates=None),
        lambda d: d["candidates"][0].update(score="QxContentH"),
        lambda d: d["candidates"][0].update(start=None),
        lambda d: d["sources"][0].update(path=5),
    ],
)
def test_a_malformed_highlights_json_is_a_problem_line_not_a_crash(tmp_path, edit):
    """A highlights.json object with a wrong shape inside gives a ranking line (the type only)."""
    out = ranked_out(tmp_path, {}, edit)
    assert out["ranking"] is None
    (line,) = out["errors"]
    assert line.startswith("ranking: could not be scored (")
    assert "QxContentH" not in json.dumps(out) and "QxFolderH" not in json.dumps(out)


def test_a_ranking_error_logs_a_warning_only_for_an_unexpected_cause(tmp_path, caplog):
    """A generic error logs the traceback with the source id, an OwnText cause does not; the
    results hold neither."""

    def edit(doc):
        doc["sources"][0]["duration"] = "QxContentH"

    out = ranked_out(tmp_path, {}, edit)
    warned = [r for r in caplog.records if r.getMessage() == "a: ranking not scored"]
    assert len(warned) == 1 and warned[0].exc_info
    assert "QxContentH" not in json.dumps(out) and "QxFolderH" not in json.dumps(out)
    caplog.clear()
    ranked_out(tmp_path / "other", {"duration": 100})  # an OwnText cause
    assert not [r for r in caplog.records if "not scored" in r.getMessage()]


def test_a_ranking_ui_error_logs_a_warning_only_for_an_unexpected_cause(tmp_path, caplog):
    """The same for ranking_ui: a project without highlights.json warns, a duration mismatch not."""
    labels = {"video": VIDEO, "duration": 50.0, "keep": [(0.0, 10.0)], "skip": [],
              "reference": [], "holdout": False, "note": ""}  # fmt: skip
    src = bench.Source("a", tmp_path / VIDEO, "gameplay", "gameplay-kills", False, ui_labels=labels)
    empty = tmp_path / "QxFolderH"
    empty.mkdir()
    out = bench.score_source(src, empty, 10, 7, 0.5)
    assert [r.getMessage() for r in caplog.records] == ["a: ranking_ui not scored"]
    assert "QxFolderH" not in json.dumps(out)
    caplog.clear()
    write_highlights(tmp_path / "p")  # 1000 s: an OwnText mismatch
    bench.score_source(src, tmp_path / "p", 10, 7, 0.5)
    assert not [r for r in caplog.records if "not scored" in r.getMessage()]


def test_a_highlights_json_that_is_not_an_object_is_a_problem_line(tmp_path):
    """A highlights.json holding a list is a fixed problem line, not a crash."""
    project = tmp_path / "QxFolderH"
    project.mkdir()
    (project / "highlights.json").write_text('["QxContentH"]', encoding="utf-8")
    out = bench.score_source(planted_source(tmp_path), project, 1, 7, 0.5)
    assert "highlights.json: not readable (not a JSON object)" in out["errors"]
    assert "QxContentH" not in json.dumps(out) and "QxFolderH" not in json.dumps(out)


def test_the_own_texts_of_the_menu_and_kill_reads_are_kept(tmp_path):
    """No OCR stats and no events list: the bench's fixed texts reach the lines."""
    a, la = menu_source("a", menus_file())
    m = bench.load_manifest(write_manifest(tmp_path, [a], la))
    project = tmp_path / "QxFolderH"
    write_highlights(project)
    write_events(project, [], ocr=False)
    out = bench.score_source(m.sources[0], project, 1, 7, 0.5)
    assert out["errors"][0] == (
        "menus: events.json not readable (no OCR stats (stats.ocr): the HUD read did not run)"
    )
    (project / "events.json").write_text('{"events": "QxContentH"}', encoding="utf-8")
    out = bench.score_source(planted_source(tmp_path), project, 1, 7, 0.5)
    assert out["errors"][0] == "kills: events.json not readable (no events list)"
    assert "QxContentH" not in json.dumps(out) and "QxFolderH" not in json.dumps(out)
