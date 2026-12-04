"""``scripts/dialogue_noise.py``, the dialogue sampling bench (#1454): the matching, the summary,
the sampling override and a whole run, on synthetic stretches and a fake model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import load_script
from cutpoint.events import dialogue

pytestmark = pytest.mark.script
dn = load_script("dialogue_noise")

A = r"D:\Videos\Stream-A.mp4"
B = r"D:\Videos\Stream-B.mp4"


def st(start: float, end: float, source: str = A, title: str = "Made Up Bit") -> dict:
    return {"source": source, "start": start, "end": end, "title": title}


# --------------------------------------------------------------------------- matching
def test_two_stretches_are_the_same_when_they_overlap_half_the_shorter():
    assert dn.same(st(0, 40), st(10, 30))  # inside
    assert dn.same(st(0, 40), st(20, 60))  # 20 of 40
    assert not dn.same(st(0, 40), st(25, 65))  # 15 of 40
    assert not dn.same(st(0, 40), st(40, 80))  # touching
    assert not dn.same(st(0, 40), st(0, 40, source=B))  # another source


def test_jaccard_pairs_stretches_one_to_one():
    assert dn.jaccard([], []) == 1.0
    assert dn.jaccard([st(0, 40)], []) == 0.0
    assert dn.jaccard([st(0, 40), st(100, 130)], [st(2, 41), st(101, 130)]) == 1.0
    # two halves of one stretch: only one of them pairs with it
    assert dn.jaccard([st(0, 30), st(30, 60)], [st(0, 60)]) == pytest.approx(1 / 2)
    assert dn.jaccard([st(0, 40)], [st(0, 40), st(500, 540)]) == pytest.approx(1 / 2)


def test_the_summary_tells_stable_stretches_from_noisy_ones():
    runs = [
        [st(0, 40), st(100, 140), st(300, 330, B)],
        [st(1, 41), st(102, 140)],
        [st(0, 39), st(700, 760)],
    ]
    s = dn.summarize(runs, failed=1)
    assert s["runs"] == 3 and s["counts"] == [3, 2, 2]
    assert s["count_mean"] == pytest.approx(7 / 3, abs=1e-3)
    assert s["count_var"] == pytest.approx(2 / 9, abs=1e-3)
    assert [(r["start"], r["runs"]) for r in s["every"]] == [(0, 3)]
    assert [(r["source"], r["start"], r["runs"]) for r in s["some"]] == [
        (A, 100, 2),
        (A, 700, 1),
        (B, 300, 1),
    ]
    # pairs: (0,1) 2 of 3, (0,2) 1 of 4, (1,2) 1 of 3
    assert s["jaccard_mean"] == pytest.approx((2 / 3 + 1 / 4 + 1 / 3) / 3, abs=1e-3)
    assert s["jaccard_min"] == pytest.approx(0.25)
    assert s["failed"] == 1


def test_one_run_has_no_pairwise_overlap():
    s = dn.summarize([[st(0, 40)]])
    assert s["jaccard_mean"] is None and s["count_var"] == 0.0 and len(s["every"]) == 1


def test_the_report_and_compare_show_each_setting():
    docs = [
        {"setting": name, "temperature": t, "seed": seed, "model": "m", "project": "p",
         "summary": dn.summarize(runs)}
        for name, t, seed, runs in [
            ("baseline", 0.2, None, [[st(0, 40)], [st(300, 340)]]),
            ("fixed", 0.0, 42, [[st(0, 40)], [st(0, 40)]]),
        ]
    ]  # fmt: skip
    text = dn.report(docs[0])
    assert "baseline (temperature 0.2, no seed)" in text and "1/2" in text
    table = dn.compare(docs)
    assert "jaccard mean" in table and "0.0" in table and "1.0" in table
    assert "WARNING" not in table


# --------------------------------------------------------------------------- the sampling
class FakeRater:
    url, host, model, digest = "http://127.0.0.1:11434", "127.0.0.1:11434", "m", ""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def available(self) -> bool:
        return True

    def ask_json(self, prompt: str, **kw) -> dict:
        self.calls.append(kw)
        return {"moments": []}

    def unload(self) -> None:
        pass


@pytest.mark.parametrize(("setting", "want"), [("baseline", (0.2, None)), ("fixed", (0.0, 42))])
def test_the_setting_reaches_the_ollama_request_and_is_restored(setting, want):
    rater = FakeRater()
    backend = dialogue._local_backend(rater)
    with dn.sampling(setting):
        backend.ask("read this")
    backend.ask("read this")  # after the block: the production values
    assert [(c["temperature"], c["seed"]) for c in rater.calls] == [want, (0.0, 42)]
    assert dialogue._cache_path is not None and dialogue._cache_path.__name__ == "_cache_path"


def test_every_run_asks_the_model_again(tmp_path, monkeypatch):
    """A whole bench run on a synthetic project: no dialogue cache, every run is read."""
    src = tmp_path / "talk.mp4"
    project = tmp_path / "proj"
    project.mkdir()
    hl = {"settings": {"context": "made-up context"}, "sources": [{"path": str(src)}]}
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    segments = [{"start": i * 10.0, "end": i * 10.0 + 8, "text": f"line {i}"} for i in range(6)]
    monkeypatch.setattr(dn, "source_segments", lambda *_a, **_k: [dict(s) for s in segments])
    asked: list[str] = []

    def ask(prompt: str) -> dict:
        asked.append(prompt)
        n = len(asked)  # the stretch moves from run to run
        return {"moments": [{"title": "Made Up Bit", "what_happens": "x", "first_line": n % 2,
                             "last_line": 3, "kind": "funny", "rating": 6}]}  # fmt: skip

    backend = dialogue.Backend("local", "m", "ollama@h:m", ask)
    monkeypatch.setattr(dn, "choose_ollama", lambda *_a: backend)
    monkeypatch.setattr(dialogue.cache, "save_json", lambda *_a, **_k: pytest.fail("cached"))
    out = tmp_path / "fixed.json"
    assert dn.main([str(project), "--setting", "fixed", "--runs", "3", "--out", str(out)]) == 0
    doc = json.loads(out.read_text("utf-8"))
    assert len(asked) == 3 and all("made-up context" in p for p in asked)
    assert doc["setting"] == "fixed" and doc["temperature"] == 0.0 and doc["seed"] == 42
    assert [len(r["stretches"]) for r in doc["runs"]] == [1, 1, 1]
    assert doc["runs"][0]["stretches"][0] == {
        "source": str(src), "start": 10.0, "end": 38.0, "title": "Made Up Bit"
    }  # fmt: skip
    assert doc["summary"]["runs"] == 3 and doc["summary"]["counts"] == [1, 1, 1]


def test_a_dry_run_asks_no_model(tmp_path, monkeypatch, capsys):
    project = tmp_path / "proj"
    project.mkdir()
    hl = {"settings": {}, "sources": [{"path": str(tmp_path / "talk.mp4")}]}
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    seg = [{"start": 0.0, "end": 5.0, "text": "hello"}]
    monkeypatch.setattr(dn, "source_segments", lambda *_a, **_k: seg)
    monkeypatch.setattr(dn, "choose_ollama", lambda *_a: pytest.fail("asked a model"))
    assert dn.main([str(project), "--dry-run"]) == 0
    assert "1 transcript lines, 1 piece(s)" in capsys.readouterr().out


def test_compare_reads_out_files(tmp_path, capsys):
    paths = []
    for name in ("baseline", "fixed"):
        doc = {"setting": name, "temperature": 0.0, "seed": None, "model": "m", "project": "p",
               "summary": dn.summarize([[st(0, 40)], [st(0, 40)]])}  # fmt: skip
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        paths.append(str(p))
    assert dn.main(["--compare", *paths]) == 0
    assert "pairwise overlap" in capsys.readouterr().out


def test_a_project_without_transcripts_is_an_error(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    hl = {"settings": {}, "sources": [{"path": str(Path(tmp_path, "x.mp4"))}]}
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    monkeypatch.setattr(dn, "source_segments", lambda *_a, **_k: None)
    assert dn.main([str(project), "--out", str(tmp_path / "o.json")]) == 1


def _bench_project(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    hl = {"settings": {}, "sources": [{"path": str(tmp_path / "talk.mp4")}]}
    (project / "highlights.json").write_text(json.dumps(hl), encoding="utf-8")
    segments = [{"start": 0.0, "end": 8.0, "text": "line"}]
    monkeypatch.setattr(dn, "source_segments", lambda *_a, **_k: [dict(s) for s in segments])
    monkeypatch.setattr(
        dn, "choose_ollama", lambda *_a: pytest.fail("asked a model before the --out check")
    )
    return project


def test_a_missing_out_folder_is_refused_before_any_run(tmp_path, monkeypatch, capsys):
    project = _bench_project(tmp_path, monkeypatch)
    out = tmp_path / "nope" / "o.json"
    with pytest.raises(SystemExit) as exc:
        dn.main([str(project), "--out", str(out)])
    assert exc.value.code == 2 and "does not exist" in capsys.readouterr().err


def test_an_existing_out_file_is_kept_without_force(tmp_path, monkeypatch, capsys):
    project = _bench_project(tmp_path, monkeypatch)
    out = tmp_path / "o.json"
    out.write_text("old", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        dn.main([str(project), "--out", str(out)])
    assert exc.value.code == 2 and "--force" in capsys.readouterr().err
    assert out.read_text("utf-8") == "old"
