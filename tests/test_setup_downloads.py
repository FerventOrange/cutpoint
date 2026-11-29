"""events/setup: verified downloads, PANNs mirrors (issues #30, #35) and the aesthetic head."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from conftest import messages, write
from cutpoint.events import paths as ev_paths
from cutpoint.events import setup


def write_bytes(path: Path, data: bytes) -> str:
    return write(path, data).as_uri()


def _panns_env(monkeypatch, tmp_path: Path, good: bytes, mirrors: tuple[str, ...]) -> Path:
    """Point the PANNs download at ``mirrors`` serving ``good``; returns the checkpoint path."""
    ckpt = tmp_path / "models" / "panns" / "ckpt.pth"
    monkeypatch.setattr(setup, "PANNS_CKPT_MIRRORS", mirrors)
    monkeypatch.setattr(setup, "PANNS_CKPT_SIZE", len(good))
    monkeypatch.setattr(setup, "PANNS_CKPT_SHA256", hashlib.sha256(good).hexdigest())
    labels = write_bytes(tmp_path / "srv" / "labels.csv", b"a,b\n")
    monkeypatch.setattr(setup, "PANNS_LABELS_URL", labels)
    monkeypatch.setattr(setup, "PANNS_LABELS_SIZE", 4)
    monkeypatch.setattr(setup, "PANNS_LABELS_SHA256", hashlib.sha256(b"a,b\n").hexdigest())
    monkeypatch.setattr(ev_paths, "panns_ckpt", lambda: ckpt)
    monkeypatch.setattr(ev_paths, "panns_labels", lambda: tmp_path / "models" / "panns" / "l.csv")
    return ckpt


# -- #35: downloads are verified ------------------------------------------------------------------


def test_corrupt_cached_archive_is_downloaded_again(tmp_path):
    data = b"payload-bytes" * 50
    url = write_bytes(tmp_path / "srv" / "a.bin", data)
    dst = tmp_path / "out" / "a.bin"
    dst.parent.mkdir()
    dst.write_bytes(b"X" * len(data))  # same size, corrupt content
    setup.download(url, dst, len(data), hashlib.sha256(data).hexdigest())
    assert dst.read_bytes() == data


def test_the_panns_labels_are_fetched_over_https_and_checked(tmp_path, monkeypatch):
    """A650: a changed label CSV (it fixes the class order) is refused, not installed."""
    assert setup.PANNS_LABELS_URL.startswith("https://")
    pinned = setup.PANNS_LABELS_SIZE, setup.PANNS_LABELS_SHA256
    good = b"good-checkpoint" * 20
    _panns_env(monkeypatch, tmp_path, good, (write_bytes(tmp_path / "srv" / "g.pth", good),))
    monkeypatch.delenv("CUTPOINT_PANNS_URL", raising=False)
    monkeypatch.setattr(setup, "PANNS_LABELS_SIZE", pinned[0])
    monkeypatch.setattr(setup, "PANNS_LABELS_SHA256", pinned[1])
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        setup.install_panns()
    assert not ev_paths.panns_labels().exists()


def test_the_silero_model_is_pinned_and_checked(tmp_path, monkeypatch):
    """A651: a tag URL, and a model of other content is downloaded again, then refused."""
    assert "/raw/v6.2.3/" in ev_paths.SILERO_URL and ev_paths.SILERO_URL.startswith("https://")
    dst = write(tmp_path / "models" / "silero" / "silero_vad.onnx", b"old model")
    served = b"X" * ev_paths.SILERO_SIZE  # right size, wrong content
    monkeypatch.setattr(ev_paths, "SILERO_URL", write_bytes(tmp_path / "srv" / "s.onnx", served))
    monkeypatch.setattr(ev_paths, "silero_vad", lambda: dst)
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        setup.install_voice()
    # F2: a bad download never removes the model there before (another size: not checked)
    assert dst.read_bytes() == b"old model"
    assert not dst.with_name(dst.name + ".part").exists()


def test_a_bad_download_keeps_the_file_there_before(tmp_path):
    """F2: the sha256 is checked on the .part file; the older file of another size stays."""
    url = write_bytes(tmp_path / "srv" / "new.bin", b"tampered")
    dst = write(tmp_path / "out" / "m.bin", b"older working model")
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        setup.download(url, dst, 8, hashlib.sha256(b"expected").hexdigest())
    assert dst.read_bytes() == b"older working model"
    assert not dst.with_name("m.bin.part").exists()


@pytest.mark.parametrize("served", ["missing", "bad_sha"])
def test_a_same_size_older_file_stays_when_the_new_download_fails(tmp_path, served):
    """Windows review W2: a file of the right size but another sha256 (an older release) is
    kept until a checked download replaces it."""
    good = b"new-model" * 10
    old = b"old-model" * 10  # same size
    dst = write(tmp_path / "out" / "m.bin", old)
    srv = tmp_path / "srv" / "m.bin"
    url = srv.as_uri() if served == "missing" else write_bytes(srv, b"bad-model" * 10)
    with pytest.raises((RuntimeError, OSError)):
        setup.download(url, dst, len(good), hashlib.sha256(good).hexdigest())
    assert dst.read_bytes() == old
    setup.download(write_bytes(srv, good), dst, len(good), hashlib.sha256(good).hexdigest())
    assert dst.read_bytes() == good


# -- #30: PANNs checkpoint mirrors ----------------------------------------------------------------


@pytest.mark.parametrize("first", ["missing", "wrong_sha", "slow"])
def test_install_panns_falls_back_to_next_mirror(tmp_path, monkeypatch, caplog, first):
    good = b"good-checkpoint" * 20
    srv = tmp_path / "srv"
    bad_url = (
        (srv / "gone.pth").as_uri()
        if first == "missing"
        else write_bytes(srv / "bad.pth", b"X" * len(good))  # right size, wrong content
    )
    if first == "slow":  # the first mirror is judged too slow, with part of the file written
        bad_url = write_bytes(srv / "slow.pth", good[:100])
        monkeypatch.setattr(setup, "SLOW_START_WINDOW", 0.0)
        monkeypatch.setattr(setup, "PANNS_MIN_RATE", float("inf"))
    good_url = write_bytes(srv / "good.pth", good)
    ckpt = _panns_env(monkeypatch, tmp_path, good, (bad_url, good_url))
    monkeypatch.delenv("CUTPOINT_PANNS_URL", raising=False)

    with caplog.at_level("INFO"):
        setup.install_panns()

    assert ckpt.read_bytes() == good
    # the user can see which mirror the checkpoint finally came from (#52); slow keeps its .part
    verb = "resuming" if first == "slow" else "downloading"
    assert f"{verb} {ckpt.name} from {good_url}" in caplog.text
    warnings = messages(caplog)
    assert len(warnings) == 1
    assert bad_url in warnings[0]
    assert good_url not in warnings[0]
    if first == "slow":  # the last mirror is exempt, so it still completes
        assert "too slow" in warnings[0]


@pytest.mark.parametrize(
    ("bad", "shown"),
    [
        ("http://[foo", "[foo"),
        ("https://user:TOKEN@[foo/x?t=SECRET", "[foo"),
        ("TOKEN@host/x?t=SECRET", "host"),  # no scheme: "unknown url type"
        ("file:https://user:TOKEN@host/x?t=SECRET", "host"),  # the file: branch of the redaction
    ],
    ids=["plain", "credentials", "no-scheme", "file-nested"],
)
def test_install_panns_malformed_env_url_is_a_failed_mirror(
    tmp_path, monkeypatch, caplog, bad, shown
):
    good = b"good-checkpoint" * 20
    srv = tmp_path / "srv"
    good_url = write_bytes(srv / "good.pth", good)
    ckpt = _panns_env(monkeypatch, tmp_path, good, (good_url,))
    monkeypatch.setenv("CUTPOINT_PANNS_URL", bad)

    with caplog.at_level("INFO"):
        setup.install_panns()

    assert ckpt.read_bytes() == good  # the next mirror served it
    warnings = messages(caplog)
    assert len(warnings) == 1
    assert shown in warnings[0]
    assert "token" not in caplog.text.lower()  # urllib lowercases the scheme in its text
    assert "secret" not in caplog.text.lower()


# -- the aesthetic head: .npz mirrors, the old pickled .pth removed --------------------------------


def test_install_visual_tries_aesthetic_mirrors_in_order_and_drops_old_pth(
    home, monkeypatch, caplog
):
    head = ev_paths.aesthetic_head()
    old = write(head.with_suffix(".pth"), b"pickled")
    old_part = write(head.with_name(head.with_suffix(".pth").name + ".part"), b"pick")
    tried: list[str] = []

    def fake_download(url, dst, size=None, sha256=None, min_rate=None):
        tried.append(url)
        assert (dst, size, sha256) == (head, setup.AESTHETIC_SIZE, setup.AESTHETIC_SHA256)
        if len(tried) == 1:
            raise OSError("mirror down")
        return write(dst, b"npz")

    monkeypatch.setattr(setup, "download", fake_download)
    # lite: the head is still downloaded before the torch check stops the component
    monkeypatch.setattr(setup.importlib.util, "find_spec", lambda name: None)
    with caplog.at_level("INFO"), pytest.raises(ModuleNotFoundError, match="torch"):
        setup.install_visual()

    assert tried == list(setup.AESTHETIC_MIRRORS)
    assert "huggingface.co/FerventOrange/cutpoint-models/" in tried[0]
    assert head.read_bytes() == b"npz"
    assert not old.exists() and not old_part.exists()
    assert len(messages(caplog)) == 1  # the failed first mirror


def test_install_visual_keeps_old_pth_when_every_mirror_fails(home, monkeypatch):
    head = ev_paths.aesthetic_head()
    old = write(head.with_suffix(".pth"), b"pickled")

    def fake_download(url, dst, *a, **k):
        raise OSError("mirror down")

    monkeypatch.setattr(setup, "download", fake_download)
    with pytest.raises(RuntimeError):
        setup.install_visual()
    assert old.exists()


# -- #1233: an interrupted download resumes ------------------------------------------------------


def test_an_interrupted_download_resumes_from_its_part_file(tmp_path, monkeypatch):
    """The .part survives a cut connection and the next run asks only for the rest."""
    data = bytes(range(256)) * 8
    dst = tmp_path / "out" / "m.bin"
    asked: list[str | None] = []

    class Answer:
        def __init__(self, body: bytes, status: int, cut: bool) -> None:
            self.chunks, self.status, self.cut = [body], status, cut
            self.headers = {"Content-Length": str(len(body))}

        def __enter__(self):
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def read1(self, _n: int) -> bytes:
            if self.chunks:
                return self.chunks.pop()
            if self.cut:
                raise ConnectionResetError("connection cut")
            return b""

    def urlopen(req, timeout):
        rng = req.get_header("Range")
        asked.append(rng)
        if rng is None:
            return Answer(data[:700], 200, cut=True)  # cut short after 700 bytes
        return Answer(data[int(rng.removeprefix("bytes=").rstrip("-")) :], 206, cut=False)

    monkeypatch.setattr(setup.urllib.request, "urlopen", urlopen)
    sha = hashlib.sha256(data).hexdigest()
    with pytest.raises(ConnectionResetError):
        setup.download("https://example.com/m.bin", dst, len(data), sha)
    assert not dst.exists() and dst.with_name("m.bin.part").read_bytes() == data[:700]
    setup.download("https://example.com/m.bin", dst, len(data), sha)
    assert asked == [None, "bytes=700-"]
    assert dst.read_bytes() == data and not dst.with_name("m.bin.part").exists()


# -- #1339: a complete .part left by a locked rename -----------------------------------------------


def _answer_416_then_serve(monkeypatch, data: bytes) -> list[str | None]:
    """urlopen fake: 416 to a Range request, the whole file otherwise."""
    asked: list[str | None] = []

    class Whole:
        status = 200

        def __init__(self) -> None:
            self.headers = {"Content-Length": str(len(data))}
            self.chunks = [data]

        def __enter__(self):
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def read1(self, _n: int) -> bytes:
            return self.chunks.pop() if self.chunks else b""

    def urlopen(req, timeout):
        asked.append(req.get_header("Range"))
        if req.get_header("Range"):
            raise setup.urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", {}, None)
        return Whole()

    monkeypatch.setattr(setup.urllib.request, "urlopen", urlopen)
    return asked


@pytest.mark.parametrize("sha_known", [True, False])
@pytest.mark.parametrize("size_known", [True, False])
def test_a_complete_good_part_is_renamed_without_a_new_download(
    tmp_path, monkeypatch, size_known, sha_known
):
    data = bytes(range(256)) * 4
    dst = tmp_path / "out" / "m.bin"
    write(dst.with_name("m.bin.part"), data)
    asked = _answer_416_then_serve(monkeypatch, data)
    sha = hashlib.sha256(data).hexdigest() if sha_known else None
    setup.download("https://example.com/m.bin", dst, len(data) if size_known else None, sha)
    if size_known or sha_known:
        assert dst.read_bytes() == data
        assert asked == ([] if size_known else ["bytes=1024-"])
    else:  # nothing to check it by: a 416 drops it and the file is fetched whole
        assert dst.read_bytes() == data
        assert asked == ["bytes=1024-", None]
    assert not dst.with_name("m.bin.part").exists()


@pytest.mark.parametrize("size_known", [True, False])
def test_a_complete_bad_part_is_downloaded_again_not_stuck(tmp_path, monkeypatch, size_known):
    data = bytes(range(256)) * 4
    dst = tmp_path / "out" / "m.bin"
    write(dst.with_name("m.bin.part"), b"\x00" * len(data))
    asked = _answer_416_then_serve(monkeypatch, data)
    setup.download(
        "https://example.com/m.bin",
        dst,
        len(data) if size_known else None,
        hashlib.sha256(data).hexdigest(),
    )
    assert dst.read_bytes() == data and not dst.with_name("m.bin.part").exists()
    assert asked == ([None] if size_known else ["bytes=1024-", None])


def test_a_dropped_complete_bad_part_is_not_retried_as_a_resume(tmp_path, monkeypatch, caplog):
    """The full-size wrong .part is dropped by download() itself: its mirror fails once, with
    no "restarting" retry, and the next mirror serves the file."""
    good = b"good-checkpoint" * 20
    srv = tmp_path / "srv"
    bad_url = write_bytes(srv / "bad.pth", b"X" * len(good))
    good_url = write_bytes(srv / "good.pth", good)
    dst = tmp_path / "out" / "ckpt.pth"
    write(dst.with_name("ckpt.pth.part"), b"Y" * len(good))
    asked: list[str] = []
    real = setup.urllib.request.urlopen

    def counting(req, timeout):
        asked.append(req.full_url)
        return real(req, timeout=timeout)

    monkeypatch.setattr(setup.urllib.request, "urlopen", counting)
    with caplog.at_level("INFO"):
        setup._download_mirrors(
            [bad_url, good_url], dst, len(good), hashlib.sha256(good).hexdigest()
        )
    assert dst.read_bytes() == good
    assert asked == [bad_url, good_url]
    assert "restarting" not in caplog.text
