"""Whisper loads from local files first: no Hub request with the model cached (#651).

Fakes only: a fake ``faster_whisper`` (no ctranslate2, no weights) over the real
huggingface_hub cache lookup, with every socket call patched to raise.
"""

from __future__ import annotations

import logging
import socket
import sys
import types
from pathlib import Path

import httpx2
import pytest
from huggingface_hub import constants as hf_constants
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError, IncompleteSnapshotError, OfflineModeIsEnabled
from huggingface_hub.utils import LocalEntryNotFoundError

from conftest import envelope, messages, write
from cutpoint import cache, cli, transcribe
from cutpoint.errors import LowMemoryError
from cutpoint.events import setup

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def repo_id(name: str) -> str:
    return name if "/" in name else f"Systran/faster-whisper-{name}"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any connection attempt fails the test."""

    def refuse(*_a, **_k):
        raise AssertionError("network access")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def hf_cache(tmp_path, monkeypatch) -> Path:
    cache = tmp_path / "hf"
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(cache))
    return cache


def cache_model(cache: Path, name: str) -> Path:
    """A cached snapshot of ``name`` as huggingface_hub lays it out."""
    folder = cache / f"models--{repo_id(name).replace('/', '--')}"
    write(folder / "refs" / "main", COMMIT)
    snap = folder / "snapshots" / COMMIT
    for f in ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"):
        write(snap / f)
    return snap


class Fakes:
    """A fake faster_whisper: WhisperModel resolves the model as the real one does (a folder
    as is, else the Hub cache); a download (``local_files_only`` False) is only recorded."""

    def __init__(self, tmp_path: Path) -> None:
        self.loads: list[dict] = []  # WhisperModel(...) calls
        self.downloads: list[str] = []  # names fetched with the Hub allowed
        self.download_error: Exception | None = None
        self.load_error: Exception | None = None
        self.fail_on: set[str] = set()  # devices whose decode raises a CUDA error
        # what reaches the boundary, in order: ("load", device), ("seed", n), ("decode", device)
        self.events: list[tuple[str, object]] = []
        self.root = tmp_path / "downloaded"

    def download_model(self, name: str, local_files_only: bool = False, **_kw) -> str:
        if local_files_only:  # the real cache lookup, which never touches the network
            return snapshot_download(repo_id(name), local_files_only=True)
        self.downloads.append(name)
        if self.download_error is not None:
            raise self.download_error
        return str(self.root / name)

    def module(self) -> types.ModuleType:
        fakes = self

        class WhisperModel:
            def __init__(
                self, name, device="auto", compute_type="default", local_files_only=False, **kw
            ):
                call = {"name": name, "device": device, "local_files_only": local_files_only}
                fakes.loads.append(call)
                if fakes.load_error is not None:
                    raise fakes.load_error
                path = Path(name)
                call["path"] = (
                    str(path)
                    if path.is_dir()
                    else fakes.download_model(name, local_files_only=local_files_only)
                )
                self.device = device
                fakes.events.append(("load", device))

            def transcribe(self, _audio, **_kw):
                def segments():  # lazy, as faster-whisper's: decoding starts at the first draw
                    fakes.events.append(("decode", self.device))
                    if self.device in fakes.fail_on:
                        raise RuntimeError("Library cublas64_12.dll is not found")
                    yield types.SimpleNamespace(
                        start=0.0,
                        end=1.0,
                        text=" hi",
                        avg_logprob=-0.1,
                        no_speech_prob=0.0,
                        compression_ratio=1.0,
                        words=[],
                    )

                return segments(), types.SimpleNamespace(duration=1.0)

        mod = types.ModuleType("faster_whisper")
        mod.WhisperModel = WhisperModel
        utils = types.ModuleType("faster_whisper.utils")
        utils.download_model = self.download_model
        mod.utils = utils
        return mod


@pytest.fixture
def fakes(tmp_path, monkeypatch, hf_cache) -> Fakes:
    f = Fakes(tmp_path)
    mod = f.module()
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", mod.utils)
    seed = types.SimpleNamespace(set_random_seed=lambda n: f.events.append(("seed", n)))
    monkeypatch.setitem(sys.modules, "ctranslate2", seed)
    monkeypatch.setattr(transcribe, "cuda_available", lambda: False)
    monkeypatch.setattr(transcribe, "load_wav", lambda _p: None)
    return f


def info(caplog) -> list[str]:
    return messages(caplog, "INFO", transcribe.logger.name)


# ------------------------------------------------------------------------------ loads
def test_cached_model_loads_local_only_without_network(fakes, hf_cache, caplog):
    snap = cache_model(hf_cache, "small")
    with caplog.at_level(logging.INFO, logger=transcribe.logger.name):
        transcribe.Transcriber()._load()
    assert fakes.loads == [
        {"name": "small", "device": "cpu", "local_files_only": True, "path": str(snap)}
    ]
    assert fakes.downloads == []
    assert not any("Downloading" in m for m in info(caplog))


def test_missing_model_is_downloaded_once_with_an_info_line(fakes, caplog):
    with caplog.at_level(logging.INFO, logger=transcribe.logger.name):
        transcribe.Transcriber()._load()
    assert [c["local_files_only"] for c in fakes.loads] == [True, False]
    assert fakes.downloads == ["small"]
    assert (
        "Downloading Whisper small (~480 MB) on first use "
        "(cutpoint setup --only whisper fetches it ahead of time)"
    ) in info(caplog)


def test_partial_cache_is_completed_by_one_download(fakes, hf_cache, monkeypatch):
    def incomplete(*_a, **_k):  # what huggingface_hub raises for a partly downloaded snapshot
        from huggingface_hub.errors import IncompleteSnapshotError  # noqa: PLC0415

        raise IncompleteSnapshotError("1 file(s) are missing (model.bin)", snapshot_path="x")

    monkeypatch.setattr(sys.modules[__name__], "snapshot_download", incomplete)
    transcribe.Transcriber()._load()
    assert [c["local_files_only"] for c in fakes.loads] == [True, False]
    assert fakes.downloads == ["small"]


def test_other_model_name_names_its_setup_command(fakes, caplog):
    with caplog.at_level(logging.INFO, logger=transcribe.logger.name):
        transcribe.Transcriber(model="org/custom-ct2")._load()
    assert fakes.downloads == ["org/custom-ct2"]
    assert (
        "Downloading Whisper org/custom-ct2 on first use (cutpoint setup --only whisper "
        "--whisper-model org/custom-ct2 fetches it ahead of time)"
    ) in info(caplog)


def test_failed_download_is_raised_not_retried(fakes):
    fakes.download_error = LocalEntryNotFoundError("offline")
    with pytest.raises(transcribe.ModelMissingError):
        transcribe.Transcriber()._load()
    assert len(fakes.loads) == 2 and fakes.downloads == ["small"]


def caused_by(error: Exception, cause: BaseException | None) -> Exception:
    """``error`` raised ``from cause``, as huggingface_hub's snapshot_download does."""
    error.__cause__ = cause
    return error


def http_answer(status: int) -> HfHubHTTPError:
    request = httpx2.Request("GET", "http://hub.invalid/api/models/x")
    return HfHubHTTPError(f"{status} answer", response=httpx2.Response(status, request=request))


OFFLINE_TEXT = (
    "Whisper small (~480 MB) is not downloaded and Hugging Face offline mode is on: "
    "turn it off (HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE) and run `cutpoint setup --only whisper`"
)
FAILED_TEXT = (
    "The download of Whisper small (~480 MB) failed (no connection to the model host): "
    "`cutpoint setup --only whisper` fetches it when online"
)
PARTIAL = "1 file(s) are missing (model.bin)"  # IncompleteSnapshotError's text, as the library's


@pytest.mark.parametrize(
    ("offline", "error", "text"),
    [
        (
            True,
            caused_by(LocalEntryNotFoundError("Cannot find"), OfflineModeIsEnabled("x")),
            OFFLINE_TEXT,
        ),
        (False, LocalEntryNotFoundError("An error happened"), FAILED_TEXT),
        (
            False,
            caused_by(LocalEntryNotFoundError("Got: ConnectError"), httpx2.ConnectError("refused")),
            FAILED_TEXT,
        ),
        (
            False,
            caused_by(LocalEntryNotFoundError("Got: ReadTimeout"), httpx2.ReadTimeout("slow")),
            FAILED_TEXT,
        ),
        (  # a partial cache on the download call
            False,
            caused_by(
                IncompleteSnapshotError(PARTIAL, snapshot_path="x"), httpx2.ConnectError("x")
            ),
            FAILED_TEXT,
        ),
        (False, IncompleteSnapshotError(PARTIAL, snapshot_path="x"), FAILED_TEXT),
    ],
)
def test_missing_model_error_names_the_model_and_the_command_not_the_library_text(
    fakes, monkeypatch, caplog, offline, error, text
):
    """#2181: analyze without the Whisper model and without network showed the download
    library's raw text. A partial cache fails the same way (IncompleteSnapshotError rows)."""
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", offline)
    fakes.download_error = error
    with (
        caplog.at_level(logging.DEBUG, logger=transcribe.logger.name),
        pytest.raises(transcribe.ModelMissingError) as exc,
    ):
        transcribe.Transcriber()._load()
    assert str(exc.value) == text
    assert str(error) not in str(exc.value) and str(error) in caplog.text  # DEBUG only


@pytest.mark.parametrize(
    "error",
    [
        caused_by(LocalEntryNotFoundError("Got: HfHubHTTPError: 503"), http_answer(503)),
        caused_by(LocalEntryNotFoundError("Got: HfHubHTTPError: 429"), http_answer(429)),
        caused_by(IncompleteSnapshotError(PARTIAL, snapshot_path="x"), http_answer(503)),
    ],
)
def test_an_answer_of_the_model_host_keeps_the_librarys_error(fakes, error):
    """The host answered (429, 5xx): not "no connection"; the same error object is raised."""
    fakes.download_error = error
    with pytest.raises(LocalEntryNotFoundError) as exc:
        transcribe.Transcriber()._load()
    assert exc.value is error and not isinstance(error, transcribe.ModelMissingError)


@pytest.fixture
def no_httpx2(monkeypatch):
    """``import httpx2`` fails, as with a huggingface_hub that does not bring it."""
    monkeypatch.setitem(sys.modules, "httpx2", None)


def test_a_present_model_loads_without_httpx2(fakes, hf_cache, no_httpx2):
    snap = cache_model(hf_cache, "small")
    transcribe.Transcriber()._load()
    assert fakes.loads == [
        {"name": "small", "device": "cpu", "local_files_only": True, "path": str(snap)}
    ]


@pytest.mark.parametrize(
    "error",
    [
        LocalEntryNotFoundError("no cause"),
        caused_by(LocalEntryNotFoundError("offline"), OfflineModeIsEnabled("x")),
    ],
)
def test_an_absent_model_without_httpx2_still_gets_the_new_message(fakes, no_httpx2, error):
    fakes.download_error = error
    with pytest.raises(transcribe.ModelMissingError, match="Whisper small"):
        transcribe.Transcriber()._load()


def test_an_unknown_connection_error_without_httpx2_is_raised_as_it_is(fakes, no_httpx2):
    error = caused_by(LocalEntryNotFoundError("Got: ConnectError"), ConnectionError("x"))
    fakes.download_error = error
    with pytest.raises(LocalEntryNotFoundError) as exc:
        transcribe.Transcriber()._load()
    assert exc.value is error and not isinstance(error, transcribe.ModelMissingError)


def test_a_connection_reset_on_cuda_still_falls_back_to_the_cpu(fakes, monkeypatch, tmp_path):
    """As on main: Transcriber.transcribe sends any OSError that is not a huggingface_hub
    error through the CUDA to CPU fallback; the load does not turn it into ModelMissingError."""
    monkeypatch.setattr(transcribe, "cuda_available", lambda: True)
    fakes.load_error = ConnectionResetError("reset")
    with pytest.raises(ConnectionResetError):
        transcribe.Transcriber().transcribe(tmp_path / "a.wav")
    assert [c["device"] for c in fakes.loads] == ["cuda", "cpu"]  # the CPU retry happened


def test_the_cpu_fallback_load_says_the_same(fakes, monkeypatch):
    """The CPU fallback loads through the same helper: a missing model is named there too."""
    fakes.download_error = LocalEntryNotFoundError("offline")
    tr = transcribe.Transcriber(model="small")
    tr._fallback_to_cpu(RuntimeError("Library cublas64_12.dll is not found"))
    with pytest.raises(transcribe.ModelMissingError, match=r"`cutpoint setup --only whisper`"):
        tr._load()


def test_the_error_line_and_the_json_error_carry_the_same_text(
    fakes, home, monkeypatch, capsys, caplog
):
    """analyze --json: error.message is the ERROR line, code not_found."""
    import cutpoint.analyze as analyze_module  # noqa: PLC0415

    monkeypatch.setattr(
        analyze_module, "analyze", lambda *_a, **_k: transcribe.Transcriber().load()
    )
    fakes.download_error = LocalEntryNotFoundError("offline")
    assert cli.main(["analyze", "clip.mp4", "--json", "--model", "small"]) == 1
    error = envelope(capsys.readouterr().out)["error"]
    assert error["code"] == "not_found"
    assert messages(caplog, "ERROR") == [error["message"]]
    assert "Whisper small" in error["message"] and "cutpoint setup" in error["message"]


def test_corrupt_model_is_raised_without_a_download(fakes, hf_cache):
    cache_model(hf_cache, "small")
    fakes.load_error = RuntimeError("Unable to open file 'model.bin'")
    with pytest.raises(RuntimeError, match=r"model\.bin"):
        transcribe.Transcriber()._load()
    assert len(fakes.loads) == 1 and fakes.downloads == []


def test_model_folder_loads_as_given(fakes, tmp_path):
    folder = write(tmp_path / "my-model" / "model.bin").parent
    transcribe.Transcriber(model=str(folder))._load()
    assert fakes.loads == [
        {"name": str(folder), "device": "cpu", "local_files_only": True, "path": str(folder)}
    ]
    assert fakes.downloads == []


# ------------------------------------------------------------------------------ CPU fallback
def test_cpu_fallback_loads_local_only(fakes, hf_cache, monkeypatch, tmp_path):
    monkeypatch.setattr(transcribe, "cuda_available", lambda: True)
    cache_model(hf_cache, "medium")
    cache_model(hf_cache, "small")  # without --model the CPU fallback runs small (#712)
    fakes.fail_on = {"cuda"}
    tr = transcribe.Transcriber()
    assert [s["text"] for s in tr.transcribe(tmp_path / "a.wav")] == ["hi"]
    assert [(c["name"], c["device"], c["local_files_only"]) for c in fakes.loads] == [
        ("medium", "cuda", True),
        ("small", "cpu", True),
    ]
    assert fakes.downloads == [] and tr.device == "cpu"


def test_a_bad_wav_is_no_cuda_failure(fakes, monkeypatch, tmp_path):
    monkeypatch.setattr(transcribe, "cuda_available", lambda: True)

    def broken(_path):
        raise OSError("cannot read the WAV")

    monkeypatch.setattr(transcribe, "load_wav", broken)
    tr = transcribe.Transcriber()
    with pytest.raises(OSError, match="cannot read"):
        tr.transcribe(tmp_path / "a.wav")
    assert tr.device == "cuda" and tr._want == "cuda" and tr.fallback_reason is None
    assert fakes.loads == []  # no model loaded, no CPU retry


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("CUDA failed with error out of memory", "memory"),
        ("CUDA failed to allocate 2 GB", "memory"),
        ("cuBLAS failed with status CUBLAS_STATUS_ALLOC_FAILED", "memory"),
        ("CUDA driver version is insufficient", "cuda_error"),
    ],
)
def test_the_cpu_fallback_reason_tells_memory_from_a_cuda_error(fakes, text, reason):
    tr = transcribe.Transcriber()
    tr._fallback_to_cpu(RuntimeError(text))
    assert tr.fallback_reason == reason and tr.device == tr._want == "cpu"


@pytest.mark.parametrize("cuda", [False, True])
def test_whisper_out_of_memory_on_the_cpu_is_low_memory(fakes, monkeypatch, tmp_path, cuda):
    """#1498: Whisper short of memory on the CPU (also after the CUDA fallback) stops the run as
    low_memory, not as a bug."""
    monkeypatch.setattr(transcribe, "cuda_available", lambda: cuda)
    tr = transcribe.Transcriber()

    def short(*_a):
        raise RuntimeError("Failed to allocate memory for requested buffer")

    monkeypatch.setattr(tr, "_run", short)
    with pytest.raises(LowMemoryError, match="Out of memory in Whisper"):
        tr.transcribe(tmp_path / "a.wav")


def test_a_cublas_alloc_failure_is_not_a_missing_library(fakes, caplog):
    tr = transcribe.Transcriber()
    with caplog.at_level(logging.WARNING, logger=transcribe.logger.name):
        tr._fallback_to_cpu(RuntimeError("cuBLAS failed with status CUBLAS_STATUS_ALLOC_FAILED"))
    assert "libraries" not in caplog.text and "CUDA transcription failed" in caplog.text


def test_hub_failure_on_cuda_does_not_retry_on_the_cpu(fakes, monkeypatch, tmp_path):
    monkeypatch.setattr(transcribe, "cuda_available", lambda: True)
    fakes.download_error = LocalEntryNotFoundError("offline")
    with pytest.raises(transcribe.ModelMissingError, match="Whisper medium"):
        transcribe.Transcriber().transcribe(tmp_path / "a.wav")
    assert [c["device"] for c in fakes.loads] == ["cuda", "cuda"]
    assert fakes.downloads == ["medium"]


# ------------------------------------------------------------------------------ seed (#2081)
SEED = ("seed", transcribe._SEED)


@pytest.mark.parametrize(
    ("cuda", "fail_on", "events"),
    [
        (False, set(), [("load", "cpu"), SEED, ("decode", "cpu")]),
        (True, set(), [("load", "cuda"), SEED, ("decode", "cuda")]),
        (  # the CPU retry of a failed GPU decode: a fresh model, seeded again, no extra reload
            True,
            {"cuda"},
            [("load", "cuda"), SEED, ("decode", "cuda"), ("load", "cpu"), SEED, ("decode", "cpu")],
        ),
    ],
)
def test_the_sampling_is_seeded_before_the_first_segment(
    fakes, monkeypatch, tmp_path, cuda, fail_on, events
):
    monkeypatch.setattr(transcribe, "cuda_available", lambda: cuda)
    fakes.fail_on = fail_on
    assert [s["text"] for s in transcribe.Transcriber().transcribe(tmp_path / "a.wav")] == ["hi"]
    assert fakes.events == events


def test_each_recording_is_transcribed_by_a_freshly_seeded_model(fakes, monkeypatch, tmp_path):
    """#2081: the same recording got a different transcript on each fresh analysis, as the
    sampling of a retried window was unseeded and a loaded model's decoding thread keeps its
    generator: every recording transcribed gets a fresh model seeded alike, and a cached one
    in between does not reload it."""
    from cutpoint.analyze import _transcript  # noqa: PLC0415

    tr = transcribe.Transcriber()
    a, cached, b = (write(tmp_path / n / "audio16k.wav").parent for n in ("a", "c", "b"))
    cache.save_json(cached / transcribe.transcript_name(tr.model_name), [])
    for cdir in (a, cached, b):
        _transcript(cdir / "audio16k.wav", cdir, tr)
    one = [("load", "cpu"), SEED, ("decode", "cpu")]
    assert fakes.events == one + one
    tr.transcribe(tmp_path / "a" / "audio16k.wav")  # the same recording again: the same start
    assert fakes.events == one * 3


def test_a_memory_refusal_at_the_reload_stops_like_one_at_the_first_load(
    fakes, monkeypatch, tmp_path
):
    tr = transcribe.Transcriber()
    tr.transcribe(tmp_path / "a.wav")

    def short(*_a, **_k):
        raise LowMemoryError("not enough memory", "1 GB free")

    monkeypatch.setattr(transcribe.memguard, "device_for", short)
    with pytest.raises(LowMemoryError):
        tr.transcribe(tmp_path / "b.wav")
    assert tr._model is None  # nothing half-loaded, and no CPU retry loaded
    assert [e for e in fakes.events if e[0] == "load"] == [("load", "cpu")]


@pytest.mark.parametrize("ct2", [types.SimpleNamespace(), None])  # too old to seed / missing
def test_a_ctranslate2_that_cannot_seed_still_transcribes(fakes, monkeypatch, tmp_path, ct2):
    monkeypatch.setitem(sys.modules, "ctranslate2", ct2)
    assert [s["text"] for s in transcribe.Transcriber().transcribe(tmp_path / "a.wav")] == ["hi"]
    assert fakes.events == [("load", "cpu"), ("decode", "cpu")]


# ------------------------------------------------------------------------------ setup
@pytest.mark.parametrize(("cuda", "want"), [(True, "medium"), (False, "small")])
def test_setup_whisper_downloads_the_device_default(fakes, monkeypatch, cuda, want):
    monkeypatch.setattr(transcribe, "cuda_available", lambda: cuda)
    assert cli.main(["setup", "--only", "whisper"]) == 0
    assert fakes.downloads == [want]


def test_setup_whisper_model_option(fakes):
    assert cli.main(["setup", "--only", "whisper", "--whisper-model", "large-v3"]) == 0
    assert fakes.downloads == ["large-v3"]


def test_setup_default_includes_whisper():
    assert "whisper" in setup.COMPONENTS
    ap = cli.build_parser()
    assert "whisper" in ap.parse_args(["setup"]).only


def test_setup_whisper_needs_no_torch(fakes, monkeypatch):
    """Cutpoint lite: no torch or other events modules."""
    for name in setup.EVENTS_MODULES:
        monkeypatch.setitem(sys.modules, name, None)  # import raises ImportError
    assert cli.main(["setup", "--only", "whisper"]) == 0
    assert fakes.downloads == ["small"]


@pytest.mark.parametrize("cached", [True, False], ids=["found", "downloaded"])
def test_setup_json_reports_the_whisper_model(fakes, hf_cache, capsys, cached):
    if cached:
        cache_model(hf_cache, "small")
    assert cli.main(["setup", "--only", "whisper", "--json"]) == 0
    doc = envelope(capsys.readouterr().out)
    assert doc["ok"] is True
    # the fake download returns its own folder: setup reports the path fetch_model gave
    assert doc["outputs"]["components"] == {
        "whisper": {
            "model": "small",
            "path": str(fakes.root / "small"),
            "status": "found" if cached else "downloaded",
        }
    }
    assert fakes.downloads == ["small"]  # setup may refresh a cached model


def test_setup_json_failed_whisper_step_is_missing(fakes, capsys):
    fakes.download_error = LocalEntryNotFoundError("offline")
    assert cli.main(["setup", "--only", "whisper", "--json"]) == 1
    doc = envelope(capsys.readouterr().out)
    assert doc["ok"] is False
    assert doc["outputs"]["components"]["whisper"] == {
        "model": None,
        "path": None,
        "status": "missing",
    }


def test_setup_whisper_model_without_whisper_component_is_bad_args(fakes, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["setup", "--only", "voice", "--whisper-model", "large-v3", "--json"])
    assert exc.value.code == 2
    doc = envelope(capsys.readouterr().out)
    assert doc["error"]["code"] == "bad_args"
    assert "add whisper to --only" in doc["error"]["message"]
    assert fakes.downloads == []
