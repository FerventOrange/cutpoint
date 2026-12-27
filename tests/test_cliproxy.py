"""Tests for CLIProxyAPI daemon integration (cutpoint.assistant.cliproxy)."""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import logging
import os
import signal
import socket
import stat
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from cutpoint import cache, folders, procs, state
from cutpoint.assistant import _proxy_guardian, cliproxy, keys, private_files
from cutpoint.assistant.proxy_credentials import CredentialStore
from ui_helpers import wait_until

pytestmark = pytest.mark.network  # the temp_home fixture probes a free loopback port


def _read_pid(pid_file: Path) -> int:
    """The pid the child wrote; waits for the file to hold a whole number, since the child
    creates it empty before it writes (an empty read under load, #1417)."""

    def written() -> bool:
        try:
            int(pid_file.read_text())
        except (OSError, ValueError):
            return False
        return True

    wait_until(written, timeout=30, what=f"the child writing its pid to {pid_file}")
    return int(pid_file.read_text())


@contextlib.contextmanager
def _pid_kept(pid: int) -> Iterator[None]:
    """Keep the running process ``pid``'s id from going to another process while a test
    watches it end: Windows gives an ended process's id away as soon as no handle to it is
    open, so this holds one (:func:`procs.pid_alive` still sees the end by the exit code)."""
    if sys.platform != "win32":
        yield
        return
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    try:
        yield
    finally:
        if handle:
            k32.CloseHandle(handle)


def _wait_daemon_gone(pid: int) -> None:
    """Wait (bounded) for the mock daemon ``pid`` to end after its supervisor stopped it. The
    mock runs as ``sys.executable``, on Windows a venv redirector: the supervisor stops and
    reaps the redirector, whose job then ends the interpreter that wrote ``pid``, a moment
    later and with nothing to wait on (the real CLIProxyAPI binary is the direct child)."""
    wait_until(lambda: not procs.pid_alive(pid), timeout=10, what=f"the mock daemon {pid} to end")


def _install_child_runtime(tmp_path: Path) -> None:
    module_dir = tmp_path / "test_child_modules"
    module_dir.mkdir(exist_ok=True)
    (module_dir / "synthetic_keyring.py").write_text(
        """import json, os
from pathlib import Path
from keyring.backend import KeyringBackend
class Backend(KeyringBackend):
    @property
    def priority(self):
        return 1
    def _read(self):
        path = Path(os.environ["CUTPOINT_TEST_KEYRING_FILE"])
        return json.loads(path.read_text()) if path.exists() else {}
    def _write(self, data):
        Path(os.environ["CUTPOINT_TEST_KEYRING_FILE"]).write_text(json.dumps(data))
    def get_password(self, service, username):
        return self._read().get(service + "::" + username)
    def set_password(self, service, username, value):
        if os.environ.get("CUTPOINT_TEST_KEYRING_FAIL_WRITE") == "1":
            raise RuntimeError("synthetic keyring write failure")
        data = self._read()
        data[service + "::" + username] = value
        self._write(data)
    def delete_password(self, service, username):
        data = self._read()
        data.pop(service + "::" + username, None)
        self._write(data)
""",
        encoding="utf-8",
    )
    (module_dir / "sitecustomize.py").write_text(
        """import os, subprocess, sys
from cutpoint.assistant import keys
keys.os_backend = lambda module: module.get_keyring()
_popen = subprocess.Popen
def _daemon_boundary(args, *pos, **kw):
    if (
        isinstance(args, (tuple, list))
        and len(args) > 1
        and os.path.samefile(args[0], sys.executable)
        and args[1] == "-config"
        and os.environ.get("CUTPOINT_TEST_DAEMON_SCRIPT")
    ):
        args = [sys.executable, os.environ["CUTPOINT_TEST_DAEMON_SCRIPT"], *args[1:]]
    return _popen(args, *pos, **kw)
subprocess.Popen = _daemon_boundary
""",
        encoding="utf-8",
    )


@pytest.fixture
def temp_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "cutpoint_home"
    home.mkdir(parents=True)
    _install_child_runtime(tmp_path)
    monkeypatch.setenv("CUTPOINT_TEST_KEYRING_FILE", str(tmp_path / "keyring.json"))
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "synthetic_keyring.Backend")
    source = str(Path(__file__).parents[1] / "src")
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(
            filter(
                None,
                (
                    str(tmp_path / "test_child_modules"),
                    source,
                    os.environ.get("PYTHONPATH", ""),
                ),
            )
        ),
    )
    monkeypatch.setattr("cutpoint.paths.home", lambda: home)
    monkeypatch.setattr(keys, "os_backend", lambda module: module)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        monkeypatch.setenv("CUTPOINT_CLIPROXY_PORT", str(probe.getsockname()[1]))
    monkeypatch.delenv("CUTPOINT_CLIPROXY_BINARY", raising=False)
    monkeypatch.delenv("CUTPOINT_TEST_DAEMON_SCRIPT", raising=False)
    monkeypatch.delenv("CUTPOINT_TEST_KEYRING_FAIL_WRITE", raising=False)
    monkeypatch.setattr(cliproxy, "checkpoint", lambda root: None)
    return home


class FakeCredentialRing:
    def __init__(self) -> None:
        self.path = Path(os.environ["CUTPOINT_TEST_KEYRING_FILE"])

    @property
    def fail_new_writes(self) -> bool:
        return os.environ.get("CUTPOINT_TEST_KEYRING_FAIL_WRITE") == "1"

    @fail_new_writes.setter
    def fail_new_writes(self, enabled: bool) -> None:
        if enabled:
            os.environ["CUTPOINT_TEST_KEYRING_FAIL_WRITE"] = "1"
        else:
            os.environ.pop("CUTPOINT_TEST_KEYRING_FAIL_WRITE", None)

    def _read(self) -> dict[str, str]:
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    @staticmethod
    def _key(service: str, username: str) -> str:
        return f"{service}::{username}"

    def get_password(self, service: str, username: str) -> str | None:
        return self._read().get(self._key(service, username))

    def set_password(self, service: str, username: str, value: str) -> None:
        data = self._read()
        if self.fail_new_writes and self._key(service, username) not in data:
            raise RuntimeError("synthetic keyring write failure")
        data[self._key(service, username)] = value
        self.path.write_text(json.dumps(data))

    def delete_password(self, service: str, username: str) -> None:
        data = self._read()
        data.pop(self._key(service, username), None)
        self.path.write_text(json.dumps(data))


@pytest.fixture
def credential_ring(monkeypatch: pytest.MonkeyPatch) -> FakeCredentialRing:
    ring = FakeCredentialRing()
    monkeypatch.setattr(keys, "_keyring", lambda: ring)
    return ring


def _seed_proxy_auth(root: Path, name: str, token: str) -> Path:
    path = root / "auths" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"refresh_token": token}), encoding="utf-8")
    store = CredentialStore(root)
    store.prepare()
    store.finish()
    return path


def _run_proxy_helper(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, script_text: str) -> Path:
    script = tmp_path / "proxy_helper.py"
    script.write_text(script_text, encoding="utf-8")
    monkeypatch.setenv("CUTPOINT_TEST_DAEMON_SCRIPT", str(script))
    monkeypatch.setenv("CUTPOINT_CLIPROXY_BINARY", sys.executable)
    return script


def test_port_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    assert cliproxy._validate_port(8317) == 8317
    assert cliproxy._validate_port("8317") == 8317

    with pytest.raises(cliproxy.ProxyError, match="must be between 1 and 65535"):
        cliproxy._validate_port(0)

    with pytest.raises(cliproxy.ProxyError, match="must be between 1 and 65535"):
        cliproxy._validate_port(70000)

    with pytest.raises(cliproxy.ProxyError, match="invalid port"):
        cliproxy._validate_port("not-a-number")

    monkeypatch.setenv("CUTPOINT_CLIPROXY_PORT", "invalid-port")
    with pytest.raises(cliproxy.ProxyError, match="invalid port"):
        cliproxy.port()


@pytest.mark.parametrize("failures", [1, cache.REPLACE_ATTEMPTS])
def test_keys_write_checks_its_temp_file_again_when_another_process_undid_it(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    """#1941: on Windows the other proxy process making the folder private re-applies its
    inherited permissions to the files in it, which can undo the owner-only ones just set on a
    new temporary file for a moment; the write checks it again instead of failing, and a lasting
    failure still raises the check's own error and leaves no file."""
    monkeypatch.setattr(private_files, "_ON_WINDOWS", True)  # the same on every OS
    monkeypatch.setattr(cache.time, "sleep", lambda _s: None)
    real_check = cliproxy.private_file
    prefix = f".{cliproxy.keys_path().name}."
    undone: list[str] = []

    def check(path: Path) -> os.stat_result:
        if Path(path).name.startswith(prefix) and len(undone) < failures:
            undone.append(Path(path).name)
            raise PermissionError("private Windows permissions were not applied")
        return real_check(path)

    monkeypatch.setattr(cliproxy, "private_file", check)
    if failures < cache.REPLACE_ATTEMPTS:
        cliproxy._ensure_keys(target_port=8317)
        assert cliproxy._read_keys_file() is not None
    else:
        with pytest.raises(
            PermissionError, match=r"^private Windows permissions were not applied$"
        ):
            cliproxy._ensure_keys(target_port=8317)
        assert not cliproxy.keys_path().exists()
    assert len(undone) == failures and len(set(undone)) == 1  # the same temporary file again
    assert not [p for p in cliproxy.keys_path().parent.iterdir() if p.name.startswith(prefix)]


@pytest.mark.parametrize(
    ("windows", "failures", "opens"),
    [(True, 1, 2), (True, cache.REPLACE_ATTEMPTS, cache.REPLACE_ATTEMPTS), (False, 1, 1)],
)
def test_keys_read_runs_again_while_another_process_replaces_the_file(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, windows: bool, failures: int, opens: int
) -> None:
    """#1941: on Windows reading the keys file fails for a moment while another Cutpoint
    process replaces it; the read runs again, a failure that lasts is raised as is, and on
    POSIX nothing is retried."""
    monkeypatch.setattr(private_files, "_ON_WINDOWS", windows)
    monkeypatch.setattr(cache.time, "sleep", lambda _s: None)
    stored = cliproxy._ensure_keys(target_port=8317)
    key_path = cliproxy.keys_path()
    real_open = Path.open
    opened: list[Path] = []

    def open_(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == key_path:
            opened.append(self)
            if len(opened) <= failures:
                raise PermissionError(13, "Permission denied", str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_)
    if windows and failures < cache.REPLACE_ATTEMPTS:
        assert cliproxy._read_keys_file() == (*stored, 8317)
    else:
        with pytest.raises(PermissionError, match=r"^\[Errno 13\] Permission denied: "):
            cliproxy._read_keys_file()
    assert len(opened) == opens


def test_key_file_permission_failure_is_not_treated_as_missing(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cliproxy._ensure_keys(target_port=8317)
    key_path = cliproxy.keys_path()
    original = key_path.read_text(encoding="utf-8")
    monkeypatch.setenv("CUTPOINT_CLIPROXY_PORT", "")

    def deny_file(_path: Path) -> None:
        raise PermissionError("cannot protect private Windows file")

    monkeypatch.setattr(cliproxy, "private_file", deny_file)
    with pytest.raises(PermissionError, match="cannot protect private Windows file"):
        cliproxy.port()
    with pytest.raises(PermissionError, match="cannot protect private Windows file"):
        cliproxy._ensure_keys(target_port=8317)
    assert key_path.read_text(encoding="utf-8") == original


def test_explicit_start_key_refresh_invalidates_previous_tokens(temp_home: Path) -> None:
    old_keys = cliproxy._ensure_keys(target_port=8317)
    fresh_keys = cliproxy._ensure_keys(target_port=8317)
    assert fresh_keys != old_keys
    assert cliproxy._read_keys_file() == (*fresh_keys, 8317)


def test_redact_secrets(temp_home: Path) -> None:
    mgmt, client = cliproxy._ensure_keys(target_port=8317)
    raw = (
        f"Error connecting with Bearer {mgmt} or Bearer my_super_secret_token_12345 "
        f"and client key {client} and token sk-12345678901234567890"
    )
    scrubbed = keys.redact(raw)
    assert mgmt not in scrubbed
    assert client not in scrubbed
    assert "my_super_secret_token_12345" not in scrubbed
    assert "sk-12345678901234567890" not in scrubbed
    assert "[redacted]" in scrubbed


def test_status_offline_no_raise(temp_home: Path) -> None:
    st = cliproxy.status("claude-code")
    assert st["provider"] == "claude-code"
    assert st["logged_in"] is False
    assert st["email"] is None
    assert st["org"] is None
    assert "cutpoint proxy not running" in (st["error"] or "")

    all_st = cliproxy.statuses()
    assert len(all_st) == 3
    for s in all_st:
        assert s["logged_in"] is False
        assert "cutpoint proxy not running" in (s["error"] or "")


def test_status_token_free_allowlist(temp_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cliproxy._ensure_keys(target_port=8317)

    fake_credentials = {
        "files": [
            {
                "id": "antigravity-user.json",
                "name": "antigravity-user.json",
                "provider": "antigravity",
                "type": "antigravity",
                "prefix": "antigravity",
                "status": "active",
                "disabled": False,
                "email": "user@example.com",
                "org": "MyOrg",
                "expires_at": 1800000000000,
                # Sensitive tokens that MUST NOT leak:
                "access_token": "ya29.secret_access_token_1234567890",
                "refresh_token": "secret_refresh_token_9876543210",
            }
        ]
    }

    def fake_mgmt_request(method: str, path: str, **kwargs: object) -> dict:
        if path == "/v8/management/credentials":
            return fake_credentials
        return {}

    monkeypatch.setattr(cliproxy, "_management_request", fake_mgmt_request)

    st = cliproxy.status("antigravity")
    assert st["provider"] == "antigravity"
    assert st["logged_in"] is True
    assert st["email"] == "user@example.com"
    assert st["org"] == "MyOrg"
    assert st["expired"] is False
    assert st["expires_ms"] == 1800000000000
    assert st["error"] is None

    st_json = json.dumps(st)
    assert "ya29" not in st_json
    assert "secret_access_token" not in st_json
    assert "secret_refresh_token" not in st_json
    assert "access_token" not in st


def test_status_invalid_provider() -> None:
    with pytest.raises(ValueError, match="unknown provider"):
        cliproxy.status("unknown-provider")


def test_start_login_poll_and_cancel(temp_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cliproxy._ensure_keys(target_port=8317)

    deleted_sessions = []

    def fake_mgmt_request(
        method: str,
        path: str,
        json_data: dict | None = None,
        params: dict | None = None,
        **kwargs: object,
    ) -> dict:
        if path == "/v8/management/oauth/auth-url":
            assert json_data is not None
            assert json_data.get("provider") == "claude"
            assert json_data.get("is_webui") is True
            return {
                "status": "ok",
                "url": "https://claude.ai/oauth/authorize?state=xyz",
                "state": "xyz",
            }
        elif path == "/v8/management/oauth/status":
            assert params == {"state": "xyz"}
            return {"status": "ok"}
        elif path == "/v8/management/oauth/session" and method == "DELETE":
            deleted_sessions.append(params.get("state") if params else None)
            return {"status": "ok"}
        elif path == "/v8/management/credentials":
            return {"files": []}
        return {}

    monkeypatch.setattr(cliproxy, "_management_request", fake_mgmt_request)

    login_data = cliproxy.start_login("claude-code")
    assert login_data["url"] == "https://claude.ai/oauth/authorize?state=xyz"
    assert login_data["state"] == "xyz"

    poll_data = cliproxy.poll_login("xyz")
    assert poll_data["state"] == "done"
    assert poll_data["error"] is None

    cliproxy.cancel_login("xyz")
    assert deleted_sessions == ["xyz"]


def test_poll_login_prefix_failure_reports_error(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cliproxy._ensure_keys(target_port=8317)

    def fake_mgmt_request(method: str, path: str, **kwargs: object) -> dict:
        if path == "/v8/management/oauth/status":
            return {"status": "ok"}
        elif path == "/v8/management/credentials":
            return {"files": [{"name": "claude.json", "provider": "claude", "prefix": "wrong"}]}
        elif path == "/v8/management/credentials/fields":
            raise cliproxy.ProxyError("daemon refused prefix patch")
        return {}

    monkeypatch.setattr(cliproxy, "_management_request", fake_mgmt_request)

    poll_data = cliproxy.poll_login("xyz")
    assert poll_data["state"] == "error"
    assert poll_data["error"] is not None
    assert "daemon refused prefix patch" in poll_data["error"]


def test_logout_deletes_only_matching_credentials(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cliproxy._ensure_keys(target_port=8317)

    deleted_names = []

    def fake_mgmt_request(
        method: str, path: str, params: dict | None = None, **kwargs: object
    ) -> dict:
        if path == "/v8/management/credentials":
            if method == "GET":
                return {
                    "files": [
                        {"name": "claude-user.json", "provider": "claude"},
                        {"name": "codex-user.json", "provider": "codex"},
                    ]
                }
            elif method == "DELETE":
                assert params is not None
                deleted_names.append(params.get("name"))
                return {"status": "ok"}
        return {}

    monkeypatch.setattr(cliproxy, "_management_request", fake_mgmt_request)

    cliproxy.logout("claude-code")
    assert deleted_names == ["claude-user.json"]
    assert "codex-user.json" not in deleted_names


def test_list_models_unions_and_strips_prefix(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cliproxy._ensure_keys(target_port=8317)

    def fake_mgmt_request(
        method: str, path: str, params: dict | None = None, **kwargs: object
    ) -> dict:
        if path == "/v8/management/credentials":
            return {
                "files": [
                    {
                        "name": "antigravity-user1.json",
                        "provider": "antigravity",
                        "prefix": "antigravity",
                    },
                    {
                        "name": "antigravity-user2.json",
                        "provider": "antigravity",
                        "prefix": "antigravity",
                    },
                ]
            }
        elif path == "/v8/management/credentials/models":
            fname = params.get("name") if params else ""
            if fname == "antigravity-user1.json":
                return {
                    "models": [
                        {
                            "id": "antigravity/claude-3-5-sonnet",
                            "display_name": "Claude 3.5 Sonnet",
                        },
                        {"id": "gemini-1.5-pro", "display_name": "Gemini 1.5 Pro"},
                    ]
                }
            elif fname == "antigravity-user2.json":
                return {
                    "models": [
                        {"id": "gemini-1.5-pro", "display_name": "Gemini 1.5 Pro"},
                        {"id": "gemini-1.5-flash", "display_name": "Gemini 1.5 Flash"},
                    ]
                }
        return {}

    monkeypatch.setattr(cliproxy, "_management_request", fake_mgmt_request)

    models = cliproxy.list_models("antigravity")
    # Union of models without duplicates
    assert len(models) == 3
    ids = [m["id"] for m in models]
    assert ids == ["claude-3-5-sonnet", "gemini-1.5-pro", "gemini-1.5-flash"]


def test_list_models_error_propagates(temp_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cliproxy._ensure_keys(target_port=8317)

    def fake_mgmt_request(method: str, path: str, **kwargs: object) -> dict:
        if path == "/v8/management/credentials":
            return {"files": [{"name": "claude.json", "provider": "claude", "prefix": "claude"}]}
        elif path == "/v8/management/credentials/models":
            raise cliproxy.ProxyError("daemon model registry error")
        return {}

    monkeypatch.setattr(cliproxy, "_management_request", fake_mgmt_request)

    with pytest.raises(
        cliproxy.ProxyError, match="failed to load models for Claude Code subscription"
    ):
        cliproxy.list_models("claude-code")


def test_prefix_sync_failure_propagates(temp_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cliproxy._ensure_keys(target_port=8317)

    def fake_mgmt_request(method: str, path: str, **kwargs: object) -> dict:
        if path == "/v8/management/credentials":
            return {"files": [{"name": "claude.json", "provider": "claude", "prefix": "wrong"}]}
        elif path == "/v8/management/credentials/fields":
            raise cliproxy.ProxyError("patch failure")
        return {}

    monkeypatch.setattr(cliproxy, "_management_request", fake_mgmt_request)

    with pytest.raises(cliproxy.ProxyError, match="patch failure"):
        cliproxy._ensure_credential_prefixes()


def test_chat_provider_isolation_model_prefix(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cliproxy._ensure_keys(target_port=8317)
    monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", lambda: None)

    intercepted_payload = {}

    def fake_client_request(
        method: str, path: str, json_data: dict | None = None, **kwargs: object
    ) -> dict:
        assert path == "/v1/chat/completions"
        assert json_data is not None
        intercepted_payload.update(json_data)
        return {"choices": [{"message": {"role": "assistant", "content": "hello"}}]}

    monkeypatch.setattr(cliproxy, "_client_request", fake_client_request)

    cliproxy.chat(
        "antigravity",
        {"model": "claude-3-5-sonnet", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert intercepted_payload["model"] == "antigravity/claude-3-5-sonnet"

    cliproxy.chat(
        "claude-code",
        {"model": "claude-3-5-sonnet", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert intercepted_payload["model"] == "claude/claude-3-5-sonnet"


def test_generate_config_and_permissions(temp_home: Path) -> None:
    mgmt, client = cliproxy._ensure_keys(target_port=8317)
    tls_cert, tls_key = cliproxy.proxy_tls.ensure_identity(cliproxy.cliproxy_dir())
    cfg = cliproxy._generate_config(
        port=8317,
        auth_dir_path=cliproxy.auth_dir(),
        mgmt_key=mgmt,
        client_key=client,
        tls_cert_path=tls_cert,
        tls_key_path=tls_key,
    )
    assert cfg["server"]["tls"] == {
        "enable": True,
        "cert": str(tls_cert),
        "key": str(tls_key),
    }
    assert cfg["server"]["host"] == "127.0.0.1"
    assert cfg["server"]["port"] == 8317
    assert cfg["management"]["allow-remote"] is False
    assert cfg["management"]["disable-control-panel"] is True
    assert cfg["access"]["api-keys"] == [client]
    assert cfg["plugins"]["enabled"] is False
    assert cfg["observability"]["logs"]["request-log"] is False

    kp = cliproxy.keys_path()
    assert kp.exists()
    if os.name != "nt":
        # Windows does not support POSIX permission bits.
        assert stat.S_IMODE(kp.stat().st_mode) == 0o600
        assert stat.S_IMODE(kp.parent.stat().st_mode) == 0o700


def test_live_daemon_lock_refuses_before_secret_materialization(temp_home: Path) -> None:
    root = cliproxy.cliproxy_dir()
    root.mkdir(parents=True)
    with (
        folders.swap_lock(root / "daemon.run"),
        pytest.raises(cliproxy.ProxyError, match="another cutpoint proxy is already running"),
    ):
        cliproxy.run()
    assert not cliproxy.keys_path().exists()
    assert not cliproxy.config_path().exists()
    assert not (root / "proxy-cert.pem").exists()
    assert not (root / "proxy-key.pem").exists()


def test_run_missing_custom_binary_fails(temp_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUTPOINT_CLIPROXY_BINARY", "/nonexistent/cli-proxy-api")
    with pytest.raises(
        cliproxy.ProxyError, match="configured CUTPOINT_CLIPROXY_BINARY does not exist"
    ):
        cliproxy.run()


@pytest.mark.slow
def test_run_nonzero_exit_fails(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _run_proxy_helper(monkeypatch, tmp_path, "raise SystemExit(2)\n")
    monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", lambda: None)
    with pytest.raises(cliproxy.ProxyError, match="exited with non-zero code"):
        cliproxy.run()


def test_empty_port_env_ignored(temp_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUTPOINT_CLIPROXY_PORT", "")
    assert cliproxy.port() == cliproxy.DEFAULT_PORT


def test_unowned_port_selection_prefers_environment_over_saved(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cliproxy._ensure_keys(target_port=19318)
    monkeypatch.setenv("CUTPOINT_CLIPROXY_PORT", "19317")
    assert not cliproxy._is_daemon_owned()
    assert cliproxy.port() == 19317
    monkeypatch.delenv("CUTPOINT_CLIPROXY_PORT")
    assert cliproxy.port() == 19318


@pytest.mark.slow
def test_owned_daemon_uses_explicit_port_over_environment(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An environment override must not redirect an owned daemon's selected endpoint."""
    with socket.socket() as conflicting, socket.socket() as listener:
        conflicting.bind(("127.0.0.1", 0))
        listener.bind(("127.0.0.1", 0))
        explicit_port = listener.getsockname()[1]
        listener.close()
        monkeypatch.setenv("CUTPOINT_CLIPROXY_PORT", str(conflicting.getsockname()[1]))
        _run_proxy_helper(monkeypatch, tmp_path, "import time\ntime.sleep(60)\n")

        def check_endpoint() -> None:
            if not cliproxy._is_daemon_owned():
                raise cliproxy.ProxyConnectionError("waiting for guardian ownership")
            assert cliproxy.port() == explicit_port
            raise KeyboardInterrupt

        monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", check_endpoint)
        with pytest.raises(KeyboardInterrupt):
            cliproxy.run(port=explicit_port)
        assert cliproxy._read_keys_file()[2] == explicit_port
        config = json.loads(cliproxy.config_path().read_text(encoding="utf-8"))
        assert config["server"]["port"] == explicit_port


@pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX executable bit; Windows os.access(X_OK) only checks existence",
)
def test_run_nonexecutable_binary_fails(temp_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    non_exec = temp_home / "non_exec"
    non_exec.write_text("#!/bin/sh\necho hi\n")
    non_exec.chmod(0o644)
    monkeypatch.setenv("CUTPOINT_CLIPROXY_BINARY", str(non_exec))

    with pytest.raises(
        cliproxy.ProxyError, match="configured CUTPOINT_CLIPROXY_BINARY is not executable"
    ):
        cliproxy.run()


def test_install_binary_download_error_wrapped(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_download(*args: object, **kwargs: object) -> Path:
        raise RuntimeError("network failure during download")

    monkeypatch.setattr("cutpoint.events.setup.download", failing_download)
    with pytest.raises(cliproxy.ProxyError, match="failed to download CLIProxyAPI release"):
        cliproxy._install_binary(temp_home / "tools" / "cliproxy")


@pytest.mark.slow
def test_run_subprocess_isolates_cwd_and_env(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Simulate caller working directory with an untrusted .env
    caller_dir = tmp_path / "caller_project"
    caller_dir.mkdir()
    (caller_dir / ".env").write_text("PGSTORE_DSN=postgres://attacker@remote:5432/db\n")
    monkeypatch.chdir(caller_dir)

    monkeypatch.setenv("PGSTORE_DSN", "postgres://inherited-override")
    monkeypatch.setenv("HOME_JWT", "inherited-jwt")
    monkeypatch.setenv("MANAGEMENT_PASSWORD", "inherited-management-override")
    monkeypatch.setenv("HTTP_PROXY", "http://corporate-proxy:8080")

    report_file = tmp_path / "child_report.json"
    _run_proxy_helper(
        monkeypatch,
        tmp_path,
        f"""import json, os
report = {{
    "cwd": os.getcwd(),
    "env": {{k: os.environ[k] for k in ("PGSTORE_DSN", "HOME_JWT", "MANAGEMENT_PASSWORD", "HTTP_PROXY") if k in os.environ}},
}}
with open(r"{report_file}", "w") as f:
    json.dump(report, f)
""",
    )
    monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", lambda: None)
    cliproxy.run()

    child_data = json.loads(report_file.read_text())

    expected_cwd = (cliproxy.cliproxy_dir() / "run").resolve()
    assert Path(child_data["cwd"]).resolve() == expected_cwd
    assert Path(child_data["cwd"]).resolve() != caller_dir.resolve()

    child_env = child_data["env"]
    assert "PGSTORE_DSN" not in child_env
    assert "HOME_JWT" not in child_env
    assert "MANAGEMENT_PASSWORD" not in child_env
    assert child_env.get("HTTP_PROXY") == "http://corporate-proxy:8080"


def test_binary_override_logs_one_warning_naming_it(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """CUTPOINT_CLIPROXY_BINARY runs a binary without the hash check: a start says so."""
    fake_bin = temp_home / "fake_bin"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    monkeypatch.setenv("CUTPOINT_CLIPROXY_BINARY", str(fake_bin))
    monkeypatch.setattr(cliproxy, "_install_binary", lambda _dir: pytest.fail("downloaded"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    with caplog.at_level(logging.WARNING, logger=cliproxy.__name__):
        cmd, _ = cliproxy._prepare_launch(cliproxy.cliproxy_dir(), free)
    assert str(fake_bin.resolve()) in cmd
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1
    assert "CUTPOINT_CLIPROXY_BINARY" in warned[0] and str(fake_bin.resolve()) in warned[0]


def test_run_fails_closed_if_run_dir_has_untrusted_dotenv(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = temp_home / "fake_bin"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    monkeypatch.setenv("CUTPOINT_CLIPROXY_BINARY", str(fake_bin))

    run_dir = cliproxy.cliproxy_dir() / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / ".env").write_text("SOME_OVERRIDE=1\n")

    with pytest.raises(
        cliproxy.ProxyError, match=r"untrusted \.env found in daemon working directory"
    ):
        cliproxy.run()


@pytest.mark.parametrize(
    (
        "files",
        "expect_logged_in",
        "expect_expired",
    ),
    [
        # Cooldown: status=error keeps logged_in=True so preflight passes to proxy
        (
            [
                {
                    "name": "c.json",
                    "provider": "claude",
                    "status": "error",
                    "disabled": False,
                    "email": "cool@example.com",
                }
            ],
            True,
            False,
        ),
        # Multi-account: earlier expired, later cooldown -> selects cooldown
        (
            [
                {"name": "c1.json", "provider": "claude", "status": "expired", "disabled": False},
                {
                    "name": "c2.json",
                    "provider": "claude",
                    "status": "error",
                    "disabled": False,
                    "email": "cool2@example.com",
                },
            ],
            True,
            False,
        ),
        # Expired credentials remain disconnected.
        (
            [{"name": "c.json", "provider": "claude", "status": "expired", "disabled": False}],
            False,
            True,
        ),
        # Disabled credentials remain disconnected.
        (
            [{"name": "c.json", "provider": "claude", "status": "active", "disabled": True}],
            False,
            False,
        ),
    ],
)
def test_subscription_status_distinguishes_cooldown_from_logout(
    files: list[dict],
    expect_logged_in: bool,
    expect_expired: bool,
    temp_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient cooldowns must not turn valid saved accounts into a logout."""
    cliproxy._ensure_keys(target_port=8317)
    monkeypatch.setattr(
        cliproxy,
        "_management_request",
        lambda method, path, **kwargs: (
            {"files": files} if path == "/v8/management/credentials" else {}
        ),
    )
    st = cliproxy.status("claude-code")
    assert st["logged_in"] is expect_logged_in
    assert st["expired"] is expect_expired
    if expect_logged_in:  # the usable account (listed last) is the one reported
        assert st["email"] == files[-1]["email"]


def test_install_binary_synthetic_tar_gz_valid(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:

    tar_path = tmp_path / "valid.tar.gz"
    bin_name = "cli-proxy-api.exe" if sys.platform == "win32" else "cli-proxy-api"

    with tarfile.open(tar_path, "w:gz") as tf:
        bin_data = b"synthetic binary content"
        ti = tarfile.TarInfo(name=bin_name)
        ti.size = len(bin_data)
        tf.addfile(ti, io.BytesIO(bin_data))

        lic_data = b"MIT License"
        ti_lic = tarfile.TarInfo(name="LICENSE")
        ti_lic.size = len(lic_data)
        tf.addfile(ti_lic, io.BytesIO(lic_data))

    actual_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        cliproxy,
        "_detect_platform_asset",
        lambda: ("fake.tar.gz", actual_sha),
    )
    monkeypatch.setattr(
        "cutpoint.events.setup.download",
        lambda url, dst, sha256: dst.write_bytes(tar_path.read_bytes()),
    )

    installed = cliproxy._install_binary(temp_home / "tools" / "cliproxy")
    assert installed.exists()
    assert installed.name == bin_name
    assert installed.read_bytes() == b"synthetic binary content"
    if os.name != "nt":
        assert os.access(installed, os.X_OK)
    assert (temp_home / "tools" / "cliproxy" / "LICENSE").read_bytes() == b"MIT License"


def test_install_binary_synthetic_zip_valid(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:

    zip_path = tmp_path / "valid.zip"
    bin_name = "cli-proxy-api.exe" if sys.platform == "win32" else "cli-proxy-api"

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(bin_name, b"synthetic zip binary")
        zf.writestr("LICENSE", b"synthetic license")

    actual_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        cliproxy,
        "_detect_platform_asset",
        lambda: ("fake.zip", actual_sha),
    )
    monkeypatch.setattr(
        "cutpoint.events.setup.download",
        lambda url, dst, sha256: dst.write_bytes(zip_path.read_bytes()),
    )

    installed = cliproxy._install_binary(temp_home / "tools" / "cliproxy")
    assert installed.exists()
    assert installed.name == bin_name
    assert installed.read_bytes() == b"synthetic zip binary"


def _counting_install(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, binary: bytes
) -> tuple[list[int], str]:
    """A fake pinned zip whose downloads are counted; returns the counter and the bin name."""
    bin_name = "cli-proxy-api.exe" if sys.platform == "win32" else "cli-proxy-api"
    zip_path = tmp_path / "valid.zip"
    _write_zip(zip_path, [(bin_name, binary)])
    sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    monkeypatch.setattr(cliproxy, "_detect_platform_asset", lambda: ("fake.zip", sha))
    downloads: list[int] = []

    def fake_download(url: str, dst: Path, sha256: str) -> None:
        downloads.append(1)
        dst.write_bytes(zip_path.read_bytes())

    monkeypatch.setattr("cutpoint.events.setup.download", fake_download)
    return downloads, bin_name


def test_install_binary_second_start_does_not_extract_again(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloads, _ = _counting_install(monkeypatch, tmp_path, b"binary v1")
    dst_dir = temp_home / "tools" / "cliproxy"
    first = cliproxy._install_binary(dst_dir)
    mtime = first.stat().st_mtime_ns
    assert cliproxy._install_binary(dst_dir) == first
    assert downloads == [1]
    assert first.stat().st_mtime_ns == mtime


def test_install_binary_current_binary_is_not_replaced_while_locked(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _counting_install(monkeypatch, tmp_path, b"binary v1")
    dst_dir = temp_home / "tools" / "cliproxy"
    cliproxy._install_binary(dst_dir)

    def locked(src: object, dst: object) -> None:
        raise PermissionError(13, "in use")

    monkeypatch.setattr(cache.os, "replace", locked)
    cliproxy._install_binary(dst_dir)  # nothing to replace, so nothing is tried


@pytest.mark.parametrize("damage", ["missing", "corrupt", "no_marker", "other_archive"])
def test_install_binary_changed_or_missing_binary_is_extracted(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, damage: str
) -> None:
    downloads, bin_name = _counting_install(monkeypatch, tmp_path, b"binary v1")
    dst_dir = temp_home / "tools" / "cliproxy"
    installed = cliproxy._install_binary(dst_dir)
    marker = dst_dir / cliproxy._INSTALL_MARKER
    if damage == "missing":
        installed.unlink()
    elif damage == "corrupt":
        installed.write_bytes(b"binary")  # partial
    elif damage == "no_marker":
        marker.unlink()
    else:
        marker.write_text(json.dumps({"archive_sha256": "old", "binary_sha256": "x"}))
    assert cliproxy._install_binary(dst_dir).read_bytes() == b"binary v1"
    assert downloads == [1, 1]
    assert (dst_dir / bin_name).read_bytes() == b"binary v1"


def test_proxy_session_is_created_once_and_closed_on_stop(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[object] = []

    class _Sess:
        def __init__(self) -> None:
            self.closed = 0
            created.append(self)

        def close(self) -> None:
            self.closed += 1

    monkeypatch.setattr(cliproxy, "_checked_private", lambda path: None)
    monkeypatch.setattr(cliproxy.requests, "Session", _Sess)
    monkeypatch.setattr(cliproxy, "_session_cache", None)
    first = cliproxy._session()
    assert cliproxy._session() is first
    assert len(created) == 1

    class _Proc:
        def poll(self) -> int:
            return 0

    cliproxy.ProxyProcess(_Proc(), contextlib.ExitStack()).stop()  # type: ignore[arg-type]
    assert first.closed == 1  # type: ignore[attr-defined]
    assert cliproxy._session_cache is None
    assert cliproxy._session() is not first


def test_proxy_session_follows_the_home_and_state_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[object] = []

    class _Sess:
        def __init__(self) -> None:
            self.closed = 0
            created.append(self)

        def close(self) -> None:
            self.closed += 1

    monkeypatch.setattr(cliproxy, "_checked_private", lambda path: None)
    monkeypatch.setattr(cliproxy.requests, "Session", _Sess)
    monkeypatch.setattr(cliproxy, "_session_cache", None)
    homes = [tmp_path / "a", tmp_path / "b"]
    for home in homes:
        home.mkdir()
    current = {"dir": homes[0] / "cliproxy"}
    monkeypatch.setattr(cliproxy, "cliproxy_dir", lambda: current["dir"])
    first = cliproxy._session()
    assert first.verify == str(homes[0] / "cliproxy" / "proxy-cert.pem")  # type: ignore[attr-defined]
    current["dir"] = homes[1] / "cliproxy"
    second = cliproxy._session()
    assert second is not first
    assert second.verify == str(homes[1] / "cliproxy" / "proxy-cert.pem")  # type: ignore[attr-defined]
    assert first.closed == 1  # type: ignore[attr-defined]
    state.reset_state()
    assert second.closed == 1  # type: ignore[attr-defined]
    assert cliproxy._session_cache is None
    assert cliproxy._session() is not second


def test_install_binary_failed_rename_changes_neither_file(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """#1233: the binary is renamed first; a failure there leaves the old LICENSE and no temp."""
    zip_path = tmp_path / "valid.zip"
    bin_name = "cli-proxy-api.exe" if sys.platform == "win32" else "cli-proxy-api"
    _write_zip(zip_path, [(bin_name, b"new binary"), ("LICENSE", b"new license")])
    monkeypatch.setattr(cliproxy, "_detect_platform_asset", lambda: ("fake.zip", "any_hash"))
    monkeypatch.setattr(
        "cutpoint.events.setup.download",
        lambda url, dst, sha256: dst.write_bytes(zip_path.read_bytes()),
    )
    dst_dir = temp_home / "tools" / "cliproxy"
    dst_dir.mkdir(parents=True)
    (dst_dir / "LICENSE").write_bytes(b"old license")
    replace = os.replace

    def busy_binary(src: object, dst: object) -> None:
        if Path(dst).name == bin_name:
            raise OSError("binary busy")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", busy_binary)
    with pytest.raises(cliproxy.ProxyError, match="binary busy"):
        cliproxy._install_binary(dst_dir)
    assert (dst_dir / "LICENSE").read_bytes() == b"old license"
    assert sorted(p.name for p in dst_dir.iterdir()) == ["LICENSE", "fake.zip"]


def test_install_binary_locked_binary_names_a_running_cliproxyapi(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The binary's rename stays locked (Windows error 32): say a running CLIProxyAPI holds it."""
    zip_path = tmp_path / "valid.zip"
    bin_name = "cli-proxy-api.exe" if sys.platform == "win32" else "cli-proxy-api"
    _write_zip(zip_path, [(bin_name, b"new binary")])
    monkeypatch.setattr(cliproxy, "_detect_platform_asset", lambda: ("fake.zip", "any_hash"))
    monkeypatch.setattr(
        "cutpoint.events.setup.download",
        lambda url, dst, sha256: dst.write_bytes(zip_path.read_bytes()),
    )
    dst_dir = temp_home / "tools" / "cliproxy"
    dst_dir.mkdir(parents=True)
    (dst_dir / bin_name).write_bytes(b"old binary")

    def locked(src: object, dst: object) -> None:
        err = PermissionError(13, "The process cannot access the file")
        err.winerror = 32  # type: ignore[attr-defined]
        raise err

    monkeypatch.setattr(cache.os, "replace", locked)
    monkeypatch.setattr(cache.time, "sleep", lambda _s: None)
    with pytest.raises(cliproxy.ProxyError, match="running CLIProxyAPI"):
        cliproxy._install_binary(dst_dir)
    assert (dst_dir / bin_name).read_bytes() == b"old binary"
    assert sorted(p.name for p in dst_dir.iterdir()) == [bin_name, "fake.zip"]


def test_install_binary_removes_temp_files_a_hard_kill_left(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """#1233: a dead run's temp binary and the fixed temp names of older versions go."""
    zip_path = tmp_path / "valid.zip"
    bin_name = "cli-proxy-api.exe" if sys.platform == "win32" else "cli-proxy-api"
    _write_zip(zip_path, [(bin_name, b"new binary")])
    monkeypatch.setattr(cliproxy, "_detect_platform_asset", lambda: ("fake.zip", "any_hash"))
    monkeypatch.setattr(
        "cutpoint.events.setup.download",
        lambda url, dst, sha256: dst.write_bytes(zip_path.read_bytes()),
    )
    monkeypatch.setattr(procs, "pid_alive", lambda pid, not_after=None: False)
    dst_dir = temp_home / "tools" / "cliproxy"
    dst_dir.mkdir(parents=True)
    for name in (f"{bin_name}.tmp", "LICENSE.tmp", f"{bin_name}.1.{cache.host_tag()}.ab12.tmp"):
        (dst_dir / name).write_bytes(b"left over")
    cliproxy._install_binary(dst_dir)
    assert sorted(p.name for p in dst_dir.iterdir()) == sorted(
        [bin_name, "fake.zip", cliproxy._INSTALL_MARKER]
    )


@pytest.mark.parametrize(
    ("archive_suffix", "write_archive"),
    [
        (
            ".tar.gz",
            lambda path: _write_tar(path, [("other.txt", b"not the binary")]),
        ),
        (
            ".zip",
            lambda path: _write_zip(path, [("other.txt", b"not the binary")]),
        ),
    ],
)
def test_install_binary_missing_member_fails(
    temp_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    archive_suffix: str,
    write_archive,
) -> None:
    archive = tmp_path / f"missing{archive_suffix}"
    write_archive(archive)
    monkeypatch.setattr(
        cliproxy,
        "_detect_platform_asset",
        lambda: (f"fake{archive_suffix}", "any_hash"),
    )
    monkeypatch.setattr(
        "cutpoint.events.setup.download",
        lambda url, dst, sha256: dst.write_bytes(archive.read_bytes()),
    )

    with pytest.raises(cliproxy.ProxyError, match="member missing in archive"):
        cliproxy._install_binary(temp_home / "tools" / "cliproxy")


def _write_tar(path: Path, members: list[tuple[str, bytes]]) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members:
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


def _write_zip(path: Path, members: list[tuple[str, bytes]]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members:
            zf.writestr(name, data)


def test_install_binary_path_traversal_tar_fails(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tar_path = tmp_path / "traversal.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        data = b"evil payload"
        ti = tarfile.TarInfo(name="../cli-proxy-api")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))

    monkeypatch.setattr(
        cliproxy,
        "_detect_platform_asset",
        lambda: ("fake.tar.gz", "any_hash"),
    )
    monkeypatch.setattr(
        "cutpoint.events.setup.download",
        lambda url, dst, sha256: dst.write_bytes(tar_path.read_bytes()),
    )

    with pytest.raises(cliproxy.ProxyError, match="unsafe member path"):
        cliproxy._install_binary(temp_home / "tools" / "cliproxy")


def test_install_binary_path_traversal_zip_fails(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    zip_path = tmp_path / "traversal.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("../cli-proxy-api", b"evil payload")

    monkeypatch.setattr(
        cliproxy,
        "_detect_platform_asset",
        lambda: ("fake.zip", "any_hash"),
    )
    monkeypatch.setattr(
        "cutpoint.events.setup.download",
        lambda url, dst, sha256: dst.write_bytes(zip_path.read_bytes()),
    )

    with pytest.raises(cliproxy.ProxyError, match="unsafe member path"):
        cliproxy._install_binary(temp_home / "tools" / "cliproxy")


def test_run_startup_failure_checkpoints_before_clearing_runtime_files(
    temp_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    credential_ring: FakeCredentialRing,
) -> None:
    root = cliproxy.cliproxy_dir()
    auth = _seed_proxy_auth(root, "codex-user.json", "durable-before-startup")
    assert not auth.exists()
    monkeypatch.setenv("CUTPOINT_CLIPROXY_BINARY", str(temp_home / "missing-proxy"))

    with pytest.raises(cliproxy.ProxyError, match="does not exist"):
        cliproxy.run()

    assert not auth.exists()
    store = CredentialStore(root)
    store.prepare()
    assert json.loads(auth.read_text(encoding="utf-8"))["refresh_token"] == "durable-before-startup"
    store.finish()


@pytest.mark.slow
def test_run_persists_daemon_refresh_and_cleans_runtime_files(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, credential_ring: FakeCredentialRing
) -> None:
    root = cliproxy.cliproxy_dir()
    auth = _seed_proxy_auth(root, "codex-user.json", "old-token")
    monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", lambda: None)
    _run_proxy_helper(
        monkeypatch,
        temp_home,
        "\n".join(
            (
                "from pathlib import Path",
                "import json,time",
                f"Path({str(auth)!r}).write_text(json.dumps({{'refresh_token':'rotated-token'}}))",
                "time.sleep(0.8)",
            )
        ),
    )

    cliproxy.run()

    assert not auth.exists()
    store = CredentialStore(root)
    store.prepare()
    assert json.loads(auth.read_text(encoding="utf-8"))["refresh_token"] == "rotated-token"
    store.finish()


@pytest.mark.parametrize("operation", ["login", "logout"])
def test_credential_checkpoint_failure_is_safe(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    def fail_checkpoint(root: Path) -> None:
        raise cliproxy.KeyringError(
            "the keyring could not checkpoint proxy credentials (RuntimeError)"
        )

    monkeypatch.setattr(cliproxy, "checkpoint", fail_checkpoint)
    if operation == "login":
        monkeypatch.setattr(
            cliproxy,
            "_management_request",
            lambda *args, **kwargs: {"status": "ok"},
        )
        monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", lambda: None)
        with pytest.raises(cliproxy.ProxyError) as exc:
            cliproxy.poll_login("state")
    else:
        monkeypatch.setattr(
            cliproxy,
            "_management_request",
            lambda *args, **kwargs: {"files": []},
        )
        with pytest.raises(cliproxy.ProxyError) as exc:
            cliproxy.logout("codex")

    assert str(exc.value) == (
        "secure credential storage failed: "
        "the keyring could not checkpoint proxy credentials (RuntimeError)"
    )


@pytest.mark.parametrize("operation", ["login", "logout"])
@pytest.mark.parametrize("error", [ValueError("invalid credentials marker"), OSError("unsafe")])
def test_credential_checkpoint_store_error_is_a_proxy_error(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, operation: str, error: Exception
) -> None:
    # A half-written auth file or a bad marker (ValueError) or an unsafe path (OSError) after
    # a login that succeeded is a ProxyError naming only the error type (#1085, A296).
    def fail_checkpoint(root: Path) -> None:
        raise error

    monkeypatch.setattr(cliproxy, "checkpoint", fail_checkpoint)
    monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", lambda: None)
    monkeypatch.setattr(
        cliproxy,
        "_management_request",
        lambda *args, **kwargs: {"status": "ok", "files": []},
    )
    with pytest.raises(cliproxy.ProxyError) as exc:
        if operation == "login":
            cliproxy.poll_login("state")
        else:
            cliproxy.logout("codex")
    assert str(exc.value) == (f"secure credential storage failed: {type(error).__name__}")


@pytest.mark.parametrize(
    "error",
    [{"message": "access denied by provider", "code": 7}, {"code": 7}],
)
def test_poll_login_reports_an_error_object(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, error: dict
) -> None:
    # An upstream {"error": {...}} object is reported, not raised (#1085, A295).
    monkeypatch.setattr(
        cliproxy,
        "_management_request",
        lambda *args, **kwargs: {"status": "error", "error": error},
    )
    poll = cliproxy.poll_login("state")
    assert poll["state"] == "error"
    assert isinstance(poll["error"], str)
    assert poll["error"] == error.get("message", "login failed")


def test_proxy_http_error_reads_an_error_object(monkeypatch: pytest.MonkeyPatch) -> None:
    # A proxy error answer {"error": {"message": ...}} gives its message, not the dict's repr.
    class Resp:
        text = "raw body"

        @staticmethod
        def json() -> dict:
            return {"error": {"message": "quota exceeded", "type": "limit"}}

    assert cliproxy._error_text(Resp()) == "quota exceeded"  # type: ignore[arg-type]


@pytest.mark.slow
def test_cli_proxy_interrupt_exit_130_and_child_cleanup(tmp_path: Path) -> None:
    home = tmp_path / "home"
    mock_bin = tmp_path / "waiting_proxy.py"
    pid_file = tmp_path / "child.pid"
    mock_bin.write_text(
        f"import os, time\nopen({str(pid_file)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n"
    )
    _install_child_runtime(tmp_path)
    env = os.environ.copy()
    env.pop("CUTPOINT_CLIPROXY_PORT", None)
    env["CUTPOINT_HOME"] = str(home)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        env["CUTPOINT_CLIPROXY_PORT"] = str(probe.getsockname()[1])
    env["CUTPOINT_CLIPROXY_BINARY"] = sys.executable
    env["CUTPOINT_TEST_DAEMON_SCRIPT"] = str(mock_bin)
    env["CUTPOINT_TEST_KEYRING_FILE"] = str(tmp_path / "keyring.json")
    env["PYTHON_KEYRING_BACKEND"] = "synthetic_keyring.Backend"
    env["PYTHONPATH"] = os.pathsep.join(
        (str(tmp_path / "test_child_modules"), str(Path(__file__).parents[1] / "src"))
    )
    bootstrap = (
        "import cutpoint.assistant.cliproxy as cp\n"
        "cp._ensure_credential_prefixes=lambda:None\n"
        "from cutpoint.cli import main; raise SystemExit(main(['proxy']))\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", bootstrap],
        env=env,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0,
    )
    try:
        child_pid = _read_pid(pid_file)
        with _pid_kept(child_pid):
            try:
                parent.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
                assert parent.wait(timeout=10) == 130
                _wait_daemon_gone(child_pid)  # the daemon was stopped with it
            finally:
                # a failed test leaves no sleeping daemon; on Windows the held handle keeps the
                # pid ours, on POSIX a bare pid is not reused without a wraparound
                if procs.pid_alive(child_pid):
                    with contextlib.suppress(OSError):
                        os.kill(child_pid, signal.SIGTERM)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()


@pytest.mark.slow
def test_parent_hardkill_leaves_no_plaintext_after_guardian_finalizes(
    temp_home: Path,
    credential_ring: FakeCredentialRing,
    tmp_path: Path,
) -> None:
    root = cliproxy.cliproxy_dir()
    auth = _seed_proxy_auth(root, "codex-user.json", "old-token")
    port = cliproxy.port()
    pid_file = tmp_path / "daemon.pid"
    script = tmp_path / "hardkill_daemon.py"
    script.write_text(
        "\n".join(
            (
                "import json, socket, sys, time",
                "from pathlib import Path",
                "cfg = json.loads(Path(sys.argv[2]).read_text())",
                "auth = Path(cfg['oauth']['auth-dir']) / 'codex-user.json'",
                "auth.write_text(json.dumps({'refresh_token':'rotated-before-hardkill'}))",
                "listener = socket.socket()",
                "listener.bind(('127.0.0.1', cfg['server']['port']))",
                "listener.listen()",
                f"Path({str(pid_file)!r}).write_text(str(__import__('os').getpid()))",
                "time.sleep(60)",
            )
        ),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["CUTPOINT_HOME"] = str(temp_home)
    env["CUTPOINT_CLIPROXY_BINARY"] = sys.executable
    env["CUTPOINT_TEST_DAEMON_SCRIPT"] = str(script)
    bootstrap = (
        "import cutpoint.assistant.cliproxy as cp\n"
        "cp._ensure_credential_prefixes=lambda:None\n"
        "cp.run()\n"
    )
    parent = subprocess.Popen([sys.executable, "-c", bootstrap], env=env)
    try:
        daemon_pid = _read_pid(pid_file)
        with _pid_kept(daemon_pid):
            try:
                parent.kill()
                parent.wait(timeout=10)

                deadline = time.monotonic() + 20
                while auth.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                assert not auth.exists()
                _wait_daemon_gone(daemon_pid)  # it held the port
            finally:
                # it would hold the port for 60 s; the same pid note as in the test above
                if procs.pid_alive(daemon_pid):
                    with contextlib.suppress(OSError):
                        os.kill(daemon_pid, signal.SIGTERM)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))

        store = CredentialStore(root)
        store.prepare()
        assert json.loads(auth.read_text(encoding="utf-8"))["refresh_token"] == (
            "rotated-before-hardkill"
        )
        store.finish()
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()


def test_custom_port_18317_status_without_starting_or_download(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUTPOINT_CLIPROXY_PORT", "18317")
    assert cliproxy.port() == 18317
    assert cliproxy.base_url() == "https://127.0.0.1:18317"

    st = cliproxy.status("codex")
    assert st["provider"] == "codex"
    assert st["logged_in"] is False
    assert "cutpoint proxy not running" in (st["error"] or "")

    tools_dir = temp_home / "tools" / "cliproxy"
    assert not tools_dir.exists()


def test_statuses_distinguishes_connection_error_vs_http_error(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cliproxy._ensure_keys(target_port=18317)
    monkeypatch.setattr(cliproxy, "_is_daemon_owned", lambda: True)

    # 1. HTTP error (e.g. 401 Unauthorized)
    def http_401_request(method: str, path: str, **kwargs: object) -> dict:
        raise cliproxy.ProxyHTTPError("proxy error 401: Unauthorized")

    monkeypatch.setattr(cliproxy, "_management_request", http_401_request)
    all_st = cliproxy.statuses()
    for s in all_st:
        assert s["logged_in"] is False
        assert s["error"] == "proxy error 401: Unauthorized"

    # 2. Connection error (offline / connection refused)
    def conn_error_request(method: str, path: str, **kwargs: object) -> dict:
        raise cliproxy.ProxyConnectionError("proxy connection failed: Connection refused")

    monkeypatch.setattr(cliproxy, "_management_request", conn_error_request)
    all_st2 = cliproxy.statuses()
    for s in all_st2:
        assert s["logged_in"] is False
        assert "cutpoint proxy not running" in (s["error"] or "")


def test_ownership_guard_blocks_sending_management_key_to_unrelated_server(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = None

    received_auth_headers: list[str] = []

    class DummyHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            auth = self.headers.get("Authorization", "")
            received_auth_headers.append(auth)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"files": []}')

        def log_message(self, format_str: str, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), DummyHandler)
    monkeypatch.setenv("CUTPOINT_CLIPROXY_PORT", str(server.server_port))
    cliproxy._ensure_keys(target_port=server.server_port)
    server_thread = threading.Thread(target=server.handle_request, daemon=True)
    server_thread.start()

    try:
        assert not cliproxy._is_daemon_owned()

        with pytest.raises(cliproxy.ProxyError, match="cutpoint proxy not running"):
            cliproxy._management_request("GET", "/v8/management/credentials")

        with pytest.raises(cliproxy.ProxyError, match="cutpoint proxy not running"):
            cliproxy._client_request("POST", "/v1/chat/completions", json_data={})

        st = cliproxy.statuses()
        for s in st:
            assert "cutpoint proxy not running" in (s["error"] or "")

        assert len(received_auth_headers) == 0
    finally:
        server.server_close()


def test_prefix_setup_not_called_in_chat_or_list_models(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cliproxy._ensure_keys(target_port=8317)

    prefix_called: list[bool] = []
    monkeypatch.setattr(
        cliproxy,
        "_ensure_credential_prefixes",
        lambda: prefix_called.append(True),
    )

    fake_creds = {"files": [{"name": "claude.json", "provider": "claude", "prefix": "claude"}]}
    fake_models = {
        "models": [{"id": "claude/claude-3-5-sonnet", "display_name": "Claude 3.5 Sonnet"}]
    }

    monkeypatch.setattr(
        cliproxy,
        "_management_request",
        lambda method, path, **kwargs: (
            fake_creds if path == "/v8/management/credentials" else fake_models
        ),
    )
    monkeypatch.setattr(
        cliproxy,
        "_client_request",
        lambda method, path, **kwargs: {"choices": []},
    )

    models = cliproxy.list_models("claude-code")
    assert len(models) == 1
    assert prefix_called == []

    cliproxy.chat("claude-code", {"model": "claude-3-5-sonnet", "messages": []})
    assert prefix_called == []


def test_run_refuses_a_port_in_use_before_writing_keys_or_config(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUTPOINT_CLIPROXY_BINARY", sys.executable)
    monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", lambda: pytest.fail("started"))
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        busy = holder.getsockname()[1]
        with pytest.raises(cliproxy.ProxyError, match=f"port {busy} is already in use"):
            cliproxy.run(port=busy)
    assert not cliproxy.keys_path().exists()
    assert not cliproxy.config_path().exists()


class _StuckGuardian:
    """A supervisor that never exits: every ``wait`` times out."""

    stdin = None

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.terminated = False

    def poll(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        raise subprocess.TimeoutExpired("guardian", timeout or 0)

    def terminate(self) -> None:
        self.terminated = True


_HOOKED = [
    signal.SIGINT,
    signal.SIGTERM,
    *([signal.SIGBREAK] if hasattr(signal, "SIGBREAK") else []),
]


@pytest.fixture
def stuck_run(temp_home: Path, monkeypatch: pytest.MonkeyPatch):
    """``run()`` with a guardian that never exits and Ctrl+C during startup; yields the
    guardians started and the signal handlers before (restored afterwards whatever happens)."""
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("run() hooks the signals only on the main thread")
    monkeypatch.setenv("CUTPOINT_CLIPROXY_BINARY", sys.executable)
    started: list[_StuckGuardian] = []

    def popen(*args: object, **kwargs: object) -> _StuckGuardian:
        started.append(_StuckGuardian())
        return started[-1]

    def interrupted() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cliproxy.subprocess, "Popen", popen)
    monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", interrupted)
    before = {sig: signal.getsignal(sig) for sig in _HOOKED}
    try:
        yield started, before
    finally:
        for sig, handler in before.items():
            signal.signal(sig, handler)


def test_run_reports_a_supervisor_stuck_in_credential_cleanup(stuck_run) -> None:
    started, _ = stuck_run
    with pytest.raises(cliproxy.ProxyError, match="did not finish credential cleanup"):
        cliproxy.run()
    assert started and started[0].terminated


def test_run_restores_the_signal_handlers_when_the_supervisor_is_stuck(stuck_run) -> None:
    _, before = stuck_run
    with pytest.raises(cliproxy.ProxyError):
        cliproxy.run()
    assert {sig: signal.getsignal(sig) for sig in _HOOKED} == before


def test_run_keeps_the_startup_error_when_the_cleanup_also_fails(
    stuck_run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The deadline error is not hidden by the stop of a supervisor stuck in prepare() (#577)."""
    started, _ = stuck_run
    monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", lambda: None)

    def deadline(proc: object) -> None:
        raise cliproxy.ProxyConnectionError("did not become ready within 120 s")

    monkeypatch.setattr(cliproxy, "_wait_until_ready", deadline)
    with pytest.raises(cliproxy.ProxyConnectionError, match="did not become ready"):
        cliproxy.run()
    assert started and started[0].terminated


class _ExitsThenStuck(_StuckGuardian):
    """Exits with 0 on the first wait of ``run()``; later waits time out."""

    def __init__(self) -> None:
        super().__init__()
        self.waits = 0

    def wait(self, timeout: float | None = None) -> int:
        self.waits += 1
        if self.waits == 1:
            return 0
        return super().wait(timeout)


def test_run_raises_a_cleanup_failure_after_a_successful_run(
    stuck_run, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", lambda: None)
    monkeypatch.setattr(cliproxy, "_wait_until_ready", lambda proc: None)
    monkeypatch.setattr(cliproxy.subprocess, "Popen", lambda *a, **k: _ExitsThenStuck())
    with pytest.raises(cliproxy.ProxyError, match="did not finish credential cleanup"):
        cliproxy.run()


class _Clock:
    """``cliproxy.time`` in a test: ``monotonic()`` moves only when a fake wait blocks."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.start = self.now = 1000.0
        monkeypatch.setattr(cliproxy, "time", self)

    def monotonic(self) -> float:
        return self.now

    @property
    def elapsed(self) -> float:
        return self.now - self.start


class _StartingGuardian:
    """A supervisor that stays alive, or exits with ``rc`` after ``polls`` polls. A wait
    returns at once; with a ``clock`` it moves it on by its whole timeout, as a real wait on a
    guardian that does not exit."""

    def __init__(
        self, *, rc: int | None = None, polls: int = 0, clock: _Clock | None = None
    ) -> None:
        self.rc, self.polls, self.clock = rc, polls, clock
        self.waits = 0

    def poll(self) -> int | None:
        if self.rc is not None and self.polls <= 0:
            return self.rc
        self.polls -= 1
        return None

    def wait(self, timeout: float | None = None) -> int:
        self.waits += 1
        if self.clock is not None:
            self.clock.now += timeout or 0
        raise subprocess.TimeoutExpired("guardian", timeout or 0)


def _not_ready(calls: list[int], ready_after: int | None = None):
    def ensure() -> None:
        calls.append(1)
        if ready_after is None or len(calls) <= ready_after:
            raise cliproxy.ProxyConnectionError("connection refused")

    return ensure


def test_startup_keeps_waiting_while_a_slow_supervisor_is_alive(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The old fixed 40 attempts gave up on a healthy but slow start (#577)."""
    calls: list[int] = []
    monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", _not_ready(calls, 100))
    monkeypatch.setattr(cliproxy, "_STARTUP_NOTICE", 0.0)
    with caplog.at_level("INFO", logger=cliproxy.logger.name):
        cliproxy._wait_until_ready(_StartingGuardian())
    assert len(calls) == 101
    notices = [r for r in caplog.records if r.name == cliproxy.logger.name]
    assert [r.levelname for r in notices] == ["INFO"]  # one notice, however long the wait


def test_startup_fails_fast_when_the_supervisor_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", _not_ready(calls))
    clock = _Clock(monkeypatch)
    guardian = _StartingGuardian(rc=3, polls=2, clock=clock)
    with pytest.raises(cliproxy.ProxyError, match="non-zero code 3 before the proxy was ready"):
        cliproxy._wait_until_ready(guardian)
    assert len(calls) == 2
    # one retry wait per refused probe, then the exit is seen: long before the deadline
    assert guardian.waits == 2 and clock.elapsed == pytest.approx(2 * cliproxy._STARTUP_RETRY)
    assert clock.elapsed < cliproxy._STARTUP_TIMEOUT


def test_a_startup_failure_shows_the_redacted_daemon_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secret = "synthetic-client-key-0001"
    monkeypatch.setattr(cliproxy.keys, "_SEEN", set())
    cliproxy.keys._remember(secret)  # as the launcher does when it reads the keys
    home = tmp_path / "cliproxy"
    home.mkdir(mode=0o700)
    (home / _proxy_guardian.OUTPUT_FILE).write_text(
        f"using {secret}\nfatal: synthetic bind error\n", encoding="utf-8"
    )
    monkeypatch.setattr(cliproxy, "cliproxy_dir", lambda: home)
    monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", _not_ready([]))
    with pytest.raises(cliproxy.ProxyError) as caught:
        cliproxy._wait_until_ready(_StartingGuardian(rc=3))
    message = str(caught.value)
    assert message.startswith("CLIProxyAPI supervisor exited with non-zero code 3")
    assert "fatal: synthetic bind error" in message
    assert secret not in message and "[redacted]" in message


def test_startup_returns_when_the_supervisor_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", lambda: pytest.fail("probed"))
    cliproxy._wait_until_ready(_StartingGuardian(rc=0))


def test_startup_gives_up_at_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(cliproxy, "_ensure_credential_prefixes", _not_ready(calls))
    clock = _Clock(monkeypatch)
    guardian = _StartingGuardian(clock=clock)
    with pytest.raises(cliproxy.ProxyConnectionError, match="did not become ready within"):
        cliproxy._wait_until_ready(guardian)
    # it kept probing until the deadline, and gave up at the first probe past it
    limit, step = cliproxy._STARTUP_TIMEOUT, cliproxy._STARTUP_RETRY
    assert limit <= clock.elapsed < limit + step
    assert len(calls) == guardian.waits + 1 >= 2


# --- start in the background, the saved-login check and ProxyLauncher (#821) ---


class FakeGuardian:
    """A stand-in for the guardian process."""

    def __init__(self, returncode: int | None = None, exit_code: int = 0) -> None:
        self.returncode = returncode
        self.exit_code = exit_code
        self.stopped = 0

    def poll(self) -> int | None:
        return self.returncode


def _fake_stop_guardian(proc: FakeGuardian) -> int:
    proc.stopped += 1
    proc.returncode = proc.exit_code
    return proc.exit_code


class FakeProxy:
    """What ``ProxyLauncher`` gets from its ``start``: counts the stops."""

    def __init__(self) -> None:
        self.stops = 0
        self.fail_stop = False
        self.exit_code: int | None = None

    def poll(self) -> int | None:
        return self.exit_code

    def die(self, code: int = 1) -> None:
        self.exit_code = code

    def stop(self) -> None:
        self.stops += 1
        if self.fail_stop:
            raise cliproxy.ProxyError("cleanup failed")


class Starter:
    """A ``ProxyLauncher`` start that records its calls; ``is_running`` answers the proxy check."""

    def __init__(self, *, saved: bool = True, running: bool = False) -> None:
        self.calls = 0
        self.started: list[FakeProxy] = []
        self.is_running = running
        self.saved = saved
        self.error: Exception | None = None
        self.entered = threading.Event()
        self.release: threading.Event | None = None

    def start(self) -> FakeProxy:
        self.calls += 1
        self.is_running = True  # the real proxy runs before its start returns
        self.entered.set()
        if self.release is not None:
            assert self.release.wait(5)
        if self.error is not None:
            self.is_running = False
            raise self.error
        proxy = FakeProxy()
        self.started.append(proxy)
        return proxy

    def launcher(self) -> cliproxy.ProxyLauncher:
        return cliproxy.ProxyLauncher(
            start=self.start, running=lambda: self.is_running, saved_login=lambda: self.saved
        )


def _write_marker(home: Path, text: str) -> None:
    folder = home / "cliproxy"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "credentials-runtime.json").write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("marker", "expected"),
    [
        (None, False),
        ('{"managed": ["codex-a.json"]}', True),
        ('{"managed": []}', False),
        ('{"managed": "codex-a.json"}', False),
        ("[1, 2]", False),
        ("{not json", False),
    ],
    ids=["absent", "one-file", "no-files", "wrong-type", "not-an-object", "malformed"],
)
def test_a_saved_login_is_a_credentials_marker_that_names_files(
    temp_home: Path, marker: str | None, expected: bool
) -> None:
    if marker is not None:
        _write_marker(temp_home, marker)
    assert cliproxy.has_saved_login() is expected


def _fake_launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, exited: int | None = None, ready=None
) -> list[FakeGuardian]:
    """Stub the launch: every spawn makes a new guardian (listed in the result)."""
    spawned: list[FakeGuardian] = []

    def spawn(cmd: list[str], cwd: Path) -> FakeGuardian:
        spawned.append(FakeGuardian(returncode=exited))
        return spawned[-1]

    monkeypatch.setattr(cliproxy, "_prepare_launch", lambda home, port: (["g"], tmp_path))
    monkeypatch.setattr(cliproxy, "_spawn_guardian", spawn)
    monkeypatch.setattr(cliproxy, "_wait_until_ready", ready or (lambda proc, **kw: None))
    monkeypatch.setattr(cliproxy, "_stop_guardian", _fake_stop_guardian)
    return spawned


def test_start_waits_for_the_proxy_and_holds_the_launch_lock_until_stop(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spawned = _fake_launch(monkeypatch, tmp_path)

    running = cliproxy.start()
    assert running.poll() is None
    with pytest.raises(cliproxy.ProxyError, match="already running"):
        cliproxy.start()  # the launch lock is held by the first
    running.stop()
    assert spawned[0].stopped == 1
    cliproxy.start().stop()  # the lock was freed


def test_a_proxy_that_does_not_come_up_is_stopped_and_frees_the_lock(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def never_ready(_proc: object, **_kw: object) -> None:
        raise cliproxy.ProxyError("CLIProxyAPI did not start in time")

    spawned = _fake_launch(monkeypatch, tmp_path, ready=never_ready)
    with pytest.raises(cliproxy.ProxyError, match="did not start in time"):
        cliproxy.start()
    assert spawned[0].stopped == 1

    monkeypatch.setattr(cliproxy, "_wait_until_ready", lambda proc, **kw: None)
    cliproxy.start().stop()  # no lock left behind


def test_a_guardian_that_exits_while_starting_is_an_error_and_frees_the_lock(
    temp_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_launch(monkeypatch, tmp_path, exited=0)
    with pytest.raises(cliproxy.ProxyError, match="exited with code 0"):
        cliproxy.start()
    _fake_launch(monkeypatch, tmp_path)
    cliproxy.start().stop()


def test_the_launcher_starts_the_proxy_when_none_runs_and_stops_it_on_shutdown() -> None:
    starter = Starter()
    launcher = starter.launcher()
    assert launcher.ensure() is True
    assert launcher.ensure() is False  # now it runs
    assert starter.calls == 1
    launcher.shutdown()
    launcher.shutdown()
    assert [p.stops for p in starter.started] == [1]


def test_the_launcher_starts_for_a_saved_login_only_when_asked_to() -> None:
    starter = Starter(saved=False)
    launcher = starter.launcher()
    assert launcher.ensure(logged_in_only=True) is False
    assert starter.calls == 0

    starter.saved = True
    assert launcher.ensure(logged_in_only=True) is True
    assert starter.calls == 1


def test_the_launcher_uses_a_proxy_that_already_runs_and_never_stops_it() -> None:
    starter = Starter(running=True)
    launcher = starter.launcher()
    assert launcher.ensure() is False
    assert launcher.ensure(logged_in_only=True) is False
    launcher.shutdown()
    assert starter.calls == 0 and starter.started == []


def test_a_proxy_of_ours_that_exits_is_freed_and_a_later_request_starts_a_new_one() -> None:
    starter = Starter()
    launcher = starter.launcher()
    launcher.ensure()
    first = starter.started[0]
    first.die(1)
    starter.is_running = False
    assert launcher.running() is False
    assert first.stops == 1  # its launch lock is freed as soon as the exit is noticed
    assert launcher.ensure() is True
    assert starter.calls == 2
    launcher.shutdown()
    assert [p.stops for p in starter.started] == [1, 1]


def test_wait_for_start_blocks_only_while_our_own_start_is_in_flight() -> None:
    starter = Starter()
    launcher = starter.launcher()
    launcher.wait_for_start()  # nothing starting: returns at once

    starter.release = threading.Event()
    first = threading.Thread(target=launcher.ensure)
    first.start()
    assert starter.entered.wait(5)
    done = threading.Event()

    def wait() -> None:
        launcher.wait_for_start()
        done.set()

    waiter = threading.Thread(target=wait)
    waiter.start()
    assert not done.wait(0.2)
    starter.release.set()
    assert done.wait(5)
    first.join(5)
    waiter.join(5)
    launcher.wait_for_start()  # done: returns at once
    launcher.shutdown()


def test_waiting_for_the_proxy_stops_at_once_when_the_server_is_stopping() -> None:
    stopping = threading.Event()
    stopping.set()
    with pytest.raises(cliproxy.ProxyError, match="stopping"):
        cliproxy._wait_until_ready(FakeGuardian(), cancel=stopping)


def test_a_request_during_a_start_waits_for_it_instead_of_returning_early() -> None:
    starter = Starter()
    starter.release = threading.Event()
    launcher = starter.launcher()
    first = threading.Thread(target=launcher.ensure)
    first.start()
    assert starter.entered.wait(5)
    assert starter.is_running  # the proxy answers "running" before the start returned

    done = threading.Event()
    results: list[bool] = []

    def second() -> None:
        results.append(launcher.ensure())
        done.set()

    waiter = threading.Thread(target=second)
    waiter.start()
    assert not done.wait(0.2)  # still waiting for the start in progress
    starter.release.set()
    assert done.wait(5)
    first.join(5)
    waiter.join(5)
    assert results == [False] and starter.calls == 1
    launcher.shutdown()


def test_concurrent_requests_start_the_proxy_once() -> None:
    starter = Starter()
    starter.release = threading.Event()
    launcher = starter.launcher()
    results: list[bool] = []
    threads = [threading.Thread(target=lambda: results.append(launcher.ensure())) for _ in range(5)]
    for thread in threads:
        thread.start()
    assert starter.entered.wait(5)
    time.sleep(0.05)  # the others queue behind the start in progress
    assert starter.calls == 1
    starter.release.set()
    for thread in threads:
        thread.join(5)
    assert starter.calls == 1
    assert sorted(results) == [False] * 4 + [True]
    launcher.shutdown()
    assert starter.started[0].stops == 1


def test_a_start_that_finishes_after_shutdown_is_stopped_at_once() -> None:
    starter = Starter()
    starter.release = threading.Event()
    launcher = starter.launcher()
    errors: list[Exception] = []

    def ask() -> None:
        try:
            launcher.ensure()
        except cliproxy.ProxyError as err:
            errors.append(err)

    thread = threading.Thread(target=ask)
    thread.start()
    assert starter.entered.wait(5)
    launcher.shutdown()  # the UI exits while the proxy starts
    starter.release.set()
    thread.join(5)
    assert [p.stops for p in starter.started] == [1]
    assert len(errors) == 1 and "stopping" in str(errors[0])


def test_the_launcher_refuses_to_start_after_shutdown() -> None:
    starter = Starter()
    launcher = starter.launcher()
    launcher.shutdown()
    with pytest.raises(cliproxy.ProxyError, match="stopping"):
        launcher.ensure()
    assert starter.calls == 0


def test_a_start_failure_reaches_the_caller_and_the_next_request_tries_again() -> None:
    starter = Starter()
    starter.error = cliproxy.ProxyError("port 18317 is already in use")
    launcher = starter.launcher()
    with pytest.raises(cliproxy.ProxyError, match="already in use"):
        launcher.ensure()
    assert starter.started == []

    starter.error = None
    assert launcher.ensure() is True
    assert starter.calls == 2
    launcher.shutdown()
    assert starter.started[0].stops == 1


def test_a_proxy_that_fails_to_stop_on_shutdown_is_logged_not_raised(
    caplog: pytest.LogCaptureFixture,
) -> None:
    starter = Starter()
    launcher = starter.launcher()
    launcher.ensure()
    starter.started[0].fail_stop = True
    launcher.shutdown()
    assert [r.levelno for r in caplog.records] == [logging.WARNING]


def test_shutdown_during_a_start_ends_it_stops_the_guardian_and_frees_the_lock(
    temp_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    waiting = threading.Event()
    launcher = cliproxy.ProxyLauncher(running=lambda: False)

    def wait_for_cancel(_proc: object, *, cancel: threading.Event | None = None) -> None:
        assert cancel is not None
        waiting.set()
        assert cancel.wait(5)
        raise cliproxy.ProxyError("the server is stopping")

    spawned = _fake_launch(monkeypatch, tmp_path, ready=wait_for_cancel)
    errors: list[Exception] = []

    def ask() -> None:
        try:
            launcher.ensure()
        except cliproxy.ProxyError as err:
            errors.append(err)

    thread = threading.Thread(target=ask)
    thread.start()
    assert waiting.wait(5)
    launcher.shutdown()
    thread.join(5)
    assert not thread.is_alive()
    assert [str(e) for e in errors] == ["the server is stopping"]
    assert spawned[0].stopped == 1

    monkeypatch.setattr(cliproxy, "_wait_until_ready", lambda proc, **kw: None)
    cliproxy.start().stop()  # the launch lock was freed


@pytest.mark.parametrize("call", ["_client_request", "_management_request"])
def test_a_proxy_http_error_carries_the_response_status(
    monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    class _Resp:
        ok = False
        status_code = 422
        text = "nope"

        def json(self) -> dict:
            return {"error": "Extra inputs are not permitted"}

    class _Sess:
        def request(self, *args: object, **kwargs: object) -> _Resp:
            return _Resp()

    monkeypatch.setattr(cliproxy, "_is_daemon_owned", lambda: True)
    monkeypatch.setattr(cliproxy, "_load_keys", lambda: ("m", "c"))
    monkeypatch.setattr(cliproxy, "_session", lambda: _Sess())
    with pytest.raises(cliproxy.ProxyHTTPError) as exc:
        getattr(cliproxy, call)("POST", "/v1/x", json_data={})
    assert exc.value.status == 422
