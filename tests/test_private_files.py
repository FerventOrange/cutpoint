"""Private proxy paths enforce current-user-only access on each platform."""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cutpoint.assistant import private_files
from cutpoint.assistant.private_files import (
    Checked,
    private_directory,
    private_file,
    stamp,
    write_private,
)


@pytest.mark.parametrize(
    ("error_code", "expected"),
    [(2, FileNotFoundError), (3, FileNotFoundError), (5, PermissionError)],
)
def test_windows_open_distinguishes_missing_credentials_from_denied_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_code: int, expected: type[OSError]
) -> None:
    """Concurrent deletion must be distinguishable without hiding denied credential access."""
    invalid_handle = ctypes.c_void_p(-1).value
    monkeypatch.setattr(
        private_files,
        "_windows_api",
        lambda: (
            SimpleNamespace(get_last_error=lambda: error_code),
            SimpleNamespace(HANDLE=ctypes.c_void_p),
            SimpleNamespace(CreateFileW=lambda *args: invalid_handle),
            None,
        ),
    )
    with pytest.raises(expected):
        private_files._win_open(tmp_path / "credential.json", False)


def _fake_ancestor_api(monkeypatch: pytest.MonkeyPatch, refused: Path, failure: str | None) -> None:
    """Every ancestor opens as a folder, except `refused`, which fails at the chosen step."""
    opened: dict[int, str] = {}

    def create_file(path: str, *args: object) -> int:
        if failure == "create" and path == str(refused):
            return ctypes.c_void_p(-1).value
        opened[len(opened) + 1] = path
        return len(opened)

    def get_file_information(handle: int, info: object) -> int:
        if failure == "read" and opened[handle] == str(refused):
            return 0
        attributes = 0x10
        if opened[handle] == str(refused):
            attributes = {"reparse": 0x410, "file": 0x20}.get(failure or "", 0x10)
        info._obj.attributes = attributes  # type: ignore[attr-defined]
        return 1

    monkeypatch.setattr(
        private_files,
        "_windows_api",
        lambda: (
            SimpleNamespace(
                get_last_error=lambda: 5, byref=ctypes.byref, Structure=ctypes.Structure
            ),
            SimpleNamespace(HANDLE=ctypes.c_void_p, DWORD=ctypes.c_ulong),
            SimpleNamespace(
                CreateFileW=create_file,
                GetFileInformationByHandle=get_file_information,
                CloseHandle=lambda handle: 1,
            ),
            None,
        ),
    )


def test_windows_ancestor_error_names_the_refused_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Bug #1283: a refused ancestor (such as on a scratch drive) must be named in the error."""
    target = tmp_path / "scratch" / "credential.json"
    _fake_ancestor_api(monkeypatch, target.parent, "create")
    with (
        caplog.at_level(logging.DEBUG, logger="cutpoint.assistant.private_files"),
        pytest.raises(PermissionError, match="cannot safely inspect") as excinfo,
    ):
        private_files._win_check_ancestors(target)
    assert str(target.parent) in str(excinfo.value)
    assert str(excinfo.value) == (
        f'cannot safely inspect private path: cannot open "{target.parent}"'
    )
    assert "Windows error 5" in caplog.text


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("read", 'cannot safely inspect private path: cannot read "{folder}"'),
        ("reparse", 'unsafe private path: "{folder}" is a reparse point'),
        ("file", 'unsafe private path: "{folder}" is not a folder'),
    ],
)
def test_windows_ancestor_checks_name_the_refused_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, message: str
) -> None:
    """Bug #1283: each refused ancestor check names the folder that failed."""
    target = tmp_path / "scratch" / "credential.json"
    _fake_ancestor_api(monkeypatch, target.parent, failure)
    with pytest.raises(PermissionError) as excinfo:
        private_files._win_check_ancestors(target)
    assert str(excinfo.value) == message.format(folder=target.parent)


@pytest.mark.parametrize(
    ("owner_sid", "expected"),
    [("user", False), ("token-owner", True)],
)
def test_windows_normalizes_only_token_default_owner(owner_sid: str, expected: bool) -> None:
    """Only the current token's default owner group may be normalized to TokenUser."""
    assert (
        private_files._win_owner_needs_normalization(owner_sid, "user", "token-owner") is expected
    )


def test_windows_rejects_foreign_owner_without_takeover() -> None:
    with pytest.raises(PermissionError, match="different owner"):
        private_files._win_owner_needs_normalization("foreign", "user", "token-owner")


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_posix_directory_and_file_modes_are_private(tmp_path: Path) -> None:
    root = tmp_path / "private"
    private_directory(root)
    assert root.stat().st_mode & 0o777 == 0o700

    secret = root / "secret"
    secret.write_text("synthetic", encoding="utf-8")
    private_file(secret)
    assert secret.stat().st_mode & 0o777 == 0o600


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode and hard-link semantics")
def test_posix_rejects_symlinks_and_hardlinks_before_chmod(tmp_path: Path) -> None:
    root = tmp_path / "private"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("synthetic", encoding="utf-8")
    linked = root / "linked"
    linked.symlink_to(outside)
    with pytest.raises(OSError):
        private_file(linked)

    alias = root / "alias"
    os.link(outside, alias)
    before = outside.stat().st_mode & 0o777
    with pytest.raises(OSError):
        private_file(alias)
    assert outside.stat().st_mode & 0o777 == before
    target_dir = tmp_path / "outside-dir"
    target_dir.mkdir()
    directory_link = root / "directory-link"
    directory_link.symlink_to(target_dir, target_is_directory=True)
    with pytest.raises(OSError):
        private_directory(directory_link)


def _windows_security(
    path: Path, *, check_protected: bool = True
) -> tuple[str, str, str, list[tuple[str, int, int]]]:
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    kernel.OpenProcessToken.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    advapi.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi.GetTokenInformation.restype = wintypes.BOOL
    advapi.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR)]
    advapi.ConvertSidToStringSidW.restype = wintypes.BOOL
    advapi.GetSecurityInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi.GetSecurityInfo.restype = wintypes.DWORD
    advapi.GetSecurityDescriptorControl.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.WORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi.GetSecurityDescriptorControl.restype = wintypes.BOOL
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    token = wintypes.HANDLE()
    assert kernel.OpenProcessToken(kernel.GetCurrentProcess(), 0x0008, ctypes.byref(token))
    token_sids = []
    try:
        for info_class in (1, 4):
            buffer = ctypes.create_string_buffer(4096)
            needed = wintypes.DWORD()
            assert advapi.GetTokenInformation(
                token, info_class, buffer, len(buffer), ctypes.byref(needed)
            )
            sid = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_void_p))[0]
            current = wintypes.LPWSTR()
            assert advapi.ConvertSidToStringSidW(sid, ctypes.byref(current))
            try:
                token_sids.append(current.value)
            finally:
                kernel.LocalFree(ctypes.cast(current, ctypes.c_void_p))
        current_sid, token_owner_sid = token_sids
    finally:
        kernel.CloseHandle(token)
    handle = kernel.CreateFileW(str(path), 0x00020000, 0x7, None, 3, 0x02000000 | 0x00200000, None)
    assert handle != wintypes.HANDLE(-1).value
    owner, dacl, descriptor = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    try:
        assert (
            advapi.GetSecurityInfo(
                handle,
                1,
                1 | 4,
                ctypes.byref(owner),
                None,
                ctypes.byref(dacl),
                None,
                ctypes.byref(descriptor),
            )
            == 0
        )
        control, revision = wintypes.WORD(), wintypes.DWORD()
        assert advapi.GetSecurityDescriptorControl(
            descriptor, ctypes.byref(control), ctypes.byref(revision)
        )
        if check_protected:
            assert control.value & 0x1000
        owner_text = wintypes.LPWSTR()
        assert advapi.ConvertSidToStringSidW(owner, ctypes.byref(owner_text))
        try:
            owner_sid = owner_text.value
        finally:
            kernel.LocalFree(ctypes.cast(owner_text, ctypes.c_void_p))
        base = dacl.value
        ace_count = ctypes.cast(base + 4, ctypes.POINTER(ctypes.c_ushort))[0]
        aces = []
        offset = 8
        for _ in range(ace_count):
            ace_type = ctypes.cast(base + offset, ctypes.POINTER(ctypes.c_ubyte))[0]
            ace_flags = ctypes.cast(base + offset + 1, ctypes.POINTER(ctypes.c_ubyte))[0]
            ace_size = ctypes.cast(base + offset + 2, ctypes.POINTER(ctypes.c_ushort))[0]
            assert ace_type == 0
            mask = ctypes.cast(base + offset + 4, ctypes.POINTER(ctypes.c_ulong))[0]
            ace_sid = wintypes.LPWSTR()
            assert advapi.ConvertSidToStringSidW(base + offset + 8, ctypes.byref(ace_sid))
            try:
                aces.append((ace_sid.value, ace_flags, mask))
            finally:
                kernel.LocalFree(ctypes.cast(ace_sid, ctypes.c_void_p))
            offset += ace_size
        return current_sid, token_owner_sid, owner_sid, aces
    finally:
        if descriptor:
            kernel.LocalFree(descriptor)
        kernel.CloseHandle(handle)


@pytest.mark.skipif(os.name != "nt", reason="requires native Windows ACLs")
def test_windows_replaces_broad_dacl_and_children_inherit_user_only(tmp_path: Path) -> None:
    root = tmp_path / "private"
    root.mkdir()
    original_owner = _windows_security(root, check_protected=False)[2]
    private_directory(root)
    current_sid, token_owner_sid, owner_sid, directory_aces = _windows_security(root)
    assert original_owner in {current_sid, token_owner_sid}
    assert owner_sid == current_sid
    assert directory_aces == [(current_sid, 0x03, 0x1F01FF)]
    child = root / "child"
    child.mkdir()
    _, token_owner_sid, child_owner, inherited_child_aces = _windows_security(
        child, check_protected=False
    )
    assert child_owner in {current_sid, token_owner_sid}
    assert len(inherited_child_aces) == 1
    assert inherited_child_aces[0][0] == current_sid
    assert inherited_child_aces[0][1] & 0x10

    private_directory(child)
    _, _, child_owner, child_aces = _windows_security(child)
    assert child_owner == current_sid
    assert child_aces == [(current_sid, 0x03, 0x1F01FF)]

    inherited_file = child / "inherited"
    inherited_file.write_text("synthetic", encoding="utf-8")
    _, token_owner_sid, inherited_owner, inherited_file_aces = _windows_security(
        inherited_file, check_protected=False
    )
    assert inherited_owner in {current_sid, token_owner_sid}
    assert len(inherited_file_aces) == 1
    assert inherited_file_aces[0][0] == current_sid
    assert inherited_file_aces[0][1] & 0x10

    private_file(inherited_file)
    _, _, protected_file_owner, protected_file_aces = _windows_security(inherited_file)
    assert protected_file_owner == current_sid
    assert protected_file_aces == [(current_sid, 0, 0x1F01FF)]


def _set_dacl(path: Path, sddl: str) -> None:
    """Give ``path`` the DACL of ``sddl`` (protected when it starts ``D:P``)."""
    ctypes_, wintypes_, kernel32, advapi32 = private_files._windows_api()
    handle = kernel32.CreateFileW(
        str(path), 0x00040000 | 0x00020000, 0x7, None, 3, 0x02000000 | 0x00200000, None
    )
    assert handle != wintypes_.HANDLE(-1).value
    descriptor, dacl = ctypes_.c_void_p(), ctypes_.c_void_p()
    present, defaulted = wintypes_.BOOL(), wintypes_.BOOL()
    try:
        assert advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl, 1, ctypes_.byref(descriptor), None
        )
        assert advapi32.GetSecurityDescriptorDacl(
            descriptor, ctypes_.byref(present), ctypes_.byref(dacl), ctypes_.byref(defaulted)
        )
        protection = 0x80000000 if sddl.startswith("D:P") else 0x20000000
        assert advapi32.SetSecurityInfo(handle, 1, 4 | protection, None, None, dacl, None) == 0
    finally:
        if descriptor:
            kernel32.LocalFree(descriptor)
        kernel32.CloseHandle(handle)


def _count_security_changes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the SECURITY_INFORMATION flags of every SetSecurityInfo call (the real one runs)."""
    ctypes_, wintypes_, kernel32, advapi32 = private_files._windows_api()
    changes: list[int] = []

    def set_security(handle: int, kind: int, flags: int, *args: object) -> int:
        changes.append(flags)
        return advapi32.SetSecurityInfo(handle, kind, flags, *args)

    monkeypatch.setattr(
        private_files,
        "_windows_api",
        lambda: (ctypes_, wintypes_, kernel32, _Delegate(advapi32, SetSecurityInfo=set_security)),
    )
    return changes


@pytest.mark.skipif(os.name != "nt", reason="requires native Windows ACLs")
@pytest.mark.parametrize(
    ("dacl", "token_owner", "changes"),
    [
        (None, False, []),  # owner-only already: left alone
        ("D:P(A;OICI;FA;;;{sid})(A;OICI;FA;;;WD)", False, [0x80000004]),  # an extra entry
        ("D:(A;OICI;FA;;;{sid})", False, [0x80000004]),  # not protected: inherits too
        (None, True, [0x00000001, 0x80000004]),  # the token's default owner
    ],
)
def test_windows_private_directory_changes_only_a_folder_not_owner_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dacl: str | None,
    token_owner: bool,
    changes: list[int],
) -> None:
    """#1941: making an owner-only folder private again re-applied its permissions to every file
    in it (slow, and it could undo for a moment those another process had just set on a new
    file); now only a folder that fails the check is changed, and it is owner-only after."""
    root = tmp_path / "private"
    private_directory(root)
    sid = _windows_security(root)[0]
    if dacl:
        _set_dacl(root, dacl.format(sid=sid))
    if token_owner:
        monkeypatch.setattr(private_files, "_win_owner_needs_normalization", lambda *a: True)
    made = _count_security_changes(monkeypatch)
    private_directory(root)
    assert made == changes
    _, _, owner_sid, aces = _windows_security(root)
    assert owner_sid == sid
    assert aces == [(sid, 0x03, 0x1F01FF)]


@pytest.mark.slow
@pytest.mark.skipif(os.name != "nt", reason="requires native Windows junctions")
def test_windows_rejects_junction_paths(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    junction = tmp_path / "junction"
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junction), str(target)], capture_output=True
    )
    if result.returncode:
        pytest.skip("Windows junction creation unavailable")
    with pytest.raises(OSError):
        private_directory(junction)


# A433: one atomic writer for the proxy's keys, config, TLS identity and stored credentials


def _entries(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_write_private_gives_owner_only_modes(tmp_path: Path) -> None:
    folder = tmp_path / "proxy"
    target = folder / "keys.json"
    write_private(target, '{"k": "fake-value"}\n')
    assert target.read_bytes() == b'{"k": "fake-value"}\n'
    assert target.stat().st_mode & 0o777 == 0o600
    assert folder.stat().st_mode & 0o777 == 0o700

    target.chmod(0o644)
    folder.chmod(0o755)
    write_private(target, b"\x00fake-bytes")
    assert target.read_bytes() == b"\x00fake-bytes"
    assert target.stat().st_mode & 0o777 == 0o600
    assert folder.stat().st_mode & 0o777 == 0o700
    assert _entries(folder) == ["keys.json"]


def test_write_private_makes_the_temp_file_private_before_any_byte(tmp_path: Path) -> None:
    target = tmp_path / "proxy-key.pem"
    seen: list[tuple[str, int, int]] = []

    def check(path: Path) -> os.stat_result:
        info = private_file(path)
        seen.append((Path(path).name, info.st_size, info.st_mode & 0o777))
        return info

    write_private(target, "fake key material", file=check)
    temp_name, temp_size, temp_mode = seen[0]
    assert temp_name.startswith(".proxy-key.pem.") and temp_size == 0
    if os.name != "nt":
        assert temp_mode == 0o600
    assert seen[-1][0] == "proxy-key.pem" and seen[-1][1] == len("fake key material")


@pytest.mark.parametrize("step", ["check", "fsync", "replace"])
def test_write_private_leaves_no_temp_file_and_the_old_file_when_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    target = tmp_path / "config.json"
    write_private(target, "old")

    def deny(path: Path) -> os.stat_result:
        if Path(path).name != "config.json":
            raise PermissionError("cannot protect private Windows file")
        return private_file(path)

    def fail(*_args: object) -> None:
        raise OSError("disk full")

    checks = {"file": deny} if step == "check" else {}
    if step == "fsync":
        monkeypatch.setattr(private_files.os, "fsync", fail)
    if step == "replace":
        monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError):
        write_private(target, "new", **checks)
    assert target.read_text(encoding="utf-8") == "old"
    assert _entries(tmp_path) == ["config.json"]


def test_write_private_replaces_the_file_whole_after_syncing_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "credentials-runtime.json"
    write_private(target, "old")
    old_inode = target.stat().st_ino
    synced: list[int] = []
    real_fsync, real_replace = os.fsync, Path.replace

    def fsync(fd: int) -> None:
        synced.append(fd)
        real_fsync(fd)

    def replace(source: Path, dest: Path) -> Path:
        assert synced, "the data is synced before it replaces the file"
        assert Path(dest).read_text(encoding="utf-8") == "old"  # never partly written
        assert source.read_text(encoding="utf-8") == "new content"
        return real_replace(source, dest)

    monkeypatch.setattr(private_files.os, "fsync", fsync)
    monkeypatch.setattr(Path, "replace", replace)
    write_private(target, "new content")
    assert target.read_text(encoding="utf-8") == "new content"
    if os.name != "nt":
        assert target.stat().st_ino != old_inode  # a new file, not rewritten in place
        assert len(synced) == 2  # the file, then its folder
    assert _entries(tmp_path) == ["credentials-runtime.json"]


def test_write_private_retries_a_replace_another_program_holds_briefly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1941: on Windows a program holding the file open (a virus scanner) makes the replace
    fail for a moment; the write retries it instead of failing, and still checks the result."""
    target = tmp_path / "credentials-runtime.json"
    write_private(target, "old")
    real_replace = Path.replace
    calls: list[str] = []
    checked: list[str] = []

    def replace(source: Path, dest: Path) -> Path:
        calls.append(Path(dest).name)
        if len(calls) == 1:
            raise PermissionError(13, "The process cannot access the file", str(dest))
        return real_replace(source, dest)

    def check(path: Path) -> os.stat_result:
        checked.append(Path(path).name)
        return private_file(path)

    monkeypatch.setattr(Path, "replace", replace)
    write_private(target, "new", file=check)
    assert calls == ["credentials-runtime.json"] * 2
    assert checked[-1] == "credentials-runtime.json"  # the owner-only check ran on the result
    assert target.read_text(encoding="utf-8") == "new"
    assert _entries(tmp_path) == ["credentials-runtime.json"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks")
def test_write_private_refuses_a_symlinked_target(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text("theirs", encoding="utf-8")
    link = tmp_path / "keys.json"
    link.symlink_to(elsewhere)
    with pytest.raises(OSError):
        write_private(link, "new")
    assert elsewhere.read_text(encoding="utf-8") == "theirs"
    assert _entries(tmp_path) == ["elsewhere.json", "keys.json"]


def test_write_private_with_a_fixed_temp_creates_it_exclusively_and_keeps_it_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1233: the journaled stage of the credential store: private before any byte, never
    taken over when it exists, and left for the caller's recovery when a later step fails."""
    target, stage = tmp_path / "account.json", tmp_path / ".stage"
    seen: list[tuple[str, int, int]] = []

    def check(path: Path) -> os.stat_result:
        info = private_file(path)
        seen.append((Path(path).name, info.st_size, info.st_mode & 0o777))
        return info

    write_private(target, "fake token", temp=stage, file=check)
    assert seen[0][:2] == (".stage", 0)  # checked while still empty
    if os.name != "nt":
        assert seen[0][2] == 0o600
    assert target.read_text(encoding="utf-8") == "fake token"
    assert _entries(tmp_path) == ["account.json"]

    stage.write_text("theirs", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_private(target, "new token", temp=stage)
    assert stage.read_text(encoding="utf-8") == "theirs"
    stage.unlink()

    def fail(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        write_private(target, "new token", temp=stage)
    assert stage.read_text(encoding="utf-8") == "new token"  # kept, as a hard kill leaves it
    assert target.read_text(encoding="utf-8") == "fake token"


@pytest.mark.skipif(os.name != "nt", reason="Windows wrappers")
@pytest.mark.parametrize("kind", ["file", "directory"])
def test_windows_wrapper_errors_name_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Bug #1283: an unexpected native failure names the path, not just a generic refusal."""

    def boom(*_args: object) -> None:
        raise ValueError("native detail")

    monkeypatch.setattr(private_files, "_win_check_ancestors", boom)
    target = tmp_path / "scratch" / "credential.json"
    call = private_file if kind == "file" else private_directory
    with pytest.raises(PermissionError) as excinfo:
        call(target)
    assert f'cannot protect private Windows {kind}: "{target}"' in str(excinfo.value)
    assert "native detail" not in str(excinfo.value)


def test_windows_open_failure_names_the_path_and_logs_the_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Bug #1283: a refused open names the path and logs the Windows error code."""
    invalid_handle = ctypes.c_void_p(-1).value
    monkeypatch.setattr(
        private_files,
        "_windows_api",
        lambda: (
            SimpleNamespace(get_last_error=lambda: 5),
            SimpleNamespace(HANDLE=ctypes.c_void_p),
            SimpleNamespace(CreateFileW=lambda *args: invalid_handle),
            None,
        ),
    )
    target = tmp_path / "credential.json"
    with (
        caplog.at_level(logging.DEBUG, logger="cutpoint.assistant.private_files"),
        pytest.raises(PermissionError) as excinfo,
    ):
        private_files._win_open(target, False)
    assert str(target) in str(excinfo.value)
    assert "Windows error 5" in caplog.text


@pytest.mark.parametrize(
    "raised", ["different owner", "private Windows permissions were not applied"]
)
def test_windows_checked_names_the_path_for_any_open_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raised: str
) -> None:
    """Bug #1283: owner, DACL and other refusals inside `_win_open` get the path added once."""

    def refuse(*_args: object) -> None:
        raise PermissionError(raised)

    monkeypatch.setattr(private_files, "_win_open", refuse)
    target = tmp_path / "scratch" / "credential.json"
    with pytest.raises(PermissionError) as excinfo:
        private_files._win_checked(target, False)
    assert str(excinfo.value) == f'{raised}: "{target}"'


def test_windows_checked_does_not_repeat_a_named_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "credential.json"
    named = f'cannot safely open private path: cannot open "{target}"'

    def refuse(*_args: object) -> None:
        raise PermissionError(named)

    monkeypatch.setattr(private_files, "_win_open", refuse)
    with pytest.raises(PermissionError) as excinfo:
        private_files._win_checked(target, False)
    assert str(excinfo.value) == named


def _modify_only(path: Path) -> None:
    """Leave `path` owned by the user with only an inherited-style Modify grant (no WRITE_OWNER)."""
    user = os.environ["USERNAME"]
    path.write_text("synthetic", encoding="utf-8")
    # An elevated token (CI) makes Administrators the owner of a new file.
    subprocess.run(["icacls", str(path), "/setowner", user], check=True, capture_output=True)
    subprocess.run(
        ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:(M)"],
        check=True,
        capture_output=True,
    )


@pytest.mark.skipif(os.name != "nt", reason="Windows ACLs")
def test_windows_private_file_needs_no_write_owner_when_the_owner_is_right(tmp_path: Path) -> None:
    """Bug #1283: an owned file whose ACL gives only Modify (a second drive) is accepted."""
    target = tmp_path / "credential.json"
    _modify_only(target)
    assert private_file(target).st_size == len("synthetic")


class _Delegate:
    """The real module or DLL, with some attributes replaced."""

    def __init__(self, real: object, **replaced: object) -> None:
        self._real, self._replaced = real, replaced

    def __getattr__(self, name: str) -> object:
        return self._replaced.get(name, getattr(self._real, name))


def _deny_write_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every open that asks for WRITE_OWNER fail with access denied (error 5), whatever
    privileges the token holds (an elevated CI token may hold SeTakeOwnershipPrivilege)."""
    real_api = private_files._windows_api
    ctypes_, wintypes_, kernel32, advapi32 = real_api()
    real_create = kernel32.CreateFileW

    def create_file(path: str, access: int, *args: object) -> int:
        if access & 0x00080000:
            return wintypes_.HANDLE(-1).value
        return real_create(path, access, *args)

    monkeypatch.setattr(
        private_files,
        "_windows_api",
        lambda: (
            _Delegate(ctypes_, get_last_error=lambda: 5),
            wintypes_,
            _Delegate(kernel32, CreateFileW=create_file),
            advapi32,
        ),
    )


@pytest.mark.skipif(os.name != "nt", reason="Windows ACLs")
def test_windows_private_file_names_the_denied_ownership_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug #1283: when the owner must change but WRITE_OWNER is denied, the error says why."""
    target = tmp_path / "credential.json"
    _modify_only(target)
    monkeypatch.setattr(private_files, "_win_owner_needs_normalization", lambda *a: True)
    _deny_write_owner(monkeypatch)
    with pytest.raises(PermissionError) as excinfo:
        private_file(target)
    message = str(excinfo.value)
    assert message.startswith(f'cannot take ownership of "{target}"')
    assert message.count(str(target)) == 1


def _fake_file_ids(
    monkeypatch: pytest.MonkeyPatch, results: list[tuple[int, int] | int], indexes: list[int]
) -> list[int]:
    """Give each FileIdInfo call the next of `results` ((volume, id) or a Windows error) and each
    GetFileInformationByHandle call the next of `indexes` on volume 7. Returns the list of
    security changes made (their SECURITY_INFORMATION flags)."""
    ctypes_, wintypes_, kernel32, advapi32 = private_files._windows_api()
    last_error, changes = [0], []

    def file_id(handle: int, info_class: int, out: object, size: int) -> int:
        assert (info_class, size) == (18, 24)
        result = results.pop(0)
        if isinstance(result, int):
            last_error[0] = result
            return 0
        out._obj.volume = result[0]  # type: ignore[attr-defined]
        out._obj.file_id[:] = result[1].to_bytes(16, "little")  # type: ignore[attr-defined]
        return 1

    def file_information(handle: int, out: object) -> int:
        ok = kernel32.GetFileInformationByHandle(handle, out)
        index = indexes.pop(0)
        out._obj.volume = 7  # type: ignore[attr-defined]
        out._obj.index_high, out._obj.index_low = index >> 32, index & 0xFFFFFFFF  # type: ignore[attr-defined]
        return ok

    def set_security(handle: int, kind: int, flags: int, *args: object) -> int:
        changes.append(flags)
        return advapi32.SetSecurityInfo(handle, kind, flags, *args)

    monkeypatch.setattr(
        private_files,
        "_windows_api",
        lambda: (
            _Delegate(ctypes_, get_last_error=lambda: last_error[0]),
            wintypes_,
            _Delegate(
                kernel32,
                GetFileInformationByHandle=file_information,
                GetFileInformationByHandleEx=file_id,
            ),
            _Delegate(advapi32, SetSecurityInfo=set_security),
        ),
    )
    return changes


@pytest.mark.skipif(os.name != "nt", reason="Windows file ids")
@pytest.mark.parametrize(
    ("results", "indexes", "accepted"),
    [
        pytest.param([(7, 5), (7, 5 + (1 << 64))], [5, 5], False, id="same index, other id"),
        pytest.param([(7, 5), (7, 5)], [5, 5], True, id="same id"),
        pytest.param([87, 87], [5, 5], True, id="no file ids, same index"),
        pytest.param([87, 87], [5, 6], False, id="no file ids, other index"),
        pytest.param([87, 87], [0, 0], False, id="no file ids, no index"),
        pytest.param([(7, 5), 87], [5, 5], False, id="different methods"),
        pytest.param([5, 5], [5, 5], False, id="unexpected error"),
    ],
)
def test_windows_owner_change_needs_the_same_file_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    results: list[tuple[int, int] | int],
    indexes: list[int],
    accepted: bool,
) -> None:
    """Bug #1685: ReFS does not keep the 64-bit index unique, so the second handle must have the
    same 128-bit id; the index decides only where the volume has no such id. A refusal changes
    no permission."""
    target = tmp_path / "credential.json"
    target.write_text("synthetic", encoding="utf-8")
    monkeypatch.setattr(private_files, "_win_owner_needs_normalization", lambda *a: True)
    changes = _fake_file_ids(monkeypatch, results, indexes)
    handle = None
    try:
        if accepted:
            handle, kernel32 = private_files._win_open(target, False)
            assert len(changes) == 2  # the owner, then the DACL
        else:
            with pytest.raises(PermissionError):
                private_files._win_open(target, False)
            assert changes == []
    finally:
        if handle is not None:
            kernel32.CloseHandle(handle)


@pytest.mark.skipif(os.name != "nt", reason="Windows file ids")
def test_windows_owner_change_refuses_a_swapped_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1685 with the real file system: the same file is accepted, another file is refused."""
    target, other = tmp_path / "credential.json", tmp_path / "other.json"
    for path in (target, other):
        path.write_text("synthetic", encoding="utf-8")
    monkeypatch.setattr(private_files, "_win_owner_needs_normalization", lambda *a: True)
    private_file(target)

    ctypes_, wintypes_, kernel32, advapi32 = private_files._windows_api()

    def create_file(path: str, access: int, *args: object) -> int:
        swapped = str(other) if access & 0x00080000 else path
        return kernel32.CreateFileW(swapped, access, *args)

    fake = _Delegate(kernel32, CreateFileW=create_file)
    monkeypatch.setattr(private_files, "_windows_api", lambda: (ctypes_, wintypes_, fake, advapi32))
    with pytest.raises(PermissionError, match="unsafe private path type"):
        private_file(target)


def _fake_handles(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """POSIX descriptors stand in for the Windows handles of `_win_checked`. Returns the list
    of descriptors opened."""
    opened: list[int] = []

    def create_file(path: str, *_args: object) -> int:
        opened.append(os.open(path, os.O_RDONLY | os.O_NOFOLLOW))
        return opened[-1]

    kernel32 = SimpleNamespace(CreateFileW=create_file, CloseHandle=os.close)
    wintypes = SimpleNamespace(HANDLE=ctypes.c_void_p)
    monkeypatch.setitem(
        sys.modules, "msvcrt", SimpleNamespace(open_osfhandle=lambda handle, _flags: handle)
    )
    monkeypatch.setattr(private_files, "_windows_api", lambda: (ctypes, wintypes, kernel32, None))
    monkeypatch.setattr(
        private_files, "_win_open", lambda path, _directory: (create_file(str(path)), kernel32)
    )
    return opened


def _swap_after_open(monkeypatch: pytest.MonkeyPatch, target: Path, other: Path) -> None:
    """Put `other` in the place of `target` as soon as `_win_open` has checked it."""
    real_open = private_files._win_open

    def swap(path: Path, directory: bool) -> object:
        result = real_open(path, directory)
        target.rename(target.with_name("moved-away"))
        other.rename(target)
        return result

    monkeypatch.setattr(private_files, "_win_open", swap)


def _make(path: Path, directory: bool) -> Path:
    if directory:
        path.mkdir()
    else:
        path.write_text("synthetic", encoding="utf-8")
    return path


def _assert_closed(opened: list[int]) -> None:
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)


def _lstat_answers(monkeypatch: pytest.MonkeyPatch, target: Path, answer: os.stat_result) -> None:
    real_lstat = os.lstat
    monkeypatch.setattr(
        os, "lstat", lambda path, **kw: answer if path == target else real_lstat(path, **kw)
    )


def _with_ids(info: os.stat_result, ino: int, dev: int) -> os.stat_result:
    fields = list(info)
    fields[1:3] = ino, dev
    return os.stat_result(fields)


@pytest.mark.parametrize("directory", [False, True])
def test_windows_checked_refuses_a_path_swapped_after_the_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, directory: bool
) -> None:
    """Bug #1860: the stat was taken by path, so an object swapped in while the checked handle
    was open was remembered as checked. On Windows this runs with the real handles."""
    target = _make(tmp_path / "credential", directory)
    other = _make(tmp_path / "other", directory)
    opened = [] if os.name == "nt" else _fake_handles(monkeypatch)
    _swap_after_open(monkeypatch, target, other)
    seen = Checked()
    with pytest.raises(PermissionError, match="was replaced during its check") as excinfo:
        seen.check(
            target, lambda path: private_files._win_checked(path, directory), directory=directory
        )
    assert str(target) in str(excinfo.value)
    assert len(seen) == 0
    _assert_closed(opened)


@pytest.mark.parametrize("directory", [False, True])
def test_windows_checked_remembers_an_unchanged_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, directory: bool
) -> None:
    """#1860: a normal file or folder is accepted, and its stat is what a later lstat gives, so
    the check is not run again for each read. On Windows this runs with the real handles."""
    target = _make(tmp_path / "credential", directory)
    opened = [] if os.name == "nt" else _fake_handles(monkeypatch)
    ran: list[Path] = []

    def check(path: Path) -> os.stat_result:
        ran.append(path)
        return private_files._win_checked(path, directory)

    seen = Checked()
    for _ in range(2):
        seen.check(target, check, directory=directory)
    assert ran == [target]
    _assert_closed(opened)


@pytest.mark.skipif(os.name == "nt", reason="POSIX descriptors stand in for the handles")
def test_windows_checked_accepts_ids_taken_by_another_method(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1860: lstat and fstat may report the ids of one file differently; that is no swap. The
    stat returned is then the handle's own, also when lstat saw an object swapped in and out."""
    target = _make(tmp_path / "credential", False)
    real = os.lstat(target)
    opened = _fake_handles(monkeypatch)
    _lstat_answers(monkeypatch, target, _with_ids(real, real.st_ino + 1, real.st_dev + 1))
    assert stamp(private_files._win_checked(target, False)) == stamp(real)
    assert len(opened) == 2
    _assert_closed(opened)


@pytest.mark.skipif(os.name == "nt", reason="POSIX descriptors stand in for the handles")
@pytest.mark.parametrize("no_id", [0, 2**64 - 1])
def test_windows_checked_accepts_a_volume_without_file_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_id: int
) -> None:
    """#1860: where the volume gives no id at all there is nothing to compare: the file is
    accepted as before, with the stat of the handle."""
    target = _make(tmp_path / "credential", False)
    opened = _fake_handles(monkeypatch)
    handle_stat = _with_ids(os.lstat(target), no_id, 7)
    monkeypatch.setattr(os, "fstat", lambda _fd: handle_stat)
    assert private_files._win_checked(target, False) is handle_stat
    monkeypatch.undo()
    assert len(opened) == 1
    _assert_closed(opened)


@pytest.mark.skipif(os.name == "nt", reason="POSIX descriptors stand in for the handles")
@pytest.mark.parametrize("failing_call", [1, 2])
def test_windows_checked_closes_the_handle_when_no_descriptor_can_be_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_call: int
) -> None:
    """#1860: a handle that gets no descriptor (too many open files) is closed, not leaked: the
    checked one (call 1) and the second one that identifies the path (call 2)."""
    target = _make(tmp_path / "credential", False)
    real = os.lstat(target)
    opened = _fake_handles(monkeypatch)
    _lstat_answers(monkeypatch, target, _with_ids(real, real.st_ino + 1, real.st_dev + 1))
    calls: list[int] = []

    def open_osfhandle(handle: int, _flags: int) -> int:
        calls.append(handle)
        if len(calls) == failing_call:
            raise OSError(24, "EMFILE")
        return handle

    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(open_osfhandle=open_osfhandle))
    with pytest.raises(OSError, match="EMFILE"):
        private_files._win_checked(target, False)
    assert len(opened) == failing_call
    _assert_closed(opened)
