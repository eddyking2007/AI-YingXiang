"""Hand a verified update to our per-user NSIS installer, then let the UI exit."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

from .releases import ReleaseError, WINDOWS_INSTALLER


@contextmanager
def _lock_installer(path: Path):
    """Deny writes and replacement until Windows has opened the verified image."""
    import _winapi

    share_read = 1  # FILE_SHARE_READ (no FILE_SHARE_WRITE or FILE_SHARE_DELETE)
    handle = _winapi.CreateFile(
        str(path), _winapi.GENERIC_READ, share_read, _winapi.NULL,
        _winapi.OPEN_EXISTING, 0, _winapi.NULL,
    )
    try:
        yield
    finally:
        _winapi.CloseHandle(handle)


def _check_installer(path: Path, expected_sha256: str, version: str) -> None:
    # Our Unicode NSIS stub has a versioned protocol marker in its VERSIONINFO
    # resource. Older setups ignore /UPDATEPID and would leave the UI closed.
    # This is a compatibility check only. Integrity comes from GitHub's digest.
    marker = f"AIYingXiang UpdatePID/v1 {version}\0".encode("utf-16-le")
    with path.open("rb") as stream:
        header = stream.read(1024 * 1024)
        if not header.startswith(b"MZ") or marker not in header:
            raise ReleaseError("安装包版本不匹配或不支持自动更新，请重新下载。")
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ReleaseError("安装前 SHA-256 校验失败，请重新下载。")


def launch_windows(path: Path, expected_sha256: str, version: str) -> None:
    """Start setup without elevation. Only a successful return permits UI exit."""
    if sys.platform != "win32":
        raise ReleaseError("该安装包仅适用于 Windows。")
    if (not path.is_absolute() or path.name != WINDOWS_INSTALLER
            or path.is_symlink() or not path.is_file()):
        raise ReleaseError("找不到有效的 Windows 安装包，请重新下载。")
    if not re.fullmatch(r"[0-9]{1,9}\.[0-9]{1,9}\.[0-9]{1,9}", version):
        raise ReleaseError("Windows 安装包版本号无效。")
    try:
        with _lock_installer(path):
            _check_installer(path, expected_sha256, version)
            subprocess.Popen(
                [str(path), "/S", f"/UPDATEPID={os.getpid()}"],
                cwd=path.parent, close_fds=True, shell=False,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
    except OSError:
        raise ReleaseError("无法打开更新程序，请检查 Windows 安装包的访问权限后重试。") from None
