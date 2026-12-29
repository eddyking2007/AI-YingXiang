"""Install a verified VCClient, and keep its lifetime bound to the desktop UI."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path

VERSION = "3.0.5"
ROOT = Path(__file__).resolve().parents[1]
# Published SHA-256 digests of the official release archives, then the exact executable.
# https://github.com/w-okada/voice-changer/releases/tag/v.3.0.5
ARTIFACTS = {
    "macos-arm64": (
        "79eaf68afa375219942f27be8e3b76a876399fea072f2bda8842aafd4e0100af",
        "908c44f07695280b012b0173d44b21e57261e68a1d20a869ee519f81693acdf5",
        "VCClient.app/Contents/MacOS/vcclient-server",
    ),
    "windows-x86_64": (
        "7bd9fd79a619a6de2929f4aa35ce90c22eaada570a57d82a32b7a629962bab4f",
        "e6f7b056cecb0080f1b290ce0123d16d4282abdef81435666ceba61fe5724421",
        "vcclient-server.exe",
    ),
}

# Preserve each release's original license bytes, including Windows line endings.
_NOTICES = {
    "macos-arm64": (
        "45c233e8bd24914f2585fb31c4d495783f4552ab62ac74d4d9c7db63365fbb5f",
        "134b16127381bad4b89341e33b6cc8393ff19a3932c38df13f6974bfa56114a1",
    ),
    "windows-x86_64": (
        "be7eefeb76b68292b83db99d2e3119cb0b5eaf51f7445641dc81e3638e845aec",
        "05a559c682b808216931b4598cd5463ce2925fd9af92c53b149cc5ce8489a173",
    ),
}


def _payload(tag):
    _, digest, member = ARTIFACTS[tag]
    license_sha, third_party_sha = _NOTICES[tag]
    return {"LICENSE.txt": license_sha, "THIRD-PARTY-LICENSES.txt": third_party_sha,
            Path(member).name: digest}


def _valid(path, digest):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 32 * 1024 * 1024:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def _assets() -> Path | None:
    if getattr(sys, "frozen", False) and sys.platform == "darwin":
        return Path(sys.executable).parent.parent / "Resources/assets"
    if (ROOT / ".installed").is_file():
        return ROOT / "assets"
    return None


def bundled_server(tag: str) -> Path | None:
    """Cheap UI presence check. install_server verifies bytes before use."""
    assets = _assets()
    if assets is not None:
        path = assets / "vcclient" / Path(ARTIFACTS[tag][2]).name
        if path.is_file() and not path.is_symlink():
            return path
    return None


def verify_bundle(assets: Path, tag: str) -> None:
    folder = assets / "vcclient"
    files = _payload(tag)
    if (folder.is_symlink() or not folder.is_dir()
            or {file.name for file in folder.iterdir()} != set(files)
            or not all(_valid(folder / name, digest) for name, digest in files.items())):
        raise RuntimeError("内置变声引擎或许可文件校验失败，请重新安装 AI映像。")


def bundle(assets: Path, tag: str) -> None:
    """Build from a verified cache or pristine release. Never copy the voice data tree."""
    source = ROOT / "runtime/voice" / tag
    files = _payload(tag)
    target = assets / "vcclient"
    target.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        if not all(_valid(source / name, digest) for name, digest in files.items()):
            source = install_server(Path(tmp), tag).parent
        for name in files:
            shutil.copyfile(source / name, target / name)
    verify_bundle(assets, tag)


def system_tag() -> str:
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "macos-arm64"
    if platform.system() == "Windows" and platform.machine().lower() in {"amd64", "x86_64"}:
        return "windows-x86_64"
    raise RuntimeError("实时变声需要 Apple 芯片 Mac 或 64 位 x86 Windows。")


def install_server(directory: Path, tag: str | None = None, archive: Path | None = None,
                   *, cached_only=False) -> Path:
    tag = tag or system_tag()
    checksum, exe_checksum, member = ARTIFACTS[tag]
    folder = directory / tag
    binary = folder / Path(member).name
    if _valid(binary, exe_checksum) and os.access(binary, os.X_OK):
        return binary
    assets = _assets() if archive is None else None
    if cached_only and assets is None:
        raise RuntimeError("本机变声引擎缺失或校验失败，请先准备变声组件。")

    name = f"vcclient-{VERSION}-{tag}"
    source = f"https://github.com/w-okada/voice-changer/releases/download/v.{VERSION}/{name}.zip"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp)
            files = _payload(tag)
            if assets is not None:
                verify_bundle(assets, tag)
                for part in files:
                    shutil.copyfile(assets / "vcclient" / part, stage / part)
            else:
                if archive is None:
                    archive = stage / f"{name}.zip"
                    with urllib.request.urlopen(source, timeout=60) as response:
                        if not response.geturl().startswith("https://"):
                            raise RuntimeError("变声引擎仅支持 HTTPS 下载。")
                        archive.write_bytes(response.read(32 * 1024 * 1024 + 1))
                if not _valid(archive, checksum):
                    raise RuntimeError("VCClient 安装包校验失败，请重试。")
                with zipfile.ZipFile(archive) as release:
                    for part in ("LICENSE.txt", "THIRD-PARTY-LICENSES.txt", member):
                        (stage / Path(part).name).write_bytes(release.read(f"{name}/{part}"))
            # Verify all staged bytes before replacing any file. Publish the executable last.
            if not all(_valid(stage / part, digest) for part, digest in files.items()):
                raise RuntimeError("VCClient 引擎或许可文件校验失败。")
            (stage / binary.name).chmod(0o755)
            for part in files:
                os.replace(stage / part, folder / part)
    except OSError as exc:
        if assets is not None:
            raise RuntimeError("无法展开内置变声引擎，请检查磁盘空间与个人目录权限。") from exc
        raise RuntimeError(f"无法安装 VCClient {VERSION}，请检查网络和目录权限。{exc}") from exc
    return binary


def supervise(exe: Path, data: Path, port: int, token: str, *, cached_only=False) -> subprocess.Popen:
    # An inherited pipe closes even if the GUI crashes or is force-quit. Unlike
    # a PID check, it can't accidentally attach to another app after PID reuse.
    command = [sys.executable]
    if not getattr(sys, "frozen", False):
        command += ["-I", "-B", str(Path(__file__).resolve())]
    return subprocess.Popen(
        [
            *command,
            "--watch",
            str(exe),
            str(data),
            str(port),
            token,
            *(["--no-auto-download"] if cached_only else []),
        ],
        cwd=exe.parent,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _watch(exe: str, data: str, port: str, token: str, option: str = "") -> int:
    if option not in ("", "--no-auto-download"):
        raise ValueError("未知的变声服务选项。")
    child = subprocess.Popen(
        [
            exe,
            "--listen",
            "127.0.0.1",
            "--port",
            port,
            "--token",
            token,
            "--data-dir",
            data,
            "--no-log-file",
            *([option] if option else []),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    def watch_pipe():
        try:
            os.read(0, 1)
        finally:
            child.terminate()
            try:
                child.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                child.kill()

    threading.Thread(target=watch_pipe, daemon=True).start()
    return child.wait()


if __name__ == "__main__" and sys.argv[1:2] == ["--watch"]:
    raise SystemExit(_watch(*sys.argv[2:]))
