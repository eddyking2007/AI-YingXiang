"""Install a verified VCClient, and keep its lifetime bound to the desktop UI."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path

VERSION = "3.0.5"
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
    if binary.is_file() and hashlib.sha256(binary.read_bytes()).hexdigest() == exe_checksum:
        return binary
    if cached_only:
        raise RuntimeError("本机变声引擎缺失或校验失败，请先准备变声组件。")

    name = f"vcclient-{VERSION}-{tag}"
    source = f"https://github.com/w-okada/voice-changer/releases/download/v.{VERSION}/{name}.zip"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            if archive is None:
                archive = Path(tmp) / f"{name}.zip"
                with urllib.request.urlopen(source, timeout=60) as response:
                    raw = response.read(32 * 1024 * 1024)
                archive.write_bytes(raw)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != checksum:
                raise RuntimeError("VCClient 安装包校验失败，请重试。")
            # Only extract the headless engine and its notices. The GUI is ours.
            with zipfile.ZipFile(archive) as bundle:
                for part in ("LICENSE.txt", "THIRD-PARTY-LICENSES.txt", member):
                    path = Path(tmp) / Path(part).name
                    path.write_bytes(bundle.read(f"{name}/{part}"))
                    if part == member:
                        if hashlib.sha256(path.read_bytes()).hexdigest() != exe_checksum:
                            raise RuntimeError("VCClient 文件校验失败。")
                        path.chmod(0o755)
                    os.replace(path, folder / path.name)
    except OSError as exc:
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
