"""Build a per-user, offline Windows x64 installer using NSIS 3."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studio import mesh_model, profile_model, superres, vcclient
from studio import __version__ as VERSION

WORK = ROOT / ".work/win-installer"
TARGET = ROOT / f"dist/AI映像-{VERSION}-Windows-x64-Setup.exe"


def icon(destination: Path):
    """Reuse the PNG frames in the project's ICNS icon without an imaging dependency."""
    data = (ROOT / "assets/Icon.icns").read_bytes()
    frames = {}
    p = 8
    while p < len(data):
        length = struct.unpack_from(">I", data, p + 4)[0]
        if length < 8 or p + length > len(data):
            raise ValueError("Invalid ICNS file")
        frame = data[p + 8 : p + length]
        if frame.startswith(b"\x89PNG\r\n\x1a\n"):
            w, h = struct.unpack_from(">II", frame, 16)
            if w == h and 0 < w <= 256:
                frames[w] = frame
        p += length
    if not frames:
        raise ValueError("Missing PNG icon frames")
    with destination.open("wb") as stream:
        stream.write(struct.pack("<HHH", 0, 1, len(frames)))
        offset = 6 + 16 * len(frames)
        for size, frame in sorted(frames.items()):
            stream.write(struct.pack("<4B2H2I", size % 256, size % 256, 0, 0, 1, 32, len(frame), offset))
            offset += len(frame)
        for _, frame in sorted(frames.items()):
            stream.write(frame)


def stage_app(folder: Path, runtime: Path):
    from tools.windows_runtime import install

    app = folder / "app"
    app.mkdir()
    for name in ("main.py", "LICENSE", "README.md", "THIRD_PARTY.md", "requirements.txt", "CHANGELOG.md"):
        shutil.copyfile(ROOT / name, app / name)
    for source in (ROOT / "studio").rglob("*.py"):
        if source.is_symlink():
            raise ValueError(f"Unexpected symlink: {source}")
        dest = app / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    (app / "tools").mkdir()
    for name in ("__init__.py", "self_check.py"):
        shutil.copyfile(ROOT / "tools" / name, app / "tools" / name)
    superres.bundle(app / "assets")
    profile_model.bundle(app / "assets")
    mesh_model.bundle(app / "assets")
    vcclient.bundle(app / "assets", "windows-x86_64")
    for name in ("preview.png", "setup.png"):
        shutil.copyfile(ROOT / "assets" / name, app / "assets" / name)
    (app / ".installed").touch()
    icon(app / "AIYingXiang.ico")

    archive = runtime / "python311.tar.gz"
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest not in (ROOT / "Windows启动.bat").read_text(encoding="utf-8"):
        raise ValueError("Unexpected Python archive checksum")
    with tarfile.open(archive) as tar:
        tar.extractall(app, filter="data")
    for name in ("python.exe", "pythonw.exe", "python311.dll"):
        data = (app / "python" / name).read_bytes()
        pe = struct.unpack_from("<I", data, 60)[0]
        if data[pe : pe + 6] != b"PE\0\0\x64\x86":
            raise ValueError(f"Expected a Windows x64 binary: {name}")

    install(runtime / "wheels", app / "requirements.txt", app / "python")


def build(stage: Path | None = None, verify=False):
    WORK.mkdir(parents=True, exist_ok=True)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    compiler = shutil.which("makensis")
    if not compiler:
        local = sorted(WORK.glob("makensis/*/bin/makensis"))
        if not local:
            raise SystemExit("Install NSIS 3.10+ and add makensis to PATH first.")
        compiler = str(local[-1])
        env["NSISDIR"] = str(local[-1].parents[1] / "share/nsis")
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp)
        if stage is None and os.name == "nt":
            stage = folder / "portable"
            subprocess.run([
                "powershell.exe", "-NoProfile", "-NonInteractive", "-File",
                ROOT / "tools/windows.ps1", "-PackageDirectory", stage,
            ], check=True)
        if stage is None:
            stage = ROOT / ".work/windows/bundle"
        stage_app(folder, stage / "runtime/win-x64")
        source = folder / "setup.nsi"
        shutil.copyfile(ROOT / "tools/windows_installer.nsi", source)
        flag = "/" if os.name == "nt" else "-"
        subprocess.run(
            [compiler, flag + "V3", flag + "INPUTCHARSET", "UTF8", flag + "DVERSION=" + VERSION, source.name],
            cwd=folder,
            env=env,
            check=True,
        )
        setup = folder / "AIYingXiang.exe"
        with setup.open("rb") as stream:
            if stream.read(2) != b"MZ":
                raise ValueError("NSIS did not create an installer")
        if verify:
            from tools.verify_windows_installer import verify as verify_setup

            verify_setup(setup, stage, None)
        setup.replace(TARGET)
    print(TARGET)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path, nargs="?", help="已准备好的 Windows 便携目录，可跳过下载")
    parser.add_argument("--verify", action="store_true", help="在生成正式文件前用 7-Zip 对照源码和依赖验包")
    args = parser.parse_args()
    build(args.stage, args.verify)
