"""Inspect the current Windows setup on any build host. Does not run the installer."""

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
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studio import mesh_model, profile_model, superres, vcclient
from tools.build_windows_installer import TARGET, WORK
from tools.windows_runtime import resolve

DEFAULT_STAGE = ROOT / ".work/windows/bundle"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_pe(path):
    with path.open("rb") as file:
        check(file.read(2) == b"MZ", f"非 Windows 二进制。{path.name}")
        file.seek(60)
        offset = struct.unpack("<I", file.read(4))[0]
        file.seek(offset)
        check(file.read(6) == b"PE\0\0\x64\x86", f"非 Windows x64 二进制。{path.name}")
        if path.name == "pythonw.exe":
            file.seek(offset + 24 + 68)
            check(file.read(2) == b"\x02\x00", "Python GUI 启动程序不正确。")


def verify_payload(app: Path, runtime: Path):
    check((app / ".installed").stat().st_size == 0, "安装标志错误。")
    check((app / "Uninstall.exe").is_file(), "未包含卸载程序。")
    files = [ROOT / name for name in ("main.py", "requirements.txt", "LICENSE", "THIRD_PARTY.md",
                                       "tools/__init__.py", "tools/self_check.py")]
    files.extend((ROOT / "studio").rglob("*.py"))
    for source in files:
        rel = source.relative_to(ROOT)
        check(sha(source) == sha(app / rel), f"应用文件不匹配。{rel}")

    python = app / "python"
    site = python / "Lib/site-packages"
    with tarfile.open(runtime / "python311.tar.gz") as bundle:
        for name in ("python.exe", "pythonw.exe", "python311.dll", "vcruntime140.dll",
                     "vcruntime140_1.dll", "Lib/site-packages/distutils-precedence.pth"):
            with bundle.extractfile("python/" + name) as source:
                check(hashlib.file_digest(source, "sha256").hexdigest() == sha(python / name), name)

    for file in python.rglob("*"):
        # CPython ships pip/setuptools entry-point templates for multiple
        # architectures. No launcher template is run by this application.
        if file.suffix.lower() == ".exe" and file.parent in (site / "setuptools", site / "pip/_vendor/distlib"):
            continue
        if file.suffix.lower() in (".dll", ".pyd", ".exe"):
            check_pe(file)
    model = app / "assets" / superres.NAME
    check(superres.valid(model), "安装包中的 Real-ESRGAN 模型缺失或校验失败。")
    verified_models = {model}
    for detector in (profile_model, mesh_model):
        detector.verify_bundle(app / "assets")
        verified_models.add(app / "assets" / detector.NAME)
    vcclient.verify_bundle(app / "assets", "windows-x86_64")
    check_pe(app / "assets/vcclient/vcclient-server.exe")
    print("核对通过。内置 YuNet 和 Face Mesh 模型及许可、VCClient x64 服务和两份许可声明。")
    for file in app.rglob("*"):
        if file in verified_models:
            continue
        if file.name not in ("distutils-precedence.pth", "cacert.pem"):
            check(file.suffix.lower() not in (".pt", ".pth", ".onnx", ".pack", ".sys", ".inf", ".pem",
                                              ".wav", ".log", ".so", ".dylib"), f"意外文件。{file.name}")

    # Compare the expanded distributions with the actual offline wheels.
    wheels = runtime / "wheels"
    pins = resolve(wheels, app / "requirements.txt")
    verified = 0
    for pin in pins:
        name, version = pin.split("==")
        prefix = f"{name.replace('-', '_')}-{version}-"
        wheel, = (w for w in wheels.glob("*.whl") if w.name.lower().startswith(prefix))
        with ZipFile(wheel) as package:
            for part in package.infolist():
                member = part.filename
                if (part.is_dir() or member.endswith(".dist-info/RECORD")
                        or member.startswith(("onnx/backend/test/", "onnx/test/", "onnxruntime/datasets/"))
                        or member.endswith(".whl") and not part.file_size):
                    continue
                if ".data/data/" in member:
                    dest = python / member.split(".data/data/", 1)[1]
                else:
                    dest = site / member
                with package.open(part) as source:
                    check(hashlib.file_digest(source, "sha256").hexdigest() == sha(dest),
                          f"依赖文件不匹配。{member}")
                verified += 1
    print(f"核对通过。{len(files)} 个源码及说明文件，{len(pins)} 个依赖，{verified} 个依赖文件。")


def verify(installer, stage, sevenzip):
    if not sevenzip:
        sevenzip = shutil.which("7zz") or shutil.which("7z") or next(WORK.glob("sevenzip/*/libexec/7zz"), None)
    if not sevenzip and os.name == "nt":
        sevenzip = shutil.which("7z", path=str(Path(os.environ["ProgramFiles"]) / "7-Zip"))
    if not sevenzip:
        raise SystemExit("请先安装 7-Zip。")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sevenzip, "x", "-y", "-o" + tmp, installer], check=True)
        marker, = Path(tmp).glob("*/.installed")
        verify_payload(marker.parent, stage / "runtime/win-x64")
    print(sha(installer), installer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installer", type=Path, default=TARGET)
    parser.add_argument("--stage", type=Path, default=DEFAULT_STAGE)
    parser.add_argument("--sevenzip", type=Path)
    args = parser.parse_args()
    verify(args.installer, args.stage, args.sevenzip)
