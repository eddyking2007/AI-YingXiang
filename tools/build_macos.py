"""Package the macOS client with the standard PyInstaller bootloader."""

from pathlib import Path
import os
import shutil
import subprocess
import sys
import plistlib
import platform
import tempfile

ROOT = Path(__file__).resolve().parents[1]
APP_ID = "io.github.eddyking2007.ai-yingxiang"

PY = "python3.11"
SITE = Path("lib") / PY / "site-packages"


def run(*args):
    subprocess.run(args, check=True)


def package():
    stage = ROOT / ".work" / "pybuild"
    stage.mkdir(parents=True, exist_ok=True)
    os.environ["PYINSTALLER_CONFIG_DIR"] = str(stage / "cache")
    os.environ["PYTHONPATH"] = str(ROOT / ".venv" / SITE)
    run(
        sys.executable,
        "-m",
        "PyInstaller",
        "-y",
        "-w",
        "--onedir",
        "--name",
        "AI映像",
        "--osx-bundle-identifier",
        APP_ID,
        "--icon",
        ROOT / "assets/Icon.icns",
        "--distpath",
        stage / "dist",
        "--workpath",
        stage / "build",
        "--specpath",
        stage,
        "--hidden-import",
        "pyvirtualcam._native_macos_obs_cmioextension",
        "--exclude-module",
        "tkinter",
        "--exclude-module",
        "onnx.backend.test",
        "--exclude-module",
        "onnx.test",
        ROOT / "main.py",
    )
    bundle = stage / "dist" / "AI映像.app"
    contents = bundle / "Contents"
    plist = contents / "Info.plist"
    info = plistlib.loads(plist.read_bytes())
    info.update(
        {
            "CFBundleShortVersionString": "0.2.0",
            "CFBundleVersion": "0.2.0",
            "LSMinimumSystemVersion": "14.0",
            "CFBundleDevelopmentRegion": "zh_CN",
            "NSCameraUsageDescription": "AI映像使用摄像头在本机预览和生成经处理的视频画面。",
            "NSMicrophoneUsageDescription": "AI映像使用麦克风在本机实时转换声音。",
            "NSCameraUseContinuityCameraDeviceType": True,
        }
    )
    plist.write_bytes(plistlib.dumps(info))
    # The application downloads its own optional components to Application Support.
    (contents / "Resources" / "assets").mkdir(exist_ok=True)
    for name in ("LICENSE", "THIRD_PARTY.md", "README.md", "CONTRIBUTING.md", "CHANGELOG.md", "assets/preview.png"):
        shutil.copy2(ROOT / name, contents / "Resources" / name)
    run("/usr/bin/codesign", "--force", "--timestamp=none", "--sign", "-", bundle)
    run("/usr/bin/codesign", "--verify", "--deep", "--strict", bundle)

    destination = ROOT / "dist" / "AI映像.app"
    destination.parent.mkdir(exist_ok=True)
    if destination.exists():
        old = destination / "Contents/Info.plist"
        if (
            destination.is_symlink()
            or not old.is_file()
            or plistlib.loads(old.read_bytes()).get("CFBundleIdentifier") != APP_ID
        ):
            raise ValueError("目标已存在，请检查输出目录。")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        previous = Path(temp) / "previous.app"
        if destination.exists():
            destination.rename(previous)
        try:
            bundle.rename(destination)
        except OSError:
            if previous.exists():
                previous.rename(destination)
            raise
    print(destination)


if __name__ == "__main__":
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise SystemExit("需要 Apple 芯片 Mac。")
    package()
