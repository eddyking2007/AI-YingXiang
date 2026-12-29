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
sys.path.insert(0, str(ROOT))
from studio import mesh_model, profile_model, superres, vcclient
from studio import __version__ as VERSION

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
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "LSMinimumSystemVersion": "14.0",
            "CFBundleDevelopmentRegion": "zh_CN",
            "NSCameraUsageDescription": "AI映像使用摄像头在本机预览和生成经处理的视频画面。",
            "NSMicrophoneUsageDescription": "AI映像使用麦克风在本机实时转换声音。",
            "NSCameraUseContinuityCameraDeviceType": True,
        }
    )
    plist.write_bytes(plistlib.dumps(info))
    superres.bundle(contents / "Resources" / "assets")
    profile_model.bundle(contents / "Resources/assets")
    mesh_model.bundle(contents / "Resources/assets")
    vcclient.bundle(contents / "Resources/assets", "macos-arm64")
    for name in ("LICENSE", "THIRD_PARTY.md", "README.md", "CONTRIBUTING.md", "CHANGELOG.md", "assets/preview.png", "assets/setup.png"):
        shutil.copy2(ROOT / name, contents / "Resources" / name)
    run("/usr/bin/codesign", "--force", "--timestamp=none", "--sign", "-", bundle)
    run("/usr/bin/codesign", "--verify", "--deep", "--strict", bundle)
    profile_model.verify_bundle(contents / "Resources/assets")
    mesh_model.verify_bundle(contents / "Resources/assets")
    vcclient.verify_bundle(contents / "Resources/assets", "macos-arm64")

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
    return destination


def installer(app):
    """Build a per-user Installer package without privileged or postinstall scripts."""
    with tempfile.TemporaryDirectory(dir=ROOT / ".work") as td:
        folder = Path(td)
        root = folder / "payload"
        root.mkdir()
        shutil.copytree(app, root / app.name, symlinks=True)
        props = folder / "components.plist"
        run("/usr/bin/pkgbuild", "--analyze", "--root", root, props)
        components = plistlib.loads(props.read_bytes())
        for component in components:
            component.update(BundleIsRelocatable=False, BundleOverwriteAction="upgrade",
                             BundleHasStrictIdentifier=True, BundleIsVersionChecked=True)
        props.write_bytes(plistlib.dumps(components))
        ident = APP_ID + ".user"
        run("/usr/bin/pkgbuild", "--root", root, "--install-location", "/Applications",
            "--identifier", ident, "--version", VERSION, "--component-plist", props,
            folder / "Client.pkg")
        resources = folder / "resources"
        resources.mkdir()
        (resources / "finish.html").write_text(
            '<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">'
            '<body style="font: 14px -apple-system; line-height: 1.6">'
            '<h3>AI映像已安装</h3><p>按 ⌘ 空格，输入「AI映像」打开应用。'
            '也可在个人目录的「应用程序」中找到它。</p>'
            '<p>打开后选择通话方式。首次接入微信时，请在应用内按提示安装虚拟设备并完成系统授权。</p>'
            '</body></html>', encoding="utf-8",
        )
        distribution = folder / "Distribution.xml"
        distribution.write_text(f"""<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
  <title>AI映像 {VERSION}</title>
  <conclusion file="finish.html" mime-type="text/html" />
  <domains enable_currentUserHome="true" enable_anywhere="false" enable_localSystem="false"/>
  <options customize="never" require-scripts="false" hostArchitectures="arm64"/>
  <volume-check><allowed-os-versions><os-version min="14.0"/></allowed-os-versions></volume-check>
  <choices-outline><line choice="app"/></choices-outline>
  <choice id="app" visible="false" title="AI映像"><pkg-ref id="{ident}"/></choice>
  <pkg-ref id="{ident}" version="{VERSION}" auth="none">Client.pkg</pkg-ref>
</installer-gui-script>
""", encoding="utf-8")
        target = ROOT / "dist" / f"AI映像-{VERSION}-macOS-arm64.pkg"
        run("/usr/bin/productbuild", "--distribution", distribution, "--resources", resources, "--package-path", folder,
            folder / "Installer.pkg")
        (folder / "Installer.pkg").replace(target)
        print(target)
        return target


if __name__ == "__main__":
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise SystemExit("需要 Apple 芯片 Mac。")
    installer(package())
