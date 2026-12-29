"""Pinned YuNet model for optional profile detection. Lookup is always offline."""

from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

from .models import verify


ROOT = Path(__file__).resolve().parents[1]
NAME = "face_detection_yunet_2023mar.onnx"
SIZE = 232_589
SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    "f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/" + NAME
)
LICENSE = "YuNet.LICENSE.md"
LICENSE_SHA256 = "c83b8120c50ccbd4c4f96edf53141bdd566ebb8f8e9227e415326aa1b1aba958"


def profile_path() -> Path | None:
    """Ignore absent or damaged assets without affecting the primary detector."""
    try:
        if getattr(sys, "frozen", False) and sys.platform == "darwin":
            directory = Path(sys.executable).parent.parent / "Resources/assets"
        elif (ROOT / ".installed").is_file() or (ROOT / "assets" / NAME).is_file():
            # A Windows portable tree has assets but no installer marker.
            directory = ROOT / "assets"
        else:
            directory = ROOT / "runtime/models"
        path = directory / NAME
        return path if verify(path, SIZE, SHA256) else None
    except OSError:
        return None


def prepare() -> Path:
    """Fetch only during a build or an explicit source checkout setup."""
    directory = ROOT / "runtime/models"
    path = directory / NAME
    if verify(path, SIZE, SHA256):
        return path
    directory.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "AI-YingXiang-build"})
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        download = Path(temp) / NAME
        with urllib.request.urlopen(request, timeout=45) as stream:
            if not stream.geturl().startswith("https://"):
                raise ValueError("YuNet 模型下载需要 HTTPS。")
            download.write_bytes(stream.read(SIZE + 1))
        if not verify(download, SIZE, SHA256):
            raise ValueError("YuNet 模型大小或 SHA-256 校验失败。")
        download.replace(path)
    return path


def _check_license(path: Path) -> None:
    if not verify(path, 1085, LICENSE_SHA256):
        raise ValueError("安装包中的 YuNet 许可缺失或校验失败。")


def bundle_files() -> tuple[Path, Path]:
    license_file = ROOT / "assets" / LICENSE
    _check_license(license_file)
    return prepare(), license_file


def verify_bundle(assets: Path) -> None:
    if not verify(assets / NAME, SIZE, SHA256):
        raise ValueError("安装包中的 YuNet 模型缺失或校验失败。")
    _check_license(assets / LICENSE)


def bundle(assets: Path) -> None:
    assets.mkdir(parents=True, exist_ok=True)
    for source in bundle_files():
        shutil.copyfile(source, assets / source.name)
    verify_bundle(assets)


if __name__ == "__main__":
    print(prepare())
