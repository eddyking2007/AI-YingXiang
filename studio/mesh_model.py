"""Pinned MediaPipe Face Mesh V2 ONNX model. Runtime lookup is always offline."""

from hashlib import sha256
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

from .models import verify


ROOT = Path(__file__).resolve().parents[1]
NAME = "face_mesh_v2.onnx"
SIZE = 4_921_008
SHA256 = "336896759881634ebf1121fe161e95abf1eaae697779d02a9eab04f53b1f0784"
URL = (
    "https://huggingface.co/NardoCreations/mediapipe-face-onnx/resolve/"
    "253c4f079ea8ec964c914ba6de237b7c62762197/mediapipe-face.pack"
)
PACK_SIZE = 5_339_551
PACK_SHA256 = "69f881ea5961e8b8fecc5076ae5c5559e284f7bc22c1859ed19900b9069e3b98"
LICENSE = "FaceMesh.LICENSE.txt"
LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"


def model_path() -> Path | None:
    """Return only a verified model. No download, repair or fallback from an installed app."""
    try:
        if getattr(sys, "frozen", False) and sys.platform == "darwin":
            directory = Path(sys.executable).parent.parent / "Resources/assets"
        elif (ROOT / ".installed").is_file() or (ROOT / "assets" / NAME).is_file():
            directory = ROOT / "assets"
        else:
            directory = ROOT / "runtime/models"
        path = directory / NAME
        return path if verify(path, SIZE, SHA256) else None
    except OSError:
        return None


def prepare() -> Path:
    """Prepare the source cache only on explicit request or while packaging."""
    directory = ROOT / "runtime/models"
    path = directory / NAME
    if verify(path, SIZE, SHA256):
        return path
    request = urllib.request.Request(URL, headers={"User-Agent": "AI-YingXiang-build"})
    with urllib.request.urlopen(request, timeout=45) as stream:
        if not stream.geturl().startswith("https://"):
            raise ValueError("Face Mesh 模型下载需要 HTTPS。")
        pack = stream.read(PACK_SIZE + 1)
    if len(pack) != PACK_SIZE or sha256(pack).hexdigest() != PACK_SHA256:
        raise ValueError("Face Mesh 下载包大小或 SHA-256 校验失败。")
    # In this exact NCMP revision the final entry is the mesh. Never install
    # the bundled face detector or use archive-supplied filenames.
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        model = Path(temp) / NAME
        model.write_bytes(pack[-SIZE:])
        if not verify(model, SIZE, SHA256):
            raise ValueError("Face Mesh 模型大小或 SHA-256 校验失败。")
        model.replace(path)
    return path


def _check_license(path: Path) -> None:
    if not verify(path, 11_357, LICENSE_SHA256):
        raise ValueError("安装包中的 Face Mesh 许可缺失或校验失败。")


def bundle_files() -> tuple[Path, Path]:
    license_file = ROOT / "assets" / LICENSE
    _check_license(license_file)
    return prepare(), license_file


def verify_bundle(assets: Path) -> None:
    if not verify(assets / NAME, SIZE, SHA256):
        raise ValueError("安装包中的 Face Mesh 模型缺失或校验失败。")
    _check_license(assets / LICENSE)


def bundle(assets: Path) -> None:
    assets.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=assets) as temp:
        stage = Path(temp)
        for source in bundle_files():
            shutil.copyfile(source, stage / source.name)
        verify_bundle(stage)
        for name in (NAME, LICENSE):
            (stage / name).replace(assets / name)
    verify_bundle(assets)


if __name__ == "__main__":
    print(prepare())
