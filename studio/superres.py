"""Read the optional Real-ESRGAN model locally. Only builders and the CLI fetch it."""

from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

from .models import app_models, verify


NAME = "realesr-general-x4v3.onnx"
SIZE = 4_876_654
SHA256 = "83adcbbe5f96dc323c839abef6ca540e719bbdbd4c1bc91ffc7526f83073bedf"
URL = (
    "https://huggingface.co/tamnvcc/Real-ESRGAN-General-x4v3_float/resolve/"
    "5d54986bf904e8d88e3b0a26957ff40e3af7463c/onnx/model.onnx"
)
ROOT = Path(__file__).resolve().parents[1]


def valid(path: Path) -> bool:
    try:
        return not path.is_symlink() and verify(path, SIZE, SHA256)
    except OSError:
        return False


def find_model(directory: Path) -> Path | None:
    """Recheck the bytes on every lookup, independent of the working directory."""
    if getattr(sys, "frozen", False) and sys.platform == "darwin":
        model = Path(sys.executable).parent.parent / "Resources/assets" / NAME
    elif (ROOT / ".installed").is_file():
        model = ROOT / "assets" / NAME
    else:
        model = Path(directory) / NAME
        # In source mode the main weights may be read from the installed
        # app's cache. Keep the checkout's separate enhancement asset.
        if directory != ROOT / "runtime/models" and not getattr(sys, "frozen", False):
            if valid(model):
                return model
            if directory != app_models():
                return None
            model = ROOT / "runtime/models" / NAME
    return model if valid(model) else None


def prepare() -> Path:
    """Populate the build/source cache explicitly. Never called during video startup."""
    directory = ROOT / "runtime/models"
    model = directory / NAME
    if valid(model):
        return model
    directory.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "AI-YingXiang-build"})
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        download = Path(temp) / NAME
        with urllib.request.urlopen(request, timeout=45) as stream:
            if not stream.geturl().startswith("https://"):
                raise ValueError("模型下载需要 HTTPS。")
            download.write_bytes(stream.read(SIZE + 1))
        if not valid(download):
            raise ValueError("Real-ESRGAN 模型大小或 SHA-256 校验失败。")
        download.replace(model)
    return model


def bundle(assets: Path) -> None:
    """Stage just the pinned super-resolution asset, never the rest of runtime/."""
    source = prepare()
    assets.mkdir(parents=True, exist_ok=True)
    model = assets / NAME
    shutil.copyfile(source, model)
    if not valid(model):
        raise ValueError("安装包内的 Real-ESRGAN 模型校验失败。")


if __name__ == "__main__":
    print(prepare())
