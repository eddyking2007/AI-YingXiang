"""Package Python, Windows wheels and local detectors. Research models require --private."""

import argparse
import hashlib
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def private_files():
    """Include only verified baseline models and server binaries, never custom voices."""
    from studio.models import FILES, verify
    from studio.vcclient import ARTIFACTS

    for path, (size, expected) in FILES.items():
        model = ROOT / "runtime/models" / Path(path).name
        if not verify(model, size, expected):
            raise ValueError(f"视频模型校验失败：{model.name}")
        yield model

    voice = ROOT / "runtime/voice"
    tag = "windows-x86_64"
    server = voice / tag / "vcclient-server.exe"
    if digest(server) != ARTIFACTS[tag][1]:
        raise ValueError("语音引擎校验失败")
    yield server
    yield server.with_name("LICENSE.txt")
    yield server.with_name("THIRD-PARTY-LICENSES.txt")
    for name in ["hubert_base.pt", "astraf0.pt"]:
        model = voice / "data/shared" / name
        check = model.with_suffix(".pt.sha256")
        if digest(model) not in check.read_text(encoding="utf-8").split():
            raise ValueError(f"语音模型校验失败：{name}")
        yield model
        yield check


def package_files(stage: Path, private: bool = False):
    from studio import mesh_model, profile_model

    names = ["main.py", "README.md", "requirements.txt", "LICENSE", "THIRD_PARTY.md", "Windows启动.bat"]
    inputs = {name: ROOT / name for name in names}
    for folder in ["studio", "tests", "tools"]:
        for file in (ROOT / folder).glob("*"):
            if file.is_file() and not file.is_symlink() and file.suffix in (".py", ".ps1"):
                inputs[file.relative_to(ROOT).as_posix()] = file
    for name in ("assets/Icon.icns", "assets/preview.png", "CONTRIBUTING.md", "CHANGELOG.md"):
        inputs[name] = ROOT / name
    for detector in (profile_model, mesh_model):
        for source in detector.bundle_files():
            inputs["assets/" + source.name] = source

    win = stage / "runtime/win-x64"
    archive = win / "python311.tar.gz"
    if digest(archive) not in (ROOT / "Windows启动.bat").read_text(encoding="utf-8"):
        raise ValueError("Windows Python 运行包校验失败")
    inputs[archive.relative_to(stage).as_posix()] = archive
    wheels = sorted((win / "wheels").glob("*.whl"))
    for package in ("onnxruntime_directml", "pyside6_essentials"):
        if not any(w.name.lower().startswith(package + "-") for w in wheels):
            raise ValueError(f"缺少 Windows 依赖：{package}")
    for wheel in wheels:
        if not wheel.name.endswith(("-win_amd64.whl", "-none-any.whl")):
            raise ValueError(f"不支持的 Windows 依赖：{wheel.name}")
        inputs[wheel.relative_to(stage).as_posix()] = wheel
    if private:
        for file in private_files():
            inputs[file.relative_to(ROOT).as_posix()] = file
    return inputs


def bundle(stage: Path, target: Path, private: bool = False):
    inputs = package_files(stage, private)
    target.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED) as archive:
        for path, file in sorted(inputs.items()):
            archive.write(file, "AIYingXiang/" + path)
    with zipfile.ZipFile(target) as archive:
        if bad := archive.testzip():
            raise ValueError(f"压缩文件校验失败：{bad}")
        print(len(inputs), "files, verified", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path, nargs="?", default=ROOT / ".work/windows/bundle")
    parser.add_argument("--private", action="store_true", help="仅供个人研究，包含基础模型，请勿分发")
    args = parser.parse_args()
    suffix = "-private" if args.private else ""
    bundle(args.stage, ROOT / f"dist/AI映像-Windows-x64{suffix}.zip", args.private)
