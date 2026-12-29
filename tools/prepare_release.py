"""Stage both versioned local installers under their stable GitHub asset names."""

import hashlib
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studio import __version__ as VERSION
from studio.releases import MAC_INSTALLER, WINDOWS_INSTALLER

INSTALLERS = {
    WINDOWS_INSTALLER: f"AI映像-{VERSION}-Windows-x64-Setup.exe",
    MAC_INSTALLER: f"AI映像-{VERSION}-macOS-arm64.pkg",
}
MANIFEST = "SHA256SUMS.txt"


def _check_output(output: Path) -> None:
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise ValueError(f"发布路径不是普通目录，已停止：{output}")
    if output.exists():
        for entry in output.iterdir():
            if (entry.name not in INSTALLERS and entry.name != MANIFEST
                    or entry.is_symlink() or not entry.is_file()):
                raise ValueError(f"发布目录中有其他文件或链接，未覆盖：{entry}")


def prepare(dist: Path = ROOT / "dist") -> Path:
    """Copy first, then publish the complete directory. Leave local builds intact."""
    output = dist / VERSION
    _check_output(output)
    for source in INSTALLERS.values():
        path = dist / source
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"缺少有效的本地安装包：{path}")

    with tempfile.TemporaryDirectory(dir=dist) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        sums = []
        for name, source in INSTALLERS.items():
            target = stage / name
            shutil.copyfile(dist / source, target)
            with target.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            sums.append(f"{digest}  {name}\n")
        (stage / MANIFEST).write_text("".join(sums), encoding="ascii", newline="\n")

        _check_output(output)
        previous = Path(tmp) / "previous"
        if output.exists():
            output.rename(previous)
        try:
            stage.rename(output)
        except OSError:
            if previous.exists():
                previous.rename(output)
            raise
    return output


if __name__ == "__main__":
    try:
        print(prepare())
    except (ValueError, OSError) as error:
        sys.exit(f"准备发布文件失败，{error}")
