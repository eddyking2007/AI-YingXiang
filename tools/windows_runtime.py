"""Prepare a Windows x64 site-packages directory at build time, never on the user's PC."""

from email.parser import BytesParser
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename

# Use Windows markers even when the packager runs on macOS.
TARGET_ENV = dict(
    os_name="nt", sys_platform="win32", platform_system="Windows",
    platform_machine="AMD64", platform_python_implementation="CPython",
    python_version="3.11", python_full_version="3.11.18", extra="",
)


def resolve(wheels: Path, requirements: Path) -> list[str]:
    """Reject missing dependencies and ignore unrelated files in the wheel cache."""
    candidates = {}
    for wheel in sorted(wheels.glob("*.whl")):
        name, version, _, tags = parse_wheel_filename(wheel.name)
        if not any(t.platform in ("any", "win_amd64") for t in tags):
            continue
        if name in candidates:
            raise ValueError(f"请清理重复的 Windows 依赖包。{name}")
        candidates[name] = (version, wheel)

    needed = [Requirement(x) for x in requirements.read_text(encoding="utf-8").splitlines()
              if x.strip() and not x.lstrip().startswith("#")]
    packages = {}
    while needed:
        req = needed.pop()
        if req.marker and not req.marker.evaluate(TARGET_ENV):
            continue
        key = canonicalize_name(req.name)
        if key not in candidates or candidates[key][0] not in req.specifier:
            raise ValueError(f"缺少适用于 Windows 的依赖。{req}")
        if key in packages:
            continue
        version, wheel = candidates[key]
        with zipfile.ZipFile(wheel) as archive:
            meta, = (f for f in archive.namelist() if f.endswith(".dist-info/METADATA"))
            info = BytesParser().parsebytes(archive.read(meta), headersonly=True)
            if canonicalize_name(info["Name"]) != key or str(version) != info["Version"]:
                raise ValueError(f"Windows 依赖文件与元数据不匹配。{wheel.name}")
            needed.extend(Requirement(x) for x in info.get_all("Requires-Dist", []))
        packages[key] = f"{key}=={version}"
    return sorted(packages.values())


def pip_command():
    """Support Python 3.11 virtual environments created without pip."""
    cmd = [sys.executable, "-IB"]
    if importlib.util.find_spec("pip"):
        return cmd + ["-m", "pip"]
    import ensurepip

    wheel = next(Path(ensurepip.__file__).parent.glob("_bundled/pip-*.whl"))
    return cmd + [
        "-c", "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')",
        str(wheel),
    ]


def install(wheels: Path, requirements: Path, python: Path):
    # Resolve the full target dependency graph before using --no-deps. Otherwise
    # pip would evaluate conditional dependencies for the build host.
    pins = resolve(wheels, requirements)
    site = python / "Lib/site-packages"
    subprocess.run([
        *pip_command(), "--isolated", "--disable-pip-version-check", "install",
        "--target", site, "--platform=win_amd64", "--python-version=3.11",
        "--implementation=cp", "--abi=cp311", "--only-binary=:all:",
        "--no-index", "--no-deps", "--find-links", wheels,
        "--no-compile", "--no-input", "--no-cache-dir", "--no-warn-script-location", *pins,
    ], check=True)

    # pip --target creates host-specific CLI wrappers. They are not needed by
    # the GUI. Also omit example networks, test fixtures and NumPy's empty tag.
    for name in ("bin", "Scripts", "onnx/backend/test", "onnx/test", "onnxruntime/datasets"):
        if (site / name).is_dir():
            shutil.rmtree(site / name)
    for marker in site.glob("numpy-*.whl"):
        if marker.stat().st_size == 0:
            marker.unlink()
    # .data/data is installed under the target by pip. The man page belongs
    # alongside Lib, not on the Python import path.
    if (site / "share").is_dir():
        shutil.copytree(site / "share", python / "share", dirs_exist_ok=True)
        shutil.rmtree(site / "share")
    print(f"已离线展开 {len(pins)} 个 Windows 依赖。")
