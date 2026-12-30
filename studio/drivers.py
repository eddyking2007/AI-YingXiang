"""Read-only device discovery and verified installer downloads. No driver execution."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

_OBS = "https://github.com/obsproject/obs-studio/releases/download/33.0.3/"
_VB_MAC_ZIP_SHA = "e46b41c6876995403cb1da37d7c0d566f59edd83aa9fcbcdc3a205eb0b6e05c7"
_VB_MAC_DMG_SHA = "9de5ecc1bc4df1a7ec179eed4a89d66b3f197081936ec34d58054bd54350aa80"
_VB_MAC_PKG_SHA = "6d6d90e1393bd5a1d5ae58dd7200b2aea93599021ae59cb3179c8f423bdba7ac"
_VB_MAC_PKG = "vb-cable-installer.pkg"
_VB_MAC_PKG_SIZE = 2225330
# URL, SHA-256, maximum download size. Do not silently follow a new release.
_PACKAGES = {
    ("darwin", "obs"): (
        _OBS + "OBS-Studio-33.0.3-macOS-Apple.dmg",
        "92212873b6f84c54285203cac3f846590ac00dfad76b312cf266100ff5edf0c8",
        209590030,
    ),
    ("win32", "obs"): (
        _OBS + "OBS-Studio-33.0.3-Windows-x64-Installer.exe",
        "700be33c01468c2a1e43820bbcc49ba914f570f0f82250022bb680fba43b2a67",
        193809816,
    ),
    ("darwin", "vbmac"): (
        "https://download.vb-audio.com/Download_MAC/VBCable_MACDriver_Pack108.zip",
        _VB_MAC_ZIP_SHA,
        4544257,
    ),
    ("darwin", "cable"): (
        "https://existential.audio/downloads/BlackHole2ch-0.7.1.pkg",
        "57b540f27a3e29c37e310e01bee0fdfab76733087e47f997ef9dccf851400dcf",
        16 * 1024 * 1024,
    ),
    ("win32", "cable"): (
        "https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack46.zip",
        "bc44e8974191a5a2427d6c979e2dab08dbb09925f3f435dfa2f0ba3e45b6eb90",
        1324680,
    ),
}


def _cameras():
    import cv2
    import cv2_enumerate_cameras

    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_DSHOW
    return (c.name for c in cv2_enumerate_cameras.enumerate_cameras(backend))


def _mac_audio():
    raw = subprocess.check_output(
        ["/usr/sbin/system_profiler", "SPAudioDataType", "-json"],
        timeout=8, stderr=subprocess.DEVNULL,
    )
    for group in json.loads(raw).get("SPAudioDataType", []):
        for item in group.get("_items", [group]):
            yield item.get("_name", "")


def _windows_audio():
    class Caps(ctypes.Structure):
        _fields_ = [
            ("mid", ctypes.c_ushort), ("pid", ctypes.c_ushort), ("version", ctypes.c_uint32),
            ("name", ctypes.c_wchar * 32), ("formats", ctypes.c_uint32),
            ("channels", ctypes.c_ushort), ("reserved", ctypes.c_ushort), ("support", ctypes.c_uint32),
        ]

    winmm = ctypes.WinDLL("winmm")
    caps = Caps()
    for index in range(winmm.waveOutGetNumDevs()):
        if winmm.waveOutGetDevCapsW(index, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
            yield caps.name


def detect(keys=("obs", "cable")) -> dict[str, bool]:
    """Enumerate names only. Visibility does not imply WeChat has selected a device."""
    found = dict.fromkeys(keys, False)
    if sys.platform not in ("darwin", "win32"):
        return found
    if "obs" in found:
        try:
            found["obs"] = any(str(name).strip().casefold() == "obs virtual camera" for name in _cameras())
        except Exception:
            pass  # A backend can be missing or not yet authorized.
    if "cable" not in found:
        return found
    try:
        if sys.platform == "darwin":
            found["cable"] = any(name.strip().casefold() in ("blackhole 2ch", "vb-cable") for name in _mac_audio())
        else:
            found["cable"] = any(re.search(r"\bcable input\b", name, re.I) for name in _windows_audio())
    except Exception:
        pass
    return found


def _windows_registered(keys):
    """OBS can be installed outside Program Files. Check the VB-CABLE service too."""
    try:
        import winreg
    except ImportError:
        return None, False
    obs = None
    cable = False
    if "obs" in keys:
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\OBS Studio") as key:
                value, _ = winreg.QueryValueEx(key, None)
                if value and Path(value).is_absolute():
                    obs = Path(value) / "bin/64bit/obs64.exe"
        except OSError:
            pass
    if "cable" not in keys:
        return obs, cable
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Services\VBAudioVACMME"):
            cable = True
    except OSError:
        pass
    return obs, cable


def installed(keys=("obs", "cable")) -> dict[str, Path | bool | None]:
    """Recognize installed software independently of enumerated virtual devices.

    The OBS path is suitable for an explicit user request to open the installed
    application. A file or service alone never marks a device as available.
    """
    obs = None
    cable = False
    if sys.platform == "darwin":
        if "obs" in keys:
            for base in (Path("/Applications"), Path.home() / "Applications"):
                bundle = base / "OBS.app"
                if (bundle / "Contents/MacOS/OBS").is_file():
                    obs = bundle
                    break
        if "cable" in keys:
            hal = Path("/Library/Audio/Plug-Ins/HAL")
            cable = any((hal / name).is_dir() for name in ("VBCable.driver", "BlackHole2ch.driver"))
    elif sys.platform == "win32":
        registered, cable = _windows_registered(keys)
        if "obs" in keys:
            roots = [Path(os.environ[k]) for k in ("ProgramW6432", "ProgramFiles") if os.environ.get(k)]
            candidates = [registered, *(r / "obs-studio/bin/64bit/obs64.exe" for r in roots)]
            obs = next((p for p in candidates if p and p.is_file()), None)
        # Older drivers live in System32; newer drivers run from DriverStore.
        if "cable" in keys and not cable and os.environ.get("SystemRoot"):
            folder = Path(os.environ["SystemRoot"]) / "System32/drivers"
            cable = any((folder / f"vbaudio_cable64_{version}.sys").is_file() for version in ("win10", "win7"))
    return {key: value for key, value in (("obs", obs), ("cable", cable)) if key in keys}


def _check(cancelled):
    if cancelled():
        raise InterruptedError("已取消下载安装包。")


def _download(url, dest, expected, limit, progress, cancelled):
    req = urllib.request.Request(url, headers={"User-Agent": "AIYingXiang/0.3"})
    digest = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=30) as response, dest.open("xb") as stream:
        if not response.geturl().startswith("https://"):
            raise ValueError("安装包必须使用 HTTPS 下载。")
        total = int(response.headers.get("Content-Length") or 0)
        if total > limit:
            raise ValueError("安装包大小超过限制。")
        size = 0
        while True:
            _check(cancelled)
            chunk = response.read(512 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > limit:
                raise ValueError("安装包大小超过限制。")
            digest.update(chunk)
            stream.write(chunk)
            progress(f"下载中 · {size / 1e6:.1f} MB" + (f" / {total / 1e6:.1f} MB" if total else ""))
        if digest.hexdigest() != expected:
            raise ValueError("安装包校验失败，请重新下载。")


def windows_cable_installer(archive: Path, cancelled: Callable[[], bool]) -> Path:
    """Prepare a fresh installer only after the user clicks Open on Windows."""
    _check(cancelled)
    url, expected, limit = _PACKAGES["win32", "cable"]
    if archive.name != url.rsplit("/", 1)[1] or archive.is_symlink() or not archive.is_file():
        raise ValueError("未找到虚拟声卡安装包，请重新准备。")
    # Verify the exact bytes we unpack. The ZIP may have changed since detection.
    with archive.open("rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("虚拟声卡安装包校验失败，请重新准备。")
    _check(cancelled)
    # The installer needs the .inf/.sys/.cat files next to it. Never reuse a
    # previously extracted executable or let a member choose a directory.
    folder = Path(tempfile.mkdtemp(prefix="VB-CABLE-", dir=archive.parent))
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as bundle:
            files = bundle.infolist()
            if len(files) > 64 or sum(f.file_size for f in files) > 12 * 1024 * 1024:
                raise ValueError("驱动解压大小超过限制。")
            for item in files:
                _check(cancelled)
                if (
                    not re.fullmatch(r"[A-Za-z0-9_-]+\.(exe|sys|cat|ico|inf|txt)", item.filename, re.I)
                    or stat.S_ISLNK(item.external_attr >> 16)
                ):
                    raise ValueError("驱动包包含非法文件。")
                with bundle.open(item) as source, (folder / item.filename).open("xb") as target:
                    shutil.copyfileobj(source, target)
        setup = folder / "VBCABLE_Setup_x64.exe"
        if not setup.is_file():
            raise ValueError("找不到 64 位虚拟声卡安装器。")
        _check(cancelled)
        return setup
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def _verified_mac_pkg(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != _VB_MAC_PKG_SIZE:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == _VB_MAC_PKG_SHA


def _hdiutil(*args):
    subprocess.run(
        ["/usr/bin/hdiutil", *args], check=True, timeout=25,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _copy_mac_pkg(image, partial, cancelled):
    # Keep the mount outside the staging directory. A failed detach must never
    # send a recursive directory cleanup into a mounted filesystem.
    private = Path(tempfile.mkdtemp(prefix="AIYingXiang-VB-"))
    mount = private / "volume"
    try:
        mount.mkdir(mode=0o700)
        try:
            _hdiutil("attach", "-readonly", "-nobrowse", "-noautoopen", "-mountpoint", mount, image)
            _check(cancelled)
            if not mount.is_mount():
                return False
            source = mount / _VB_MAC_PKG
            if source.is_symlink() or not source.is_file() or source.stat().st_size != _VB_MAC_PKG_SIZE:
                return False
            shutil.copyfile(source, partial)
        finally:
            # An attach timeout can still leave a volume mounted. Never detach
            # an existing user mount, even if it is the same image/version.
            if mount.is_mount():
                try:
                    _hdiutil("detach", mount)
                except (OSError, subprocess.SubprocessError):
                    if mount.is_mount():
                        _hdiutil("detach", "-force", mount)
    finally:
        for empty in (mount, private):
            try:
                empty.rmdir()
            except OSError:
                pass
    return _verified_mac_pkg(partial)


def _vb_mac_setup(archive, expected, progress, cancelled):
    # The adjacent 107 image is Intel-only. Mount only a pinned 108 image
    # extracted from the verified official ZIP, never a saved DMG or /Volumes.
    name = "VBCable_MACDriver_Pack108.dmg"
    folder = archive.parent
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        with zipfile.ZipFile(archive) as bundle:
            if bundle.getinfo(name).file_size != 2366044:
                raise ValueError("Mac 声卡镜像大小不匹配。")
            data = bundle.read(name)
        _check(cancelled)
        image = Path(tmp) / name
        image.write_bytes(data)
        if sys.platform == "darwin" and expected == _VB_MAC_ZIP_SHA:
            if hashlib.sha256(data).hexdigest() != _VB_MAC_DMG_SHA:
                raise ValueError("Mac 声卡镜像校验失败。")
            progress("正在提取虚拟声卡安装包…")
            partial = Path(tmp) / _VB_MAC_PKG
            try:
                if _copy_mac_pkg(image, partial, cancelled):
                    _check(cancelled)
                    os.replace(partial, folder / _VB_MAC_PKG)
                    return folder / _VB_MAC_PKG
            except InterruptedError:
                raise
            except (OSError, subprocess.SubprocessError):
                pass
            progress("请在声卡镜像内双击安装包。")
        _check(cancelled)
        os.replace(image, folder / name)
        return folder / name


def fetch(key: str, folder: Path, progress: Callable[[str], None], cancelled: Callable[[], bool],
          *, offline=False) -> Path | None:
    """Return a verified package. Windows VB-CABLE stays zipped until the user clicks Open."""
    if (sys.platform, key) not in _PACKAGES:
        raise ValueError("未知组件或不支持的系统。")
    url, expected, limit = _PACKAGES[sys.platform, key]
    _check(cancelled)
    folder = Path(folder).absolute()
    if key == "vbmac" and _verified_mac_pkg(folder / _VB_MAC_PKG):
        _check(cancelled)
        progress("安装包校验通过。")
        return folder / _VB_MAC_PKG
    target = folder / url.rsplit("/", 1)[1]
    ready = False
    if target.is_file() and not target.is_symlink() and target.stat().st_size <= limit:
        progress("正在校验缓存…")
        with target.open("rb") as stream:
            ready = hashlib.file_digest(stream, "sha256").hexdigest() == expected
    if not ready:
        if offline:
            return None
        folder.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            _check(cancelled)
            try:
                with tempfile.TemporaryDirectory(dir=folder) as staging:
                    partial = Path(staging) / "installer.part"
                    _download(url, partial, expected, limit, progress, cancelled)
                    _check(cancelled)
                    os.replace(partial, target)
                break
            except InterruptedError:
                raise
            except (OSError, ValueError) as exc:
                if attempt:
                    raise RuntimeError(f"下载安装组件失败。{exc}") from exc
                progress("下载未完成，正在重试…")
    _check(cancelled)
    progress("安装包校验通过。")
    if key == "vbmac":
        return _vb_mac_setup(target, expected, progress, cancelled)
    return target
