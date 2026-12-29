"""Install our Apple Silicon package in the current user's home after Studio exits."""

import hashlib
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET

from .releases import MAC_INSTALLER, ReleaseError


_APP_ID = "io.github.eddyking2007.ai-yingxiang"
_VERSION = r"[0-9]{1,9}\.[0-9]{1,9}\.[0-9]{1,9}"
_MESSAGES = {
    "busy": "旧版还在运行，更新已取消。请完全退出 AI映像 后重试。",
    "hash": "安装前校验失败，未安装更新。请重新下载。",
    "install": "安装失败，请检查磁盘空间和个人「应用程序」目录的写入权限后重试。",
    "verify": "未能核实新版 AI映像，请从 GitHub 下载 Mac 安装包重新安装。",
    "open": "新版已安装，但自动打开失败。请使用个人「应用程序」里的 AI映像。",
    "ok": "AI映像 已更新到 {version}。",
}


def _result_file() -> Path:
    return Path.home() / "Library/Application Support/AIYingXiang/AI映像/update-result"


def consume_result() -> str | None:
    """Read a single bounded status record. Never display raw installer output."""
    result = _result_file()
    try:
        if not result.is_file() or result.is_symlink():
            return None
        with result.open("rb") as stream:
            record = stream.read(100).decode("ascii", "replace")
        result.unlink()
    except OSError:
        return None
    match = re.fullmatch(rf"([a-z]+) ({_VERSION})\n", record)
    if match and match[1] in _MESSAGES:
        return _MESSAGES[match[1]].format(version=match[2])
    return None


def _read(*args) -> bytes:
    return subprocess.run(args, check=True, capture_output=True, timeout=60).stdout


def _check_package(path: Path, version: str) -> None:
    """Check the package contract from tools/build_macos.py before quitting."""
    error = "安装包的应用、版本或安装位置不匹配，已取消更新。"
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        unpacked = Path(tmp) / "expanded"
        _read("/usr/sbin/pkgutil", "--expand", path, unpacked)
        client = unpacked / "Client.pkg"
        dist = ET.parse(unpacked / "Distribution").getroot()
        info = ET.parse(client / "PackageInfo").getroot()
        ident = _APP_ID + ".user"
        ref = dist.find("pkg-ref[@version]")
        bundle = info.find("bundle[@path='./AI映像.app']")
        if (
            dist.find("options[@hostArchitectures='arm64'][@require-scripts='false']") is None
            or dist.find("domains[@enable_currentUserHome='true'][@enable_localSystem='false']"
                         "[@enable_anywhere='false']") is None
            or dist.find(".//script") is not None
            or any(node.get("id") != ident for node in dist.iter("pkg-ref"))
            or ref is None or ref.get("version") != version or ref.get("auth") != "none"
            or ref.text != "#Client.pkg"
            or info.get("identifier") != ident or info.get("version") != version
            or info.get("install-location") != "/Applications" or info.get("relocatable") != "false"
            or info.find("scripts") is not None or (client / "Scripts").exists()
            or bundle is None or bundle.get("id") != _APP_ID
            or bundle.get("CFBundleShortVersionString") != version
        ):
            raise ReleaseError(error)
        entries = _read("/usr/bin/lsbom", "-s", client / "Bom").decode().splitlines()
        if "./AI映像.app" not in entries or any(
            name != "." and (".." in Path(name).parts or not Path(name).is_relative_to("AI映像.app"))
            for name in entries
        ):
            raise ReleaseError(error)
    domains = _read("/usr/sbin/installer", "-dominfo", "-pkg", path)
    if domains.strip() != b"CurrentUserHomeDirectory":
        raise ReleaseError("仅支持安装到当前用户目录，已取消更新。")


# All values, including paths, are positional arguments, never shell source.
# The helper lives outside the bundle being replaced. It only removes the
# dedicated download and its empty parent, never an app or a data directory.
_HELPER = r"""
umask 077
pid=$1 pkg=$2 expected=$3 version=$4 app=$5 result=$6 bundle_id=$7
cleanup() {
    /bin/rm -f "$pkg"
    /bin/rmdir "${pkg%/*}"
}
report() {
    tmp=$(/usr/bin/mktemp "$result.XXXXXXXX") || return 1
    printf '%s %s\n' "$1" "$version" > "$tmp" && /bin/mv -f "$tmp" "$result"
}
fail() { report "$1"; exit 1; }
trap cleanup EXIT
tries=0
while kill -0 "$pid" 2>/dev/null; do
    [ "$tries" -lt 300 ] || fail busy
    /bin/sleep 0.1
    tries=$((tries+1))
done
[ -f "$pkg" ] && [ ! -L "$pkg" ] || fail hash
digest=$(/usr/bin/openssl dgst -sha256 -r < "$pkg") || fail hash
[ "${digest%% *}" = "$expected" ] || fail hash
/usr/sbin/installer -pkg "$pkg" -target CurrentUserHomeDirectory || fail install
plist="$app/Contents/Info.plist"
[ ! -L "$app" ] && [ "$(/usr/bin/plutil -extract CFBundleIdentifier raw "$plist")" = "$bundle_id" ] &&
    [ "$(/usr/bin/plutil -extract CFBundleShortVersionString raw "$plist")" = "$version" ] &&
    /usr/bin/codesign --verify --deep --strict "$app" || fail verify
report ok
/usr/bin/open "$app" || fail open
"""


def launch_macos(path: Path, expected_sha256: str, version: str) -> None:
    """Hand off a private, verified download. The caller should now quit normally."""
    if (sys.platform != "darwin" or platform.machine() != "arm64"
            or int(platform.mac_ver()[0].split(".")[0] or 0) < 14 or os.geteuid() == 0):
        raise ReleaseError("请使用普通用户在 macOS 14 或更高版本的 Apple 芯片 Mac 上更新。")
    if not re.fullmatch(_VERSION, version) or not path.is_absolute() or path.name != MAC_INSTALLER:
        raise ReleaseError("Mac 更新版本或安装包格式不正确。")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ReleaseError("安装包缺少有效的 SHA-256 校验值。")
    app = Path.home() / "Applications/AI映像.app"
    result = _result_file()
    try:
        folder, item = path.parent.lstat(), path.lstat()
        if (not stat.S_ISDIR(folder.st_mode) or stat.S_IMODE(folder.st_mode) != 0o700
                or folder.st_uid != os.geteuid() or not stat.S_ISREG(item.st_mode)
                or item.st_uid != os.geteuid() or item.st_nlink != 1
                or app.parent.is_symlink() or app.is_symlink()):
            raise ReleaseError("更新路径不安全，已取消安装。")
        path = path.resolve(strict=True)
        with path.open("rb") as stream:
            if stream.read(4) != b"xar!":
                raise ReleaseError("这不是有效的 Mac 安装包。")
            stream.seek(0)
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256.lower():
                raise ReleaseError(_MESSAGES["hash"])
        _check_package(path, version)
        result.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        subprocess.Popen(
            ["/bin/sh", "-c", _HELPER, "ai-yingxiang-update", str(os.getpid()),
             str(path), expected_sha256.lower(), version, str(app), str(result), _APP_ID],
            cwd="/", start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(Path.home())},
        )
    except (OSError, subprocess.SubprocessError, ET.ParseError, UnicodeError, LookupError):
        raise ReleaseError("无法检查或启动 Mac 安装包，请检查磁盘空间后重试。") from None
