"""Check public GitHub releases and stage one verified installer. Never run it here."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import platform
import re
import shutil
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

_REPO = "eddyking2007/AI-YingXiang"
_API = f"https://api.github.com/repos/{_REPO}/releases/latest"
_BASE = f"https://github.com/{_REPO}/releases"
RELEASES_URL = f"{_BASE}/latest"
WINDOWS_INSTALLER = "AI-YingXiang-Windows-x64-Setup.exe"
MAC_INSTALLER = "AI-YingXiang-macOS-arm64.pkg"
_ASSET_HOSTS = {
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
    "github-releases.githubusercontent.com",
}
_MAX_PACKAGE = 512 * 1024 * 1024
_MAX_METADATA = 1024 * 1024
_VERSION = re.compile(r"(?:0|[1-9][0-9]{0,8})(?:\.(?:0|[1-9][0-9]{0,8})){2}")


class ReleaseError(RuntimeError):
    """An update problem suitable for display without network or local path details."""


@dataclass(frozen=True, slots=True)
class Release:
    version: str
    name: str
    url: str
    size: int
    sha256: str


def _installer(platform_name=None, machine=None):
    system = sys.platform if platform_name is None else platform_name
    arch = (platform.machine() if machine is None else machine).lower()
    if system == "win32" and arch in {"amd64", "x86_64"}:
        return WINDOWS_INSTALLER
    if system == "darwin" and arch in {"arm64", "aarch64"}:
        return MAC_INSTALLER
    raise ReleaseError("自动更新目前只支持 Windows x64 和 Apple 芯片的 Mac。")


def _asset_url(url):
    parts = urlsplit(url)
    return parts.scheme == "https" and parts.netloc in _ASSET_HOSTS and not parts.fragment


class _Redirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never follow a repository transfer or fall back to a mirror.
        if req.full_url == _API or not _asset_url(newurl):
            raise ReleaseError("更新地址发生异常跳转，已停止。")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url):
    api = url == _API
    headers = {"User-Agent": "AI-YingXiang"}
    if api:
        headers["Accept"] = "application/vnd.github+json"
    request = Request(url, headers=headers)
    try:
        response = build_opener(_Redirects()).open(request, timeout=8 if api else 15)
    except HTTPError as error:
        error.close()
        if api and error.code == 404:
            return None
        if error.code in (403, 429):
            raise ReleaseError("GitHub 暂时限制访问，请稍后重试。") from None
        raise ReleaseError(f"GitHub 请求失败（{error.code}），请稍后重试。") from None
    final = response.geturl()
    if response.status != 200 or (final != url and (api or not _asset_url(final))):
        response.close()
        raise ReleaseError("GitHub 返回的更新地址或状态异常，已停止。")
    return response


def _metadata():
    deadline = time.monotonic() + 15
    try:
        response = _open(_API)
        if response is None:
            return None
        with response:
            body = bytearray()
            while chunk := response.read1(64 * 1024):
                if time.monotonic() > deadline:
                    raise ReleaseError("检查更新超时，请稍后重试。")
                body.extend(chunk)
                if len(body) > _MAX_METADATA:
                    raise ReleaseError("GitHub 返回的版本信息过大。")
        data = json.loads(body)
    except (OSError, HTTPException):
        raise ReleaseError("无法连接 GitHub，请检查网络后重试。") from None
    except (ValueError, RecursionError):
        raise ReleaseError("无法读取 GitHub 版本信息。") from None
    if not isinstance(data, dict):
        raise ReleaseError("GitHub 版本信息格式异常。")
    return data


def _validate(item: Release, expected: str):
    if item.name != expected or not isinstance(item.version, str) or not _VERSION.fullmatch(item.version):
        raise ReleaseError("安装包与当前系统或版本不匹配。")
    if item.url != f"{_BASE}/download/v{item.version}/{expected}":
        raise ReleaseError("安装包地址与官方发布地址不符，已停止。")
    if type(item.size) is not int or not 0 < item.size <= _MAX_PACKAGE:
        raise ReleaseError("安装包大小异常，已停止。")
    if not isinstance(item.sha256, str) or not re.fullmatch("[0-9a-f]{64}", item.sha256):
        raise ReleaseError("安装包缺少有效的 SHA-256 校验信息，已停止。")


def check_latest(current: str, *, platform_name=None, machine=None) -> Release | None:
    """Compare numeric versions, considering only official stable vX.Y.Z releases."""
    if not isinstance(current, str) or not _VERSION.fullmatch(current):
        raise ReleaseError("无法识别本机版本号。")
    name = _installer(platform_name, machine)
    data = _metadata()
    if data is None or data.get("draft") is True or data.get("prerelease") is True:
        return None
    if data.get("draft") is not False or data.get("prerelease") is not False:
        raise ReleaseError("无法确认 GitHub 正式版的发布状态。")
    tag = data.get("tag_name")
    if not isinstance(tag, str) or not tag.startswith("v") or not _VERSION.fullmatch(tag[1:]):
        return None
    version = tag[1:]
    if tuple(map(int, version.split("."))) <= tuple(map(int, current.split("."))):
        return None
    assets = data.get("assets")
    if not isinstance(assets, list):
        raise ReleaseError("GitHub 未提供安装包列表。")
    matches = [a for a in assets if isinstance(a, dict) and a.get("name") == name]
    if len(matches) != 1 or matches[0].get("state") != "uploaded":
        raise ReleaseError("新版暂未提供可用的本机安装包，请稍后重试。")
    asset = matches[0]
    digest = asset.get("digest")
    sha = digest[7:] if isinstance(digest, str) and digest.startswith("sha256:") else ""
    release = Release(version, name, asset.get("browser_download_url"), asset.get("size"), sha)
    _validate(release, name)
    return release


def download(release: Release, folder: Path, progress: Callable[[int], None],
             cancelled: Callable[[], bool]) -> Path:
    """Use a new directory per download. A path is returned only after verification."""
    _validate(release, _installer())
    if cancelled():
        raise InterruptedError("已取消更新。")
    staging = None
    complete = False
    deadline = time.monotonic() + 1800
    try:
        folder.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix="update-", dir=folder))
        target = staging / release.name
        partial = staging / "download.part"
        digest = hashlib.sha256()
        size = percent = 0
        progress(0)
        with _open(release.url) as response, partial.open("xb") as stream:
            length = response.headers.get("Content-Length")
            if length is not None and length != str(release.size):
                raise ReleaseError("下载大小与发布信息不符，已停止。")
            while True:
                if cancelled():
                    raise InterruptedError("已取消更新。")
                if time.monotonic() > deadline:
                    raise ReleaseError("下载超时，请重试。")
                chunk = response.read1(256 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > release.size:
                    raise ReleaseError("下载大小超出发布信息，已停止。")
                stream.write(chunk)
                digest.update(chunk)
                value = min(99, size * 100 // release.size)
                if value != percent:
                    percent = value
                    progress(value)
        if cancelled():
            raise InterruptedError("已取消更新。")
        if size != release.size or digest.hexdigest() != release.sha256:
            raise ReleaseError("安装包不完整或 SHA-256 校验失败，请重新下载。")
        partial.rename(target)
        progress(100)
        complete = True
        return target
    except InterruptedError:
        raise
    except (OSError, HTTPException, ValueError):
        if cancelled():
            raise InterruptedError("已取消更新。") from None
        raise ReleaseError("下载更新失败，请检查网络和磁盘空间后重试。") from None
    finally:
        if staging is not None and not complete:
            shutil.rmtree(staging, ignore_errors=True)
