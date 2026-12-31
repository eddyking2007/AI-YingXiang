"""Pinned Deep-Live-Cam models, fetched directly from the author's model repo."""

from __future__ import annotations

from hashlib import sha256
from http.client import HTTPException
import os
from pathlib import Path
import stat
import sys
from urllib.error import HTTPError
import urllib.request

TERMS = "https://github.com/deepinsight/insightface#license"
TERMS_KEY = "insightface_research_v1"
BASE = "https://huggingface.co/hacksider/deep-live-cam/resolve/main/"
ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "buffalo_l/buffalo_l/det_10g.onnx": (
        16923827,
        "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    ),
    "buffalo_l/buffalo_l/w600k_r50.onnx": (
        174383860,
        "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
    ),
    "inswapper_128_fp16.onnx": (
        277680638,
        "6d51a9278a1f650cffefc18ba53f38bf2769bf4bbff89267822cf72945f8a38b",
    ),
}


def _linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _regular(path, *, partial=False):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (_linked(info) or not stat.S_ISREG(info.st_mode)
            or (partial and info.st_nlink != 1)):
        raise RuntimeError("模型路径包含链接或非普通文件，已停止准备。")
    return info


def _open_checked(path, info, *, write=False):
    # Never truncate an unchecked path. Windows lacks O_NOFOLLOW, so also
    # compare file identity on the opened handle before any read or write.
    mode = ("r+b" if info else "x+b") if write else "rb"
    flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    stream = open(path, mode, opener=lambda p, f: os.open(p, f | flags, 0o600))
    opened = os.fstat(stream.fileno())
    if (not stat.S_ISREG(opened.st_mode) or (write and opened.st_nlink != 1)
            or (info is not None and not os.path.samestat(info, opened))):
        stream.close()
        raise RuntimeError("模型文件在准备时发生变化，请重试。")
    return stream


def verify(path, size, expected):
    try:
        info = _regular(path)
        if info is None or info.st_size != size:
            return False
        digest = sha256()
        with _open_checked(path, info) as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest() == expected
    except RuntimeError:
        return False


def app_models() -> Path | None:
    # Use the same per-user Qt location as main.data_root on both platforms.
    # The standalone model downloader does not depend on Qt.
    from PySide6.QtCore import QCoreApplication, QStandardPaths

    if (QCoreApplication.instance() is None or QCoreApplication.applicationName() != "AI映像"
            or QCoreApplication.organizationName() != "AIYingXiang"):
        return None
    location = QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation)
    return Path(location) / "runtime/models" if Path(location).is_absolute() else None


def installed_cache(folder: Path, cancelled=lambda: False, *, metadata_only=False) -> Path | None:
    """Allow a source checkout to read a complete installed set, never write it.

    Only the wizard's quick invalidation check may use metadata alone.
    Scans and engine startup verify all bytes again on their worker threads.
    """
    if (folder != ROOT / "runtime/models" or getattr(sys, "frozen", False)
            or (ROOT / ".installed").is_file()):
        return None
    try:
        # Prefer a complete local set. A partial download stays untouched.
        if all(_regular(folder / Path(key).name) for key in FILES):
            return None
        cache = app_models()
        if cache is None or any(_linked(p.lstat()) for p in (cache.parent.parent, cache.parent, cache)):
            return None
        for key, (size, expected) in FILES.items():
            path = cache / Path(key).name
            info = _regular(path)
            if cancelled() or info is None or info.st_size != size:
                return None
            if not metadata_only and not verify(path, size, expected):
                return None
        return cache
    except (OSError, RuntimeError):
        return None


def prepare_video(folder: Path, report, cancelled) -> Path:
    cache = installed_cache(folder, cancelled)
    if cache is not None:
        return cache
    if not cancelled():
        prepare(folder, report, cancelled)
    return folder


def pending_bytes(target, size, expected):
    """Estimate a missing model's transfer without promoting a partial file."""
    tmp = target.with_suffix(".part")
    info = _regular(tmp, partial=True)
    if info and info.st_size < size:
        return size - info.st_size
    if info and info.st_size == size and verify(tmp, size, expected):
        return 0
    return size


def _receive(url, tmp, info, offset, size, msg, report, cancelled):
    headers = {"User-Agent": "AI-YingXiang", "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=30) as src:
        if (not src.geturl().startswith("https://")
                or src.headers.get("Content-Encoding", "identity").lower() != "identity"):
            raise ValueError("模型下载来源或编码异常。")
        if src.status == 200 and not src.headers.get("Content-Range"):
            if offset:
                report("服务器不支持续传，改为完整下载。")
            offset = 0
        elif (src.status != 206 or src.headers.get("Content-Range") !=
              f"bytes {offset}-{size - 1}/{size}"):
            raise ValueError("服务器返回的下载范围不正确。")
        length = src.headers.get("Content-Length")
        if length is not None and length != str(size - offset):
            raise ValueError("服务器返回的文件大小不正确。")
        if cancelled():
            return
        with _open_checked(tmp, info, write=True) as f:
            if offset and os.fstat(f.fileno()).st_size != offset:
                raise RuntimeError("续传文件已发生变化，请重试。")
            f.seek(offset)
            if not offset:
                f.truncate()
            last = int(100 * offset / size)
            while not cancelled():
                chunk = src.read(512 * 1024)
                if not chunk:
                    break
                if f.tell() + len(chunk) > size:
                    raise ValueError("下载的文件超出预期大小。")
                f.write(chunk)
                ratio = int(100 * f.tell() / size)
                if ratio != last:
                    report(f"{msg} · {ratio}%")
                    last = ratio
            if not cancelled() and f.tell() != size:
                raise OSError("下载中断。")


def prepare(folder: Path, report=print, cancelled=lambda: False):
    folder.mkdir(exist_ok=True, parents=True)
    if _linked(folder.lstat()):
        raise RuntimeError("模型目录是链接，已停止准备。")
    for i, (key, (size, expected)) in enumerate(FILES.items(), 1):
        if cancelled():
            return
        target = folder / Path(key).name
        _regular(target)
        if verify(target, size, expected):
            continue
        tmp = target.with_suffix(".part")
        restart = False
        for attempt in range(3):
            if cancelled():
                return
            try:
                info = _regular(tmp, partial=True)
                complete = info and info.st_size == size and verify(tmp, size, expected)
                if not complete:
                    offset = info.st_size if info and not restart and info.st_size < size else 0
                    restart = False
                    msg = ("正在续传" if offset else "正在下载") + f"视频模型 {i}/{len(FILES)}"
                    report(f"{msg} · {int(100 * offset / size)}%")
                    _receive(BASE + key, tmp, info, offset, size, msg, report, cancelled)
                    if cancelled():
                        return
                    if not verify(tmp, size, expected):
                        raise ValueError("模型 SHA-256 校验失败。")
                if cancelled():
                    return
                _regular(tmp, partial=True)
                _regular(target)
                tmp.replace(target)
                break
            except (OSError, HTTPException, ValueError) as exc:
                if isinstance(exc, HTTPError):
                    exc.close()
                if cancelled():
                    return
                restart = (isinstance(exc, ValueError)
                           or isinstance(exc, HTTPError) and exc.code in (400, 405, 416, 501))
                if attempt == 2:
                    reason = "校验或下载范围异常" if restart else "下载中断，请检查网络和磁盘空间"
                    raise RuntimeError(f"{target.name} {reason}，请重新准备。") from exc
                report("校验或范围异常，正在重新下载。" if restart else "下载中断，正在重试。")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="InsightFace 预训练模型仅限非商业研究。详见 " + TERMS)
    parser.add_argument("--research", action="store_true", help="确认用途符合模型条款后下载并校验")
    if not parser.parse_args().research:
        parser.error("先阅读模型条款 " + TERMS + "。仅在符合条件时加 --research")
    prepare(Path(__file__).resolve().parents[1] / "runtime/models")
