"""Pinned Deep-Live-Cam models, fetched directly from the author's model repo."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import urllib.request

TERMS = "https://github.com/deepinsight/insightface#license"
TERMS_KEY = "insightface_research_v1"
BASE = "https://huggingface.co/hacksider/deep-live-cam/resolve/main/"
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


def verify(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def prepare(folder: Path, report=print, cancelled=lambda: False):
    folder.mkdir(exist_ok=True, parents=True)
    for i, (key, (size, expected)) in enumerate(FILES.items(), 1):
        if cancelled():
            return
        target = folder / Path(key).name
        if verify(target, size, expected):
            continue
        tmp = target.with_suffix(".part")
        for attempt in range(3):
            try:
                msg = f"正在下载视频模型 {i}/3"
                report(msg)
                req = urllib.request.Request(BASE + key, headers={"User-Agent": "AI-YingXiang/0.3"})
                with urllib.request.urlopen(req, timeout=30) as src, tmp.open("wb") as f:
                    last = 0
                    while chunk := src.read(1024 * 512):
                        if cancelled():
                            return
                        f.write(chunk)
                        if f.tell() > size:
                            raise ValueError("下载的文件超出预期大小")
                        ratio = int(100 * f.tell() / size)
                        if ratio != last:
                            report(f"{msg} · {ratio}%")
                            last = ratio
                if not verify(tmp, size, expected):
                    raise ValueError("模型文件校验未通过")
                tmp.replace(target)
                break
            except (OSError, ValueError) as e:
                if attempt == 2:
                    raise RuntimeError(f"下载 {target.name} 失败，请检查网络后重试。{e}") from e
            finally:
                tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="InsightFace 预训练模型仅限非商业研究。详见 " + TERMS)
    parser.add_argument("--research", action="store_true", help="确认用途符合模型条款后下载并校验")
    if not parser.parse_args().research:
        parser.error("先阅读模型条款 " + TERMS + "。仅在符合条件时加 --research")
    prepare(Path(__file__).resolve().parents[1] / "runtime/models")
