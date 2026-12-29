#!/bin/bash
# Double-click in Finder, or run ./Mac启动.command --prepare-only to check setup.
set -eu
cd "$(dirname "$0")"
unset PYTHONHOME PYTHONPATH QT_PLUGIN_PATH QT_QPA_PLATFORM_PLUGIN_PATH
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/3.11/bin:$PATH"
# Prefer the system's existing 3.11, otherwise keep a verified interpreter in this folder.
standalone="runtime/mac-python/python/bin/python3.11"
python=.venv/bin/python

fail() {
    printf '\nAI映像 · %s\n' "$1" >&2
    exit 1
}

[[ "$(uname -m)" == arm64 && "$(sw_vers -productVersion | cut -d. -f1)" -ge 14 ]] ||
    fail '需要运行 macOS 14 或更新版本的 Apple 芯片 Mac。请使用原生终端打开。'
[[ -f requirements.txt && -f main.py && -w . ]] ||
    fail '请先将完整项目解压到可写的文件夹。'

if [[ ! -x "$python" ]]; then
    [[ ! -e .venv ]] || fail '已有的 .venv 不可用，请将它移出项目后再试。'
    echo '正在为 AI映像 准备独立运行环境…'
    if [[ -x "$standalone" ]]; then
        base="$standalone"
    elif command -v python3.11 >/dev/null && python3.11 -I -c 'import platform,sys; sys.exit(platform.machine() != "arm64")'; then
        base=python3.11
    else
        echo '正在下载 Astral 独立版 Python 3.11，只保存到当前文件夹。'
        mkdir -p runtime
        tmp=$(mktemp -d "$PWD/runtime/python-setup.XXXXXXXX")
        trap 'rm -rf -- "$tmp"' EXIT
        url='https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-aarch64-apple-darwin-install_only_stripped.tar.gz'
        /usr/bin/curl -fsSL --retry 3 --connect-timeout 20 --proto '=https' --proto-redir '=https' "$url" -o "$tmp/python.tar.gz" || fail '下载失败，请检查网络或安装 Python 3.11 后重试。'
        digest=$(/usr/bin/shasum -a 256 "$tmp/python.tar.gz" | cut -d' ' -f1)
        [[ "$digest" == 4532afc17efb9c01267f8ff8e691b5cbd7479e5dfa77c8987043c8d6124af2c8 ]] || fail 'Python 安装包校验失败，请重新下载。'
        /usr/bin/tar -xzf "$tmp/python.tar.gz" -C "$tmp"
        [[ ! -e runtime/mac-python/python ]] || fail '已有的独立版 Python 不完整，请使用全新目录重试。'
        mkdir -p runtime/mac-python
        mv "$tmp/python" runtime/mac-python/
        rm -rf -- "$tmp"
        trap - EXIT
        base="$standalone"
    fi
    "$base" -I -m venv .venv
fi

"$python" -IB -c 'import platform,sys; sys.exit(sys.prefix == sys.base_prefix or sys.version_info[:2] != (3,11) or platform.machine() != "arm64")' ||
    fail '.venv 需要使用 Apple 芯片版 Python 3.11。请将现有环境移出项目后再试。'

# Reuse a developer environment without requiring pip or a network connection.
if ! "$python" -IB - 2>/dev/null <<'PY'
from importlib.metadata import version
from pathlib import Path
from packaging.requirements import Requirement

for line in Path("requirements.txt").read_text(encoding="utf-8").splitlines():
    if line.strip() and not line.lstrip().startswith("#"):
        req = Requirement(line)
        if (not req.marker or req.marker.evaluate()) and version(req.name) not in req.specifier:
            raise SystemExit(1)
PY
then
    echo '正在安装项目依赖，首次启动需要联网…'
    if "$python" -IB -m pip --version >/dev/null 2>&1; then
        "$python" -IB -m pip --isolated --disable-pip-version-check install --only-binary=:all: -r requirements.txt
    elif command -v uv >/dev/null; then
        uv pip install --python "$python" --only-binary=:all: -r requirements.txt
    else
        fail '已有环境缺少 pip，请安装 uv 或将 .venv 移出项目后重试。'
    fi
fi

if [[ "${1:-}" == --prepare-only ]]; then
    "$python" -IB -c 'from PySide6 import QtWidgets; import cv2, numpy, onnx, onnxruntime, pyvirtualcam, cv2_enumerate_cameras'
    echo 'AI映像 运行环境已就绪。'
    exit 0
fi
exec "$python" -E -s -B -X utf8 main.py
