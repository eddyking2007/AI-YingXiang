"""Private VCClient v3 process and direct device routing for the desktop UI."""

from __future__ import annotations

import atexit
import http.client
import json
import os
import re
import secrets
import socket
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import quote, urlencode

from .vcclient import ARTIFACTS, VERSION, bundled_server, install_server, supervise, system_tag


def can_scan_offline(root: Path) -> bool:
    """Cheap presence check. The worker verifies the actual executable before use."""
    try:
        tag = system_tag()
        folder = Path(root) / "runtime" / "voice"
        shared = folder / "data" / "shared"
        engine = bundled_server(tag) or folder / tag / Path(ARTIFACTS[tag][2]).name
        return (
            engine.is_file() and engine.stat().st_size > 0
            and (shared / "hubert_base.pt").stat().st_size == 189507909
            and (shared / "astraf0.pt").stat().st_size == 4335412
        )
    except (OSError, RuntimeError):
        return False


def virtual_audio(name: str) -> bool:
    """Exclude known loopbacks even when the OS default is a virtual device."""
    text = re.sub(r"[\W_]+", "", name.casefold())
    return any(token in text for token in (
        "blackhole", "cableinput", "cableoutput", "vbaudio", "virtualcable",
        "vbcable", "virtualaudio", "soundflower", "loopbackaudio", "虚拟音频", "虛擬音訊",
    ))


def _snapshot(raw: dict) -> dict:
    """Normalize shared-model downloads and runtime errors for a single status label."""
    files = raw["shared_models"]
    shared = [files["hubert"], files["astraf0"]]
    ready = all(part["state"] == "ready" for part in shared)
    total = sum(part["total"] for part in shared)
    size = sum(part["bytes"] for part in shared)
    state = raw["state"]
    error = raw.get("last_error") or ""
    device_error = raw.get("device_error")
    if device_error and state == "error":
        endpoint = "麦克风" if device_error.get("direction") == "input" else "输出设备"
        reason = {
            "device_busy": "正被其他程序占用，请关闭占用它的程序后重新检测。",
            "device_not_found": "已断开，请重新连接后刷新设备。",
            "device_unsupported_config": "当前格式不支持，请换一个设备后重试。",
        }.get(device_error.get("kind"), "无法打开，请检查权限和连接后重新检测。")
        error = endpoint + reason
    failed = next((part for part in shared if part["state"] == "error"), None)
    if failed:
        error = "语音组件下载失败，请检查网络后重试。" + (failed.get("error") or "")
    if error:
        state, message = "error", error
    elif not ready:
        message = f"正在准备语音组件 · {size / 1e6:.0f} / {total / 1e6:.0f} MB"
    elif state == "running":
        message = "正在变声"
    elif state == "loading":
        message = "正在加载音色"
    else:
        message = "语音组件已就绪"

    return {
        "state": state,
        "message": message,
        "error": error,
        "ready": ready,
        "level_db": raw.get("output_level_db", -120.0),
        "input_db": raw.get("input_level_db", -120.0),
        "proc_ms": raw.get("perf", {}).get("proc_ms_p50", 0),
        "models_rev": raw.get("models_rev", 0),
        "samples": raw.get("samples", []),
        "bytes": size,
        "total": total,
    }


class VoiceEngine:
    """One local, token-protected daemon. No microphone opens until start()."""

    def __init__(self, root: Path):
        self.directory = Path(root).resolve() / "runtime" / "voice"
        self._proc: subprocess.Popen | None = None
        self._token = ""
        self._port = 0
        self._lock = threading.RLock()
        self._setup = threading.Lock()
        self._closed = False
        self._online = False
        self._cached_only = False
        self._backend = "cpu"
        atexit.register(self.close)

    def _alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    def _request(self, method: str, path: str, data=None, timeout=4) -> dict:
        if not self._alive():
            raise RuntimeError("语音服务尚未启动或已退出，请重新连接。")
        conn = http.client.HTTPConnection("127.0.0.1", self._port, timeout=timeout)
        headers = {"Authorization": f"Bearer {self._token}"}
        if isinstance(data, dict):
            data = json.dumps(data).encode()
            headers["Content-Type"] = "application/json"
        elif data is not None:
            headers["Content-Type"] = "application/octet-stream"
            headers["Content-Length"] = str(os.fstat(data.fileno()).st_size)
        try:
            conn.request(method, "/api/v1/" + path, body=data, headers=headers)
            response = conn.getresponse()
            payload = response.read()
            if response.status >= 400:
                try:
                    reason = json.loads(payload)["error"]["message"]
                except (ValueError, KeyError, TypeError):
                    reason = response.reason
                raise RuntimeError(f"变声服务返回 {response.status}，{reason}")
            return json.loads(payload) if payload else {}
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise RuntimeError(f"无法连接本机变声服务。{exc}") from exc
        finally:
            conn.close()

    def prepare(self, *, cached_only=False) -> dict:
        """Install a verified build if necessary. Shared downloads continue in VCClient."""
        with self._setup:
            if self._online and self._alive():
                # A failed stream can leave last_error latched even after stop.
                # A user-requested refresh must make a fresh, inactive route
                # possible. Keep shared downloads alive for retry_download().
                try:
                    status = self.status()
                except RuntimeError:
                    status = None
                if status and status.get("state") in ("loading", "starting", "running"):
                    return status
                upgrade = self._cached_only and not cached_only
                if status and not upgrade and (not status["error"] or not status["ready"]):
                    return status
                with self._lock:
                    self._shutdown()
            exe = install_server(self.directory, cached_only=cached_only)
            data = self.directory / "data"
            data.mkdir(parents=True, exist_ok=True)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            with self._lock:
                if self._closed:
                    raise RuntimeError("语音服务已关闭。")
                self._port, self._token = port, secrets.token_hex(24)
                self._online = False
                self._shutdown()
                self._proc = supervise(exe, data, port, self._token, cached_only=cached_only)
                self._cached_only = cached_only

            deadline = time.monotonic() + 40
            try:
                while True:
                    try:
                        info = self._request("GET", "info", timeout=1)
                        break
                    except RuntimeError:
                        if not self._alive() or time.monotonic() > deadline:
                            raise
                        time.sleep(0.1)
                if info["version"] != VERSION or info["api"] != "v1":
                    raise RuntimeError("本机变声服务版本不匹配。")
                self._backend = info.get("recommended_backend") or "cpu"
                self._online = True
                return self.status()
            except Exception:
                with self._lock:
                    self._shutdown()
                raise

    def inventory(self) -> dict:
        audio = self._request("GET", "audio/devices")["devices"]
        models = self._request("GET", "models")
        samples = self._request("GET", "samples")["samples"]

        def devices(direction):
            return [
                {"id": d["id"], "name": d["name"], "default": d.get("default_" + direction, False)}
                for d in audio
                if d.get(direction) and d.get("id")
            ]

        return {
            "inputs": devices("input"),
            "outputs": devices("output"),
            "models": models["models"],
            "selected": models.get("selected"),
            "samples": samples,
            "backend": self._backend,
        }

    def retry_download(self) -> None:
        self._request("POST", "shared-models/download")

    def cancel_preparation(self) -> bool:
        """Stop our idle downloader without closing the reusable worker."""
        with self._lock:
            if self._alive():
                info = self.status()
                if info["ready"] or info["state"] not in ("stopped", "error"):
                    return False
            # Shared-model transfers belong to this private daemon, not
            # the Qt task. Closing its input also stops those transfers.
            self._shutdown()
            return True

    def download_sample(self, sample_id: str) -> None:
        self._request("POST", f"samples/{quote(sample_id, safe='')}/download")

    def cancel_sample(self, sample_id: str) -> None:
        self._request("POST", f"samples/{quote(sample_id, safe='')}/cancel")

    def import_model(self, path: Path) -> str:
        path = Path(path)
        if not path.is_file() or path.suffix.lower() != ".pth":
            raise ValueError("请选择 RVC v2 的 .pth 音色文件。")
        # Only VCClient parses these files. Never use Python pickle or torch.load here.
        with path.open("rb") as stream:
            reply = self._request(
                "POST", "models/upload?" + urlencode({"name": path.stem}), stream, timeout=120
            )
        return reply["model"]["id"]

    def status(self) -> dict:
        if self._online and self._alive():
            return _snapshot(self._request("GET", "status", timeout=2))
        crashed = self._proc is not None and not self._alive()
        error = "语音服务已退出，请重新连接。" if crashed else ""
        return {
            "state": "error" if crashed else "stopped",
            "error": error,
            "ready": False,
            "message": error or "语音服务尚未启动",
            "proc_ms": 0.0,
            "level_db": -120.0,
            "input_db": -120.0,
            "models_rev": 0,
            "samples": [],
            "bytes": 0,
            "total": 0,
        }

    def set_pitch(self, semitones: int) -> None:
        with self._lock:
            self._request("PATCH", "settings", {"pitch_shift": int(semitones)})

    def start(self, model_id: str, input_id: str, output_id: str, pitch: int = 0) -> dict:
        """Only start on explicitly selected devices. Never substitute a system default."""
        with self._lock:
            if not model_id or not input_id or not output_id:
                raise ValueError("请先选择音色、麦克风和输出设备。")
            if input_id == output_id:
                raise ValueError("通话输入和输出不能是同一个音频设备。")
            status = self.status()
            if not status["ready"]:
                raise RuntimeError(status["message"])
            if status["state"] in {"loading", "running"}:
                self.stop()
            devices = self._request("GET", "audio/devices")["devices"]
            for field, target in (("input", input_id), ("output", output_id)):
                device = next((d for d in devices if d["id"] == target and d.get(field)), None)
                if not device:
                    raise ValueError("所选音频设备已断开，请刷新并重新选择。")
                if field == "input" and virtual_audio(device["name"]):
                    raise ValueError("虚拟声卡不能作为麦克风输入。请重新选择实体麦克风。")
            self._request("POST", f"models/{quote(model_id, safe='')}/select")
            self._request(
                "PATCH",
                "settings",
                {
                    "pitch_shift": int(pitch),
                    "passthrough": False,
                    "backend": self._backend,
                    "lite_mode": "lite1",
                    "f0_estimator": "astraf0",
                },
            )
            self._request(
                "PUT",
                "route",
                {
                    "input": "mic",
                    "output": "speaker",
                    "input_device": input_id,
                    "output_device": output_id,
                    "monitor_device": None,
                    "input_exclusive": False,
                    "output_exclusive": False,
                },
            )
            try:
                result = self._request("POST", "start?wait_ms=250", timeout=4)
            except RuntimeError:
                # If the caller missed the response, don't leave an unknown live route.
                self.stop()
                raise
            return _snapshot(result["status"])

    def stop(self) -> None:
        with self._lock:
            if self._online and self._alive():
                try:
                    reply = self._request("POST", "stop?wait_ms=1000", timeout=2)
                    if not reply["settled"] or reply["status"]["state"] not in {"stopped", "error"}:
                        self._shutdown()
                except RuntimeError:
                    self._shutdown()

    def _shutdown(self) -> None:
        self._online = False
        if self._proc:
            self._proc.stdin.close()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        self._proc = None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._shutdown()
            atexit.unregister(self.close)
