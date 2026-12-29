"""Device pipeline. Raw frames never cross the capture/swap boundary into an output."""

from __future__ import annotations
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from . import models


def cameras():
    import cv2_enumerate_cameras as enum

    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_DSHOW
    try:
        return [
            (str(c.name), (int(c.index), backend))
            for c in enum.enumerate_cameras(backend)
            if "obs virtual" not in str(c.name).lower() and "obs-camera" not in str(c.name).lower()
        ]
    except (OSError, RuntimeError, NotImplementedError, AttributeError):
        return []


def open_camera(spec):
    index, backend = spec
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("摄像头无法打开。请确认权限，并关闭占用该设备的程序。")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def read_image(path):
    photo = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        raise ValueError("照片读取失败，请选 JPG 或 PNG 文件。")
    return photo


def fit(frame, size):
    w, h = size
    fh, fw = frame.shape[:2]
    scale = min(w / fw, h / fh)
    width, height = min(w, round(fw * scale)), min(h, round(fh * scale))
    if (fw, fh) != (width, height):
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        frame = cv2.resize(frame, (width, height), interpolation=method)
    dx, dy = (w - width) // 2, (h - height) // 2
    if (width, height) != size:
        frame = cv2.copyMakeBorder(
            frame, dy, h - height - dy, dx, w - width - dx, cv2.BORDER_CONSTANT, value=(26, 22, 19)
        )
    return np.ascontiguousarray(frame)


def cover(size):
    w, h = size
    a = np.full((h, w, 3), (34, 26, 20), dtype=np.uint8)
    center = (w // 2, h // 2)
    cv2.circle(a, center, h // 9, (65, 57, 45), -1, cv2.LINE_AA)
    cv2.circle(a, center, h // 9, (105, 200, 147), 2, cv2.LINE_AA)
    for x, f in zip(range(-2, 3), (0.25, 0.55, 1, 0.55, 0.25)):
        row = int(h * 0.045 * f)
        col = center[0] + int(x * h * 0.022)
        cv2.line(a, (col, center[1] - row), (col, center[1] + row), (149, 241, 175), 5, cv2.LINE_AA)
    return a


def marked(frame, size):
    """An opaque AI disclosure is burned into the outgoing video itself."""
    a = fit(frame, size).copy()
    x, y = int(size[0] * 0.035), int(size[1] * 0.05)
    cv2.rectangle(a, (x, y), (x + 119, y + 30), (38, 29, 20), -1)
    cv2.circle(a, (x + 14, y + 15), 4, (166, 235, 128), -1, cv2.LINE_AA)
    cv2.putText(
        a, "AI AVATAR", (x + 26, y + 21), cv2.FONT_HERSHEY_DUPLEX, 0.51, (245, 246, 230), 1, cv2.LINE_AA
    )
    return a


def virtual_device(size):
    import pyvirtualcam

    return pyvirtualcam.Camera(
        width=size[0], height=size[1], fps=25, fmt=pyvirtualcam.PixelFormat.BGR, backend="obs"
    )


class LatestCamera:
    """Capture constantly and replace the last unread image to prevent stale queues."""

    def __init__(self, cap):
        self.cap = cap
        self.stop = threading.Event()
        self.changed = threading.Event()
        self.latest = None
        self.failed = False
        self.thread = threading.Thread(target=self._read, daemon=True)

    def _read(self):
        try:
            while not self.stop.is_set():
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    break
                self.latest = frame
                self.changed.set()
        finally:
            self.failed = True
            self.changed.set()
            self.cap.release()

    def read(self):
        if not self.changed.wait(3) or self.failed:
            raise RuntimeError("摄像头已断开或没有返回画面。")
        self.changed.clear()
        return self.latest

    def close(self):
        self.stop.set()
        self.thread.join(1)


class FrameGuard:
    """Debounce brief detection gaps using only finished, labelled frames."""

    def __init__(self, waiting):
        self.waiting = waiting
        self.previous = None
        self.valid_until = 0.0
        self.recovering = False
        self.confirming = False
        self.route = None

    def select(self, rendered, tracking_miss, reason, now, route):
        if route != self.route:
            # Never replay a preview frame after starting or unmuting output.
            self.previous = None
            self.confirming = False
            self.route = route
        if rendered is not None:
            if self.recovering and not self.confirming:
                self.confirming = True
                return self.waiting, "正在重新确认人脸…"
            self.recovering = self.confirming = False
            self.previous = rendered
            self.valid_until = now + 0.18
            return rendered, "正在换脸"
        self.confirming = False
        if tracking_miss and self.previous is not None and now < self.valid_until:
            return self.previous, "正在重新定位…"
        self.previous = None
        self.recovering = True
        return self.waiting, "已遮挡 · " + (reason or "未识别到单人脸")


class VideoSession(QThread):
    status = Signal(str)
    problem = Signal(str)
    output = Signal(bool, str)
    backend = Signal(str)
    stats = Signal(float, float)

    def __init__(
        self,
        root: Path,
        source: str,
        spec,
        size=(1280, 720),
        provider="auto",
        camera_factory: Callable = open_camera,
        virtual_factory: Callable = virtual_device,
        engine_factory=None,
    ):
        super().__init__()
        self.root, self.source, self.spec = root, source, spec
        self.size, self.provider = size, provider
        self._camera, self._virtual, self._factory = camera_factory, virtual_factory, engine_factory
        self.sharing = threading.Event()
        # A linked session can open OBS on its waiting card while the voice
        # engine warms up. Local preview keeps running independently.
        self.hold = threading.Event()
        self.cancel = threading.Event()
        self.last = None
        self.capture_size = None
        self._last_backend = None
        self.waiting = marked(cover(size), size)

    def stop(self):
        self.sharing.clear()
        self.cancel.set()

    def _engine(self):
        if self._factory:
            return self._factory()
        from .swap import SwapEngine

        directory = self.root / "runtime" / "models"
        models.prepare(directory, self.status.emit, self.cancel.is_set)
        if self.cancel.is_set():
            return None
        self.status.emit("正在加载人脸模型…")
        return SwapEngine(directory, provider=self.provider, enhance=self.size[0] >= 1280)

    def _close_device(self, dev):
        if dev is not None:
            try:
                dev.send(self.waiting)
            except Exception:
                pass
            try:
                dev.close()
            except Exception:
                pass

    def run(self):
        camera = device = None
        try:
            calibration = self.spec is None
            if not calibration:
                self.status.emit("正在检查模型…")
                engine = self._engine()
                if self.cancel.is_set():
                    return
                self.status.emit("正在识别照片…")
                engine.set_source(read_image(self.source))
                if self.cancel.is_set():
                    return
                self.status.emit("正在连接摄像头…")
                camera = LatestCamera(self._camera(self.spec))
                camera.thread.start()
            guard = FrameGuard(self.waiting)
            samples, then, elapsed = 0, time.monotonic(), 0.0
            prev = ""
            while not self.cancel.is_set():
                if self.sharing.is_set() and device is None:
                    try:
                        device = self._virtual(self.size)
                        device.send(self.waiting)
                        self.output.emit(True, "OBS Virtual Camera")
                    except Exception as e:
                        self._close_device(device)
                        device = None
                        self.sharing.clear()
                        self.output.emit(False, str(e))
                if not self.sharing.is_set() and device is not None:
                    self._close_device(device)
                    device = None
                    self.output.emit(False, "")
                held = self.hold.is_set()
                if calibration:
                    self.cancel.wait(0.04)
                    out = self.waiting
                    text = "测试卡 · 不采集画面"
                else:
                    frame = camera.read()
                    start = time.monotonic()
                    self.capture_size = (frame.shape[1], frame.shape[0])
                    # Don't shrink or letterbox the input before locating the face.
                    # Resize the completed composite once for the selected output.
                    swapped = engine.process(frame)
                    backend = engine.provider
                    if getattr(engine, "enhancing", False) is True:
                        backend += " · AI 细节增强"
                    if backend != self._last_backend:
                        self.backend.emit(backend)
                        self._last_backend = backend
                    elapsed += time.monotonic() - start
                    samples += 1
                    rendered = None if swapped is None else marked(swapped, self.size)
                    now = time.monotonic()
                    out, text = guard.select(
                        rendered, getattr(engine, "tracking_miss", False) is True, getattr(engine, "status", ""),
                        now, (device is not None, held),
                    )
                    if now - then >= 1:
                        self.stats.emit(samples / (now - then), elapsed * 1000 / samples)
                        samples, then, elapsed = 0, now, 0.0
                if self.cancel.is_set():
                    break
                if text != prev:
                    self.status.emit(text)
                    prev = text
                self.last = out
                if device is not None and self.sharing.is_set():
                    try:
                        device.send(self.waiting if held or self.hold.is_set() else out)
                    except Exception as e:
                        self._close_device(device)
                        device = None
                        self.sharing.clear()
                        self.output.emit(False, str(e))
        except Exception as e:
            if not self.cancel.is_set():
                self.problem.emit(str(e))
        finally:
            self._close_device(device)
            if camera:
                camera.close()
            self.last = None
