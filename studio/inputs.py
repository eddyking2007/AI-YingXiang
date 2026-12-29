"""Explicit input checks. Only counters and signal level leave the worker."""

import math
import sys
import threading
import time

from PySide6.QtCore import QEventLoop, QThread, QTimer, QUrl, Signal, Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QHBoxLayout, QVBoxLayout

from . import video
from .visuals import button, label

CAMERA = "摄像头"
MIC = "麦克风"


def authorization(device):
    if sys.platform != "darwin":
        return "按系统权限测试"
    import AVFoundation as av
    kind = av.AVMediaTypeVideo if device == CAMERA else av.AVMediaTypeAudio
    state = av.AVCaptureDevice.authorizationStatusForMediaType_(kind)
    return {0: "待授权", 1: "受系统限制", 2: "未授权", 3: "已授权"}.get(state, "未知")


def request_access(device):
    """Wait for the OS response before OpenCV or the voice subprocess opens a device."""
    if sys.platform != "darwin":
        return
    import AVFoundation as av
    state = authorization(device)
    if state == "待授权":
        kind = av.AVMediaTypeVideo if device == CAMERA else av.AVMediaTypeAudio
        loop = QEventLoop()
        poll = QTimer()
        poll.setInterval(150)
        deadline = time.monotonic() + 90
        def finish():
            if authorization(device) != "待授权" or time.monotonic() >= deadline:
                loop.quit()
        poll.timeout.connect(finish)
        av.AVCaptureDevice.requestAccessForMediaType_completionHandler_(kind, lambda _: None)
        poll.start()
        loop.exec(QEventLoop.ExcludeUserInputEvents)
        poll.stop()
        state = authorization(device)
    if state != "已授权":
        raise PermissionError(f"{device}{state}。请在「系统设置 → 隐私与安全性 → {device}」允许 AI映像，重开后再测。")


def privacy_settings(kind):
    if sys.platform == "darwin":
        url = "x-apple.systempreferences:com.apple.preference.security?Privacy_" + (
            "Camera" if kind == CAMERA else "Microphone")
    else:
        url = "ms-settings:privacy-" + ("webcam" if kind == CAMERA else "microphone")
    return QDesktopServices.openUrl(QUrl(url))


def probe_camera(spec):
    if spec is None:
        raise RuntimeError("未选实体摄像头。请连接后刷新设备。")
    cap = video.open_camera(spec)
    count = 0
    try:
        end = time.monotonic() + 3
        while count < 12 and time.monotonic() < end:
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                count += 1
            del frame
    finally:
        cap.release()
    if not count:
        raise RuntimeError("摄像头没有返回画面。请关闭占用它的应用并检查权限。")
    return count


def probe_mic_mac():
    import AVFoundation as av
    from .sound import virtual_audio
    mic = av.AVCaptureDevice.defaultDeviceWithMediaType_(av.AVMediaTypeAudio)
    if mic is None or virtual_audio(mic.localizedName()):
        raise RuntimeError("请在系统声音设置中将默认输入改为实体麦克风。")
    engine = av.AVAudioEngine.alloc().init()
    node = engine.inputNode()
    fmt = node.outputFormatForBus_(0)
    if not fmt.channelCount() or fmt.sampleRate() <= 0:
        raise RuntimeError("麦克风暂不可用。请检查授权及系统默认输入。")
    ready = threading.Event()
    peak = 0.0
    frames = 0
    errors = []

    def consume(buffer, when):
        nonlocal peak, frames
        try:
            n = buffer.frameLength()
            if n:
                data = buffer.floatChannelData()[0]
                peak = max(peak, max(map(abs, data[:n])))
                frames += n
                if frames >= fmt.sampleRate() * 1.5:
                    ready.set()
        except Exception as exc:
            errors.append(str(exc))
            ready.set()

    node.installTapOnBus_bufferSize_format_block_(0, 2048, fmt, consume)
    try:
        ok, error = engine.startAndReturnError_(None)
        if not ok:
            raise RuntimeError("麦克风无法启动。" + str(error))
        ready.wait(4)
    finally:
        engine.stop()
        node.removeTapOnBus_(0)
    if errors:
        raise RuntimeError("无法读取麦克风电平。" + errors[0])
    return frames, peak


def probe_microphone():
    if sys.platform == "darwin":
        return probe_mic_mac()
    from .win_meter import probe_microphone as win_probe
    return win_probe()


class Probe(QThread):
    result = Signal(bool, str)

    def __init__(self, kind, spec):
        super().__init__()
        self.kind, self.spec = kind, spec

    def run(self):
        try:
            if self.kind == CAMERA:
                n = probe_camera(self.spec)
                self.result.emit(True, f"收到 {n} 帧画面，摄像头已释放")
            else:
                n, peak = probe_microphone()
                if not n or not math.isfinite(peak) or peak <= 0:
                    raise RuntimeError("没有检测到声音。请检查静音和默认输入，说话后重试。")
                self.result.emit(True, f"收到 {n} 个采样，峰值 {20*math.log10(peak):.1f} dBFS，已停止采集")
        except Exception as exc:
            self.result.emit(False, str(exc))


class InputChecks(QDialog):
    """No camera, microphone or model is opened on ordinary panel entry."""
    def __init__(self, parent, spec, *, recheck_camera=None):
        super().__init__(parent)
        self.spec = spec
        self.recheck_camera = recheck_camera
        self.job = None
        self.results = {}
        self.fields = {}
        self.actions = {}
        self.setWindowTitle("AI映像 · 设备实测")
        self.setFixedWidth(530)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 23, 24, 24)
        layout.setSpacing(14)
        layout.addWidget(label("测试摄像头和麦克风", "main"))
        layout.addWidget(label("只检查画面帧数和声音电平，不录像、不录音，不发送到微信。无需照片、音色或虚拟设备。", "dim", True))
        for kind in (CAMERA, MIC):
            row = QHBoxLayout()
            row.addWidget(label(kind if kind == CAMERA else "系统默认麦克风", "title"))
            row.addStretch()
            row.addWidget(button("系统权限", lambda _, k=kind: privacy_settings(k), "link", 32))
            self.actions[kind] = action = button("测试" + kind, lambda _, k=kind: self.start(k), "regular", 36)
            row.addWidget(action)
            layout.addLayout(row)
            self.fields[kind] = field = label("", "key", True)
            field.setMinimumHeight(41)
            field.setAccessibleName(kind + "测试结果")
            layout.addWidget(field)
        self.done_button = button("完成", self.accept, "primary")
        layout.addWidget(self.done_button)
        self.reset()

    def reset(self):
        for kind, field in self.fields.items():
            try:
                state = authorization(kind)
            except Exception as exc:
                state = str(exc)
            if kind == CAMERA and self.spec is None:
                state = "未选实体摄像头，请回到主窗口刷新并选择"
            field.setText(state + "  ·  未测试")

    def start(self, kind):
        if self.job:
            return
        for action in (*self.actions.values(), self.done_button):
            action.setEnabled(False)
        self.fields[kind].setText("正在请求权限…")
        spec = self.spec
        try:
            if kind == CAMERA and spec is None:
                raise RuntimeError("请在主窗口选择实体摄像头，再点测试。")
            request_access(kind)
            if kind == CAMERA and self.recheck_camera:
                spec = self.recheck_camera()
                if spec is None:
                    raise RuntimeError("摄像头已变化，请回到主窗口确认设备后重试。")
        except Exception as exc:
            self.report(kind, False, str(exc))
            self.complete()
            return
        self.fields[kind].setText("正在读取摄像头…" if kind == CAMERA else "请说一句话，正在检测麦克风电平…")
        self.job = Probe(kind, spec)
        self.job.result.connect(self.receive)
        self.job.finished.connect(self.complete)
        self.job.start()

    def receive(self, ok, text):
        self.report(self.job.kind, ok, text)

    def report(self, kind, ok, text):
        self.results[kind] = (ok, text)
        self.fields[kind].setText(("通过 · " if ok else "未通过 · ") + text)
        self.actions[kind].setText("重新测试")
        self.fields[kind].setStyleSheet("color:" + ("#7ae7c9" if ok else "#ffcd90"))

    def complete(self):
        if self.job:
            self.job.deleteLater()
            self.job = None
        for action in (*self.actions.values(), self.done_button):
            action.setEnabled(True)

    def reject(self):
        if not self.job:
            super().reject()


def check_inputs(app):
    """Explicit, visible CLI smoke test for the installed application identity."""
    choices = video.cameras()
    dialog = InputChecks(None, choices[0][1] if len(choices) == 1 else None)
    dialog.setWindowTitle("AI映像 · 正在测试本机摄像头和麦克风")
    queue = [CAMERA, MIC]

    def advance():
        if not dialog.isVisible() or dialog.job or not dialog.done_button.isEnabled():
            return
        if queue:
            dialog.start(queue.pop(0))
        else:
            timer.stop()
            dialog.accept()

    timer = QTimer(dialog)
    timer.timeout.connect(advance)
    timer.start(350)
    dialog.exec()
    timer.stop()
    for kind, (ok, message) in dialog.results.items():
        print(kind, ok, message, flush=True)
    return 0 if len(dialog.results) == 2 and all(ok for ok, _ in dialog.results.values()) else 1
