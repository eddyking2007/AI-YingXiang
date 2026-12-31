"""On-device verification. Only synthetic test frames, no microphone or webcam."""

from pathlib import Path
import numpy as np
from studio.swap import SwapEngine
from studio.models import FILES, installed_cache, verify
from studio.video import FrameGuard, fit, marked
import cv2
import time


def _portrait(v):
    """Two reproducible synthetic portraits to exercise the actual ONNX pipeline."""
    img = np.full((480, 640, 3), (140, 180, 220), np.uint8)

    def oval(x, y, rx, ry, color, tilt=0):
        cv2.ellipse(img, (x, y), (rx, ry), tilt, 0, 360, color, -1, cv2.LINE_AA)

    skin = (150 - 20 * v, 180, 225 + 15 * v)
    oval(320, 465, 160, 82, (60, 36, 45))
    oval(320, 363, 48, 75, skin)
    oval(320, 203, 123, 150, (75, 50, 37))
    for x in (206, 434):
        oval(x, 243, 19, 30, skin)
    oval(320, 235, 112, 137, skin)
    oval(353, 105, 90, 37, (75, 50, 37), 20)
    oval(260, 113, 75, 32, (75, 50, 37), -30)
    for x in (275 + 4 * v, 365 - 4 * v):
        oval(x, 189, 30, 6, (62, 50, 32), 5)
        oval(x, 212, 23, 10, (234, 236, 238))
        oval(x, 212, 10, 10, (66, 72, 75))
        oval(x, 212, 6, 6, (13, 15, 17))
        oval(x - 4, 209, 2, 2, (255, 255, 255))
        oval(x, 231, 18, 2, (144, 168, 212))
        oval(x, 263, 29, 6, (135, 150, 228))
    cv2.line(img, (320, 222), (313, 260), (138, 163, 201), 3)
    oval(320, 260, 15, 5, (117, 142, 189))
    oval(320, 256, 12, 6, skin)
    oval(320, 298, 39, 9 + v * 4, (78, 78, 172))
    oval(320, 296, 35, 3 + v * 2, (47, 58, 82))
    return cv2.GaussianBlur(img, (5, 5), 1.1)


def check_setup(app):
    """Exercise the packaged first-run form without accepting terms or downloading."""
    from tempfile import TemporaryDirectory
    from PySide6.QtCore import QSettings
    from studio.setup import Setup, VOICE_KEY
    from studio.models import TERMS_KEY
    from studio.window import Studio

    with TemporaryDirectory() as tmp:
        prefs = QSettings(str(Path(tmp) / "preview.ini"), QSettings.IniFormat)
        window = Studio(Path(tmp), prefs=prefs, discover=lambda: [])
        wizard = Setup(window)
        wizard.show()
        try:
            while wizard.job:
                app.processEvents()
                time.sleep(0.01)
            app.processEvents()
            if (not wizard.try_face.isVisible() or not wizard.terms.isVisible()
                    or not wizard.try_face.text().startswith("同意换脸条款")
                    or prefs.contains(TERMS_KEY) or prefs.contains(VOICE_KEY)
                    or window.video or window.sound.activated):
                raise RuntimeError("首次预览入口检查失败")
            print("Local preview shortcut ready", flush=True)
        finally:
            wizard.reject()
            window.close()


def _check_movement(engine, example):
    """Check real model output across motion, a gap and two distinct return frames."""
    h, w = example.shape[:2]
    guard = FrameGuard(object())
    last = None
    for i, offset in enumerate((-48, 0, 48, None, -32, -16)):
        if offset is None:
            image = np.zeros_like(example)
        else:
            motion = cv2.getRotationMatrix2D((w / 2, h / 2), offset / 12, 1)
            motion[0, 2] += offset
            image = cv2.warpAffine(example, motion, (w, h), borderMode=cv2.BORDER_REPLICATE)
        frame = engine.process(image)
        if offset is None:
            if frame is not None:
                raise RuntimeError("空帧遮挡失败")
        else:
            if frame is None or np.array_equal(frame, image):
                raise RuntimeError(f"移动测试第 {i + 1} 帧未成功替换。{engine.status}")
            if last is not None and np.array_equal(frame, last):
                raise RuntimeError("移动测试输出了重复画面")
            last = frame.copy()
        # Half a second outside the frame exceeds the brief hold interval.
        clock = i * .08 + (.5 if i >= 3 else 0.)
        result = marked(frame, (w, h)) if frame is not None else None
        shown, _ = guard.select(result, engine.tracking_miss, engine.status, clock, "test")
        if shown is not (guard.waiting if i in (3, 4) else result):
            raise RuntimeError("离场遮挡或重新入镜确认失败")


def check(root: Path, *, provider="auto"):
    models = root / "runtime" / "models"
    shared = installed_cache(models)
    if shared is None and not all(verify(models / Path(key).name, *info) for key, info in FILES.items()):
        raise RuntimeError("未找到完整的已校验模型。请先在界面中确认条款并准备模型。")
    engine = SwapEngine(shared or models, provider=provider, enhance=True)
    engine.set_source(_portrait(1))
    example = fit(_portrait(0), (1280, 720))
    for i in range(9):
        if i == 1:
            now = time.monotonic()
        frame = engine.process(example)
        if frame is None or np.array_equal(frame, example):
            raise RuntimeError(engine.status)
        marked(frame, (1280, 720))
    fps = 8 / (time.monotonic() - now)
    _check_movement(engine, example)
    print("Motion, cover and re-entry passed", flush=True)
    print(
        "Video self-check passed, provider",
        engine.provider,
        "super-resolution", engine.enhancing,
        "profile-check", engine._profile is not None,
        "face-mesh", getattr(engine, "_mesh", None) is not None,
        "1280x720 synthetic frames per second",
        round(fps, 1),
        flush=True,
    )
