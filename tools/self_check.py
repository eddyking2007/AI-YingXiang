"""On-device verification. Only synthetic test frames, no microphone or webcam."""

from pathlib import Path
import numpy as np
from studio.swap import SwapEngine
from studio.models import FILES, verify
from studio.video import fit, marked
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


def check(root: Path):
    models = root / "runtime" / "models"
    if not all(verify(models / Path(key).name, *info) for key, info in FILES.items()):
        raise RuntimeError("未找到完整的已校验模型。请先在界面中确认条款并准备模型。")
    engine = SwapEngine(models, enhance=True)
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
    if engine.process(np.zeros_like(example)) is not None:
        raise RuntimeError("空帧遮挡失败")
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
