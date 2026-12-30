"""Local preview quality, without opening devices or reading real preferences."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QSettings, QSize
from PySide6.QtWidgets import QApplication

from studio.visuals import STYLE, Screen
from studio.window import Studio, quality_index

app = QApplication.instance() or QApplication([])
app.setStyleSheet(STYLE)


class PreviewTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.prefs = QSettings(str(self.root / "settings.ini"), QSettings.IniFormat)

    def window(self):
        window = Studio(self.root, prefs=self.prefs, discover=lambda: [])
        self.addCleanup(window.close)
        return window

    def test_migrate_default_without_overriding_existing_choices(self):
        self.assertEqual(quality_index(self.prefs), 2)
        for legacy, expected in ((0, 2), ("1", 1), (2, 2), ("bad", 2), (-1, 2)):
            self.prefs.setValue("quality", legacy)
            self.assertEqual(quality_index(self.prefs), expected)

    def test_explicit_low_resolution_survives_next_launch(self):
        self.prefs.setValue("quality", 0)
        first = self.window()
        self.assertEqual(first.quality.currentData(), (1280, 720))
        self.assertFalse(self.prefs.contains("quality_choice"))
        first.quality.setCurrentIndex(0)
        first.quality.activated.emit(0)
        first.close()
        self.assertEqual(self.window().quality.currentData(), (640, 480))

    def test_stats_use_actual_input_and_fit_small_window(self):
        w = self.window()
        w.resize(944, 660)
        w.advanced.click()
        w.show()
        msg = "已遮挡 · 未识别到单人脸，请确保只有一人处于画面中央"
        w.vstatus.setText(msg)
        w.video = SimpleNamespace(size=(1280, 720), capture_size=(640, 480), last=None)
        try:
            w.show_stats(16.34, 59.0)
            app.processEvents()
            self.assertIn("采集 640×480", w.metrics.text())
            self.assertIn("输出 1280×720", w.metrics.text())
            self.assertIn("16.3 FPS", w.metrics.text())
            self.assertIn("59", w.metrics.toolTip())
            self.assertEqual(w.vstatus.toolTip(), msg)
            self.assertLessEqual(w.metrics.sizeHint().width(), w.metrics.width())
            self.assertTrue(w.options.rect().contains(w.quality.geometry()))
            self.assertLess(w.pick.geometry().bottom(), w.photo_tip.y())
            w.show_stats(16.34, 59., 12.7, None)
            app.processEvents()
            self.assertIn("预览 12.7 FPS", w.metrics.text())
            self.assertIn("16.3", w.metrics.toolTip())
            self.assertLessEqual(w.metrics.sizeHint().width(), w.metrics.width())
            w.show_stats(16.34, 59., 12.7, 0.)
            app.processEvents()
            self.assertIn("OBS 0.0 FPS", w.metrics.text())
            self.assertLessEqual(w.metrics.sizeHint().width(), w.metrics.width())
            for fragment in ("12.7", "重复帧", "遮挡卡", "微信"):
                self.assertIn(fragment, w.metrics.toolTip())
            w.video.capture_size = None
            w.show_stats()
            self.assertNotIn("采集", w.metrics.text())
        finally:
            w.video = None

    def test_native_pixel_detail_preserved_after_resizing(self):
        screen = Screen()
        self.addCleanup(screen.close)
        screen.resize(536, 320)
        screen.show()
        scale = screen.devicePixelRatioF()
        width, height = round(536 * scale), round(320 * scale)
        frame = np.zeros((height, width, 3), np.uint8)
        frame[:, ::2, 2] = 255
        screen.show_frame(frame)
        screen.resize(420, 260)
        screen.grab()
        screen.resize(536, 320)
        raster = screen.grab().toImage()
        self.assertEqual(screen.frame.size(), QSize(width, height))
        self.assertGreater(raster.pixelColor(240, 180).red(), 250)
        self.assertLess(raster.pixelColor(241, 180).red(), 5)
        screen.show_frame(None)
        self.assertIsNone(screen.source)
        self.assertTrue(screen.frame.isNull())
