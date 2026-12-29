"""Exercise the real Qt preview with isolated preferences and synthetic devices."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
from unittest import TestCase
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QSettings, Qt, QThread
from PySide6.QtWidgets import QApplication

from studio.models import TERMS_KEY
from studio.modes import BOTH, FACE, MODE_KEY
from studio.video import VideoSession
from studio.window import LINE, Studio


app = QApplication.instance() or QApplication([])


def until(test, timeout=3):
    end = time.monotonic() + timeout
    while not test():
        app.processEvents()
        if time.monotonic() > end:
            raise AssertionError("Timed out waiting for Qt video events")
        time.sleep(0.003)


class Devices:
    provider = "CPU"

    def __init__(self):
        self.raw = np.full((144, 192, 3), 10, np.uint8)
        self.sequence = 0
        self.frozen = False
        self.connected = True
        self.block = False
        self.blocked, self.restore = Event(), Event()
        self.fail_output = False
        self.closed, self.sent = Event(), 0

    def read(self):
        time.sleep(0.01)
        if not self.frozen:
            self.sequence = self.sequence % 255 + 1
            self.raw[1, 1, 1] = self.sequence
        return (True, self.raw) if self.connected else (False, None)

    def release(self):
        pass

    def set_source(self, _):
        pass

    def process(self, frame):
        if self.block:
            self.blocked.set()
            self.restore.wait(4)
        return frame + 100

    def send(self, _):
        self.sent += 1
        if self.fail_output and self.sent > 1:
            raise RuntimeError("设备已中断")

    def close(self):
        self.closed.set()


class WindowRecoveryTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.prefs = QSettings(str(self.root / "settings.ini"), QSettings.IniFormat)
        self.prefs.setValue(MODE_KEY, BOTH)
        self.prefs.setValue(TERMS_KEY, True)
        self.prefs.setValue("quality_choice", 0)
        self.enterContext(patch("studio.window.request_access"))
        self.enterContext(patch("studio.video.read_image", return_value=None))
        self.devices = Devices()
        self.release_voice = Event()

        def factory(*args):
            return VideoSession(
                *args, camera_factory=lambda _: self.devices,
                virtual_factory=lambda _: self.devices,
                engine_factory=lambda: self.devices,
            )

        self.sessions = self.enterContext(patch("studio.window.VideoSession", side_effect=factory))
        self.w = Studio(self.root, prefs=self.prefs, discover=lambda: [("测试相机", (0, 0))])
        self.w.photo = "synthetic.png"
        self.w.show()
        app.processEvents()

    def tearDown(self):
        self.devices.restore.set()
        self.release_voice.set()
        self.w.close()
        until(lambda: not self.w.isVisible())

    def preview(self):
        self.w.play.click()
        until(lambda: self.w.preview.source is not None)
        self.assertEqual(self.w.preview.source[-1, -1, 0], 110)

    def test_camera_failure_during_voice_preflight_never_reopens_camera(self):
        self.enterContext(patch("studio.video._CAMERA_TIMEOUT", 0.25))
        voice = self.w.sound.worker.engine = Mock()
        voice.prepare.side_effect = lambda: self.release_voice.wait(4) and {}
        voice.status.return_value = dict(
            ready=True, state="stopped", models_rev=0, error="", level_db=-100, proc_ms=0, message=""
        )
        voice.inventory.return_value = dict(
            inputs=[dict(id="mic", name="Mic", default=True)],
            outputs=[dict(id="sink", name=LINE, default=False)],
            models=[dict(id="tone", name="Tone")], samples=[],
        )
        self.w.local_voice = True
        self.preview()
        self.w.send.click()
        self.assertTrue(self.w.waiting_voice)
        self.devices.connected = False
        until(lambda: not self.w.video)
        self.devices.connected = True
        self.release_voice.set()
        until(lambda: not self.w.sound.pending)
        app.processEvents()
        self.assertEqual(self.sessions.call_count, 1)
        self.assertIn("摄像头已断开", self.w.message.text())
        self.assertFalse(self.w.waiting_voice)
        self.assertFalse(self.w.voice_timeout.isActive())
        self.assertTrue(self.w.sound.isEnabled())
        self.assertTrue(self.w.play.isEnabled())
        voice.start.assert_not_called()

    def test_stale_obs_connected_signal_must_not_start_voice_after_write_failure(self):
        self.preview()
        self.devices.fail_output = True
        with patch.object(self.w, "paired_ready", return_value=True), patch.object(self.w.sound, "toggle") as toggle:
            self.w.send_video()
            # Simulate a busy GUI. By the time it consumes the connection
            # notification the OBS writer has already failed and closed.
            self.assertTrue(self.devices.closed.wait(1))
            until(lambda: self.w.fix.isVisible())
            toggle.assert_not_called()
        self.assertFalse(self.w.shared)
        self.assertFalse(self.w.joined)
        self.assertTrue(self.w.send.isEnabled())
        self.assertIn("OBS", self.w.message.text())

    def test_linked_voice_cannot_unmute_frozen_preview_then_motion_recovers(self):
        self.devices.frozen = True
        output = []
        self.devices.send = lambda frame: output.append(int(frame[-1, -1, 0]))
        self.preview()
        with patch.object(self.w, "paired_ready", return_value=True), patch.object(self.w.sound, "toggle"):
            self.w.send_video()
            until(lambda: self.w.joined and self.w.video.hold.is_set())
            self.w.voice_changed("running", -30, 10)
            self.assertFalse(self.w.video.hold.is_set())
            until(lambda: "未变化" in self.w.vstatus.text())
            self.assertIs(self.w.preview.source, self.w.video.waiting)
            self.assertTrue(output and all(code == 34 for code in output))
            self.devices.frozen = False
            until(lambda: self.w.preview.source[-1, -1, 0] == 110 and output[-1] == 110)
            self.assertEqual(self.sessions.call_count, 1)
            self.assertTrue(self.w.shared)

    def test_stopping_a_slow_render_clears_preview_before_the_worker_returns(self):
        self.preview()
        self.devices.block = True
        self.assertTrue(self.devices.blocked.wait(1))
        self.w.play.click()
        self.assertIsNone(self.w.preview.source)
        self.assertFalse(self.w.ticker.isActive())
        self.assertEqual(self.w.metrics.text(), "")
        self.w.render()
        self.assertIsNone(self.w.preview.source)
        self.devices.restore.set()
        until(lambda: not self.w.video)
        self.assertTrue(self.w.play.isEnabled())

    def test_preview_refresh_and_toggles_preserve_one_session_and_gui_thread(self):
        self.assertFalse(self.w.ticker.isActive())
        self.w.modes.button(FACE).click()
        gui_threads = []
        original = self.w.preview.show_frame

        def paint(frame):
            gui_threads.append(QThread.currentThread() == app.thread())
            original(frame)

        with patch.object(self.w.preview, "show_frame", new=paint):
            self.preview()
            self.assertEqual(self.w.ticker.timerType(), Qt.PreciseTimer)
            self.assertLessEqual(self.w.ticker.interval(), 17)
            self.w.remember.click()
            self.assertEqual(self.prefs.value("last_photo"), "synthetic.png")
            self.w.send.click()
            until(lambda: self.w.shared)
            self.w.advanced.click()
            self.devices.connected = False
            until(lambda: self.w.preview.source is self.w.video.waiting)
            self.w.resize(944, 660)
            self.w.advanced.click()
            self.w.remember.click()
            self.assertEqual(self.prefs.value("last_photo"), "")
            self.devices.connected = True
            until(lambda: self.w.preview.source[-1, -1, 0] == 110)
            self.w.send.click()
            until(lambda: not self.w.shared)
            self.assertTrue(self.w.send.isEnabled())
            self.w.play.click()
            until(lambda: not self.w.video)
        self.assertTrue(gui_threads and all(gui_threads))
        self.assertEqual(self.sessions.call_count, 1)
        self.assertFalse(self.w.ticker.isActive())
