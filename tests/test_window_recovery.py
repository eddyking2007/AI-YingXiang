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
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox, QPushButton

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

    def choose_quality(self, index):
        self.w.quality.setCurrentIndex(index)
        self.w.quality.activated.emit(index)

    def test_switch_quality_restarts_only_the_local_preview(self):
        self.preview()
        self.w.advanced.click()
        self.assertTrue(self.w.quality.isVisible())
        for count, index, size in ((2, 1, (960, 540)), (3, 0, (640, 480))):
            self.assertTrue(self.w.quality.isEnabled())
            previous = self.w.video
            QTest.keyClick(self.w.quality, Qt.Key_Down if index else Qt.Key_Up)
            self.assertTrue(previous.cancel.is_set())
            self.assertIsNone(self.w.preview.source)
            self.assertFalse(self.w.send.isEnabled())
            self.assertFalse(self.w.quality.isEnabled())
            until(lambda: self.w.preview.source is not None)
            self.assertEqual(self.sessions.call_count, count)
            self.assertEqual(self.w.video.size, size)
            self.assertEqual(self.w.video.source, "synthetic.png")
            self.assertEqual(self.w.video.spec, (0, 0))
            self.assertFalse(self.w.video.sharing.is_set())
            self.assertEqual(self.devices.sent, 0)
            self.assertEqual(self.prefs.value("quality_choice"), index)
            self.choose_quality(index)
            self.assertFalse(self.w.video.cancel.is_set())

    def test_switch_cancel_does_not_reopen_camera(self):
        self.preview()
        self.choose_quality(1)
        self.w.play.click()
        until(lambda: self.w.video is None)
        self.assertEqual(self.sessions.call_count, 1)
        self.assertTrue(self.w.quality.isEnabled())

    def test_close_during_switch_does_not_reopen_camera(self):
        self.preview()
        self.choose_quality(1)
        self.w.close()
        until(lambda: not self.w.isVisible())
        self.assertEqual(self.sessions.call_count, 1)

    def test_switch_refuses_changed_source_before_reopening(self):
        self.preview()
        self.choose_quality(1)
        self.w.photo = "another.png"
        until(lambda: self.w.video is None)
        self.assertEqual(self.sessions.call_count, 1)
        self.assertIn("已变化", self.w.message.text())

    def test_switch_never_opens_real_device_from_test_card(self):
        self.w.try_card()
        until(lambda: self.w.preview.source is not None)
        self.assertFalse(self.w.quality.isEnabled())
        self.choose_quality(1)
        self.assertFalse(self.w.video.cancel.is_set())
        self.w.play.click()
        until(lambda: self.w.video is None)
        self.assertEqual(self.sessions.call_count, 1)
        self.assertEqual(self.w.camera.currentData(), (0, 0))
        self.assertEqual(self.prefs.value("quality_choice"), 0)

    def test_switch_locked_during_output_and_unlocked_on_return_to_preview(self):
        self.w.select_mode(FACE)
        self.preview()
        self.w.send.click()
        self.assertFalse(self.w.quality.isEnabled())
        self.choose_quality(1)
        until(lambda: self.w.shared)
        self.assertFalse(self.w.quality.isEnabled())
        self.w.send.click()
        self.assertFalse(self.w.quality.isEnabled())
        until(lambda: not self.w.shared)
        self.assertTrue(self.w.quality.isEnabled())
        self.assertEqual(self.sessions.call_count, 1)
        self.assertEqual(self.w.quality.currentIndex(), 0)

    def test_switch_waits_for_actual_camera_release(self):
        self.preview()
        released = Event()
        try:
            self.devices.release = lambda: released.wait(4)
            self.choose_quality(1)
            until(lambda: self.w.video is None)
            self.assertIn("仍在退出", self.w.message.text())
            self.assertEqual(self.sessions.call_count, 1)
        finally:
            released.set()

    def voice_engine(self, start_state="running"):
        voice = self.w.sound.worker.engine = Mock()
        voice.prepare.return_value = {}
        voice.status.return_value = dict(
            ready=True, state="stopped", models_rev=0, error="", level_db=-100, proc_ms=0, message=""
        )
        voice.inventory.return_value = dict(
            inputs=[dict(id="mic", name="Mic", default=True)],
            outputs=[dict(id="sink", name=LINE, default=False)],
            models=[dict(id="tone", name="Tone")], samples=[],
        )
        voice.start.side_effect = lambda *_: voice.status.return_value.update(state=start_state)
        voice.stop.side_effect = lambda: voice.status.return_value.update(state="stopped")
        self.w.local_voice = True
        return voice

    def select_headphones(self):
        voice = self.voice_engine()
        voice.inventory.return_value["outputs"].append(dict(id="phones", name="Headphones"))
        self.prefs.setValue("outputs", "sink")
        self.w.tabs[1].click()
        until(lambda: self.w.sound.ready and not self.w.sound.pending)
        sink = self.w.sound.sink
        sink.setCurrentIndex(sink.findData("phones"))
        self.assertEqual(self.w.send.text(), "戴耳机试听")
        return voice

    def test_setup_from_preview_waits_for_session_exit(self):
        self.preview()
        self.assertTrue(self.w.setup_btn.isEnabled())
        self.assertIn("结束本机预览", self.w.setup_btn.toolTip())
        self.devices.block = True
        until(self.devices.blocked.is_set)
        with patch.object(self.w, "setup_components") as setup:
            self.w.setup_btn.click()
            self.assertTrue(self.w.video.cancel.is_set())
            self.assertFalse(self.w.setup_btn.isEnabled())
            self.assertIn("正在结束本机预览", self.w.message.text())
            setup.assert_not_called()
            self.devices.restore.set()
            until(lambda: setup.called)
            setup.assert_called_once()
        self.assertIsNone(self.w.video)
        self.assertEqual(self.w.photo, "synthetic.png")

    def test_guide_setup_uses_the_same_stop_then_open_flow(self):
        self.preview()

        def click_setup(dialog):
            options = [b for b in dialog.findChildren(QPushButton) if "去安装" in b.text()]
            self.assertEqual(len(options), 1)
            self.assertIn("结束预览", options[0].text())
            options[0].click()
            return QDialog.Accepted

        with patch.object(QDialog, "exec", click_setup), patch.object(self.w, "setup_components") as setup:
            self.w.guide()
            until(lambda: setup.called)
            setup.assert_called_once()
        self.assertIsNone(self.w.video)

    def test_connecting_and_sharing_block_setup_including_the_guide(self):
        self.w.modes.button(FACE).click()
        self.preview()
        self.w.send.click()
        self.assertFalse(self.w.setup_btn.isEnabled())
        until(lambda: self.w.shared)
        self.assertFalse(self.w.setup_btn.isEnabled())

        def check_guide(dialog):
            self.assertFalse(any("去安装" in b.text() for b in dialog.findChildren(QPushButton)))
            return QDialog.Accepted

        with patch.object(QDialog, "exec", check_guide), patch.object(self.w, "setup_components") as setup:
            self.w.guide()
            self.w.repair()
            setup.assert_not_called()
        self.assertTrue(self.w.video.sharing.is_set())
        self.w.send.click()
        until(lambda: not self.w.shared and self.w.setup_btn.isEnabled())

    def test_local_audition_in_combined_mode_needs_no_photo_camera_or_card(self):
        self.w.photo = ""
        self.w.camera.setCurrentIndex(self.w.camera.count() - 1)
        voice = self.select_headphones()
        self.w.tabs[0].click()
        self.assertEqual(self.w.send.text(), "输出测试卡")
        self.w.tabs[1].click()
        # No virtual audio driver is required for a local headphone check.
        voice.inventory.return_value["outputs"] = [dict(id="phones", name="Headphones")]
        self.w.reload_btn.click()
        until(lambda: not self.w.refreshing_audio)
        self.assertIn("本机试听设备已就绪", self.w.message.text())
        with patch("studio.sound.QMessageBox.question", return_value=QMessageBox.Yes) as confirm:
            self.w.send.click()
            until(lambda: self.w.sound.state == "running" and not self.w.sound.pending)
            confirm.assert_called_once()
        voice.start.assert_called_once_with("tone", "mic", "phones", 0)
        self.assertEqual(self.prefs.value("outputs"), "sink")
        self.assertEqual(self.w.mode, BOTH)
        self.assertFalse(self.w.setup_btn.isEnabled())
        self.assertEqual(self.w.send.text(), "停止试听")
        self.w.send.click()
        until(lambda: self.w.sound.state == "stopped" and not self.w.sound.pending)
        self.assertEqual(self.w.send.text(), "戴耳机试听")
        self.assertIn("试听已停止", self.w.message.text())
        self.assertTrue(self.w.setup_btn.isEnabled())
        voice.stop.assert_called_once()
        self.sessions.assert_not_called()

    def test_audio_refresh_prevents_setup_from_interrupting_preview(self):
        self.preview()
        voice = self.select_headphones()
        self.assertTrue(self.w.setup_btn.isEnabled())
        inventory = voice.inventory.return_value
        voice.inventory.side_effect = lambda: self.release_voice.wait(4) and inventory
        try:
            self.w.sound.refresh.click()
            self.assertTrue(self.w.sound.pending)
            self.assertFalse(self.w.setup_btn.isEnabled())
            self.w.setup_btn.click()
            self.assertFalse(self.w.video.cancel.is_set())
        finally:
            self.release_voice.set()
        until(lambda: self.w.setup_btn.isEnabled())
        self.assertTrue(self.w.video.isRunning())

    def test_audition_decline_or_device_change_during_confirmation_never_starts_media(self):
        voice = self.select_headphones()
        sink = self.w.sound.sink
        with patch("studio.sound.QMessageBox.question", return_value=QMessageBox.No) as confirm:
            self.w.send.click()
            until(lambda: confirm.called and not self.w.waiting_voice)
        self.assertIn("未开始试听", self.w.message.text())

        def change_output(*_):
            sink.setCurrentIndex(sink.findData("sink"))
            return QMessageBox.Yes

        with patch("studio.sound.QMessageBox.question", side_effect=change_output) as confirm:
            self.w.send.click()
            until(lambda: confirm.called and not self.w.waiting_voice)
        self.assertIn("设备已变化", self.w.message.text())
        self.assertEqual(self.w.send.text(), "开启换脸和变声")
        voice.start.assert_not_called()
        self.sessions.assert_not_called()

    def test_audition_device_change_during_preflight_cannot_start_call(self):
        voice = self.select_headphones()
        voice.prepare.side_effect = lambda: self.release_voice.wait(4) and {}
        with patch("studio.sound.QMessageBox.question") as confirm:
            self.w.send.click()
            self.assertTrue(self.w.waiting_voice)
            self.assertFalse(self.w.setup_btn.isEnabled())
            self.w.tabs[0].click()
            sink = self.w.sound.sink
            sink.setCurrentIndex(sink.findData("sink"))
            self.release_voice.set()
            until(lambda: not self.w.waiting_voice)
            confirm.assert_not_called()
        self.assertIn("设备已变化", self.w.message.text())
        voice.start.assert_not_called()
        self.sessions.assert_not_called()

    def test_headphone_audition_leaves_local_preview_intact(self):
        self.preview()
        session = self.w.video
        voice = self.select_headphones()
        with patch("studio.sound.QMessageBox.question", return_value=QMessageBox.Yes):
            self.w.send.click()
            until(lambda: self.w.sound.state == "running" and not self.w.sound.pending)
        self.w.send.click()
        until(lambda: self.w.sound.state == "stopped" and not self.w.sound.pending)
        voice.stop.assert_called_once()
        self.assertIs(self.w.video, session)
        self.assertTrue(session.isRunning())
        self.assertFalse(self.w.joined or session.sharing.is_set())
        self.assertEqual(self.devices.sent, 0)
        self.assertTrue(self.w.setup_btn.isEnabled())

    def test_camera_failure_during_voice_preflight_never_reopens_camera(self):
        self.enterContext(patch("studio.video._CAMERA_TIMEOUT", 0.25))
        voice = self.voice_engine()
        voice.prepare.side_effect = lambda: self.release_voice.wait(4) and {}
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

    def stop_during_blocked_output(self, method):
        voice = self.voice_engine()
        self.preview()
        self.w.send.click()
        until(lambda: self.w.joined and not self.w.video.hold.is_set() and not self.w.sound.pending)
        self.assertEqual(self.w.send.text(), "仅保留预览")
        entered, release = Event(), Event()
        original = getattr(self.devices, method)

        def block(*args):
            entered.set()
            release.wait(5)
            original(*args)

        setattr(self.devices, method, block)
        try:
            if method == "send":
                until(entered.is_set)
            self.w.send.click()
            until(entered.is_set)
            until(lambda: self.w.sound.state == "stopped" and not self.w.sound.pending)
            voice.stop.assert_called_once()
            self.assertFalse(self.w.joined)
            self.assertFalse(self.w.video.sharing.is_set())
            self.assertFalse(self.devices.closed.is_set())
            self.assertFalse(self.w.send.isEnabled())
            self.assertEqual(self.w.send.text(), "正在停止…")
        finally:
            release.set()
        until(lambda: not self.w.shared and self.w.send.isEnabled())
        self.assertTrue(self.devices.closed.is_set())
        self.assertTrue(self.w.video.isRunning())
        self.assertTrue(self.w.ticker.isActive())
        voice.stop.assert_called_once()

    def test_preview_only_stops_linked_voice_during_blocked_send(self):
        self.stop_during_blocked_output("send")

    def test_preview_only_stops_linked_voice_during_blocked_close(self):
        self.stop_during_blocked_output("close")

    def test_stalled_send_masks_local_preview_and_updates_status_before_recovery(self):
        self.w.select_mode(FACE)
        self.preview()
        entered, release = Event(), Event()
        writes = []

        def send(frame):
            writes.append(int(frame[-1, -1, 0]))
            if writes[-1] == 110 and not entered.is_set():
                entered.set()
                release.wait(4)

        self.devices.send = send
        try:
            self.w.send.click()
            until(entered.is_set)
            until(lambda: self.w.preview.source is self.w.video.waiting
                  and "输出停顿" in self.w.vstatus.text(), timeout=1)
            self.assertEqual(writes[-1], 110)
            self.assertTrue(self.w.shared)
        finally:
            release.set()
        until(lambda: self.w.preview.source[-1, -1, 0] == 110
              and self.w.vstatus.text() == "正在换脸" and writes.count(110) >= 2)
        self.assertEqual(writes[writes.index(110) + 1], 34)
        self.assertEqual(self.sessions.call_count, 1)
        self.assertFalse(self.devices.closed.is_set())

    def test_stopping_video_preserves_independent_voice_until_stop_all(self):
        voice = self.voice_engine()
        self.preview()
        sound = self.w.sound
        sound.activate()
        until(sound.run_btn.isEnabled)
        sound.toggle()
        until(lambda: sound.state == "running" and not sound.pending)
        self.w.send.click()
        until(lambda: self.w.joined and not self.w.video.hold.is_set())
        self.assertEqual(self.w.send.text(), "停止画面输出")
        self.w.send.click()
        until(lambda: not self.w.shared and self.w.send.isEnabled())
        self.assertIn("变声仍在运行", self.w.message.text())
        self.w.play.click()
        until(lambda: not self.w.video)
        self.assertFalse(self.w.joined)
        self.assertEqual(sound.state, "running")
        voice.start.assert_called_once()
        voice.stop.assert_not_called()
        self.w.halt.click()
        until(lambda: sound.state == "stopped" and not sound.pending)
        voice.stop.assert_called_once()

    def test_connecting_video_does_not_toggle_a_loading_independent_voice(self):
        voice = self.voice_engine("loading")
        self.preview()
        sound = self.w.sound
        sound.activate()
        until(sound.run_btn.isEnabled)
        sound.toggle()
        until(lambda: sound.state == "loading" and not sound.pending)
        self.w.send.click()
        until(lambda: self.w.joined)
        self.assertTrue(self.w.video.hold.is_set())
        self.assertFalse(sound.pending)
        voice.status.return_value.update(state="running")
        until(lambda: not self.w.video.hold.is_set())
        self.w.send.click()
        until(lambda: not self.w.shared)
        voice.start.assert_called_once()
        voice.stop.assert_not_called()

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

    def test_new_preview_and_rejection_wake_the_window_without_the_timer(self):
        # Isolate the queued wake-up from the independent stall watchdog.
        self.w.ticker.setInterval(60_000)
        self.preview()
        self.devices.process = lambda _: None
        until(lambda: self.w.preview.source is self.w.video.waiting)
        self.devices.process = lambda frame: frame + 120
        until(lambda: self.w.preview.source[-1, -1, 0] == 130)

    def test_queued_preview_wakes_once_and_samples_the_latest_protected_state(self):
        session = VideoSession(self.root, "", None, (192, 108))
        self.w.video = session
        self.w.ticker.start(60_000)
        session.preview_ready.connect(self.w.preview_ready, Qt.QueuedConnection)
        wakes = []
        session.preview_ready.connect(lambda: wakes.append(True))
        try:
            for value in range(50):
                session._publish_preview(np.full_like(session.waiting, value))
            session._publish_preview(session.waiting)
            self.assertEqual(len(wakes), 1)
            self.assertIsNone(self.w.preview.source)
            app.processEvents()
            self.assertIs(self.w.preview.source, session.waiting)
            session._publish_preview(session.waiting)
            self.assertEqual(len(wakes), 1)
            session._publish_preview(np.full_like(session.waiting, 71), time.monotonic() - 1)
            app.processEvents()
            self.assertIs(self.w.preview.source, session.waiting)
            self.assertIn("停顿", self.w.vstatus.text())
            fresh = np.full_like(session.waiting, 83)
            session._publish_preview(fresh)
            app.processEvents()
            self.assertIs(self.w.preview.source, fresh)
            self.assertEqual(len(wakes), 3)
            session._publish_preview(session.waiting)
            self.w.clear_preview()
            app.processEvents()
            self.assertIsNone(self.w.preview.source)
        finally:
            self.w.clear_preview()
            self.w.video = None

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
