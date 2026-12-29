"""Exercise desktop controls with generated frames and in-memory audio routes."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
import time

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QSettings
from studio.window import Studio, LINE
from studio.sound import call_output
from studio.models import TERMS_KEY
from studio.modes import BOTH, FACE, VOICE, MODE_KEY, mode_index
from studio.video import VideoSession, cover, marked
from studio.models import verify
from studio.visuals import STYLE

app = QApplication.instance() or QApplication([])
app.setStyleSheet(STYLE)


def until(f):
    end = time.monotonic() + 5
    while not f():
        app.processEvents()
        if time.monotonic() > end:
            raise TimeoutError("worker did not answer")
        time.sleep(0.01)
    app.processEvents()


class DesktopTests(TestCase):
    def setUp(self):
        self.enterContext(patch("studio.window.request_access"))
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.settings = QSettings(str(self.root / "prefs.ini"), QSettings.IniFormat)
        self.w = Studio(self.root, prefs=self.settings, discover=lambda: [("Cam", (1, 1))])
        self.w.show()

    def tearDown(self):
        self.w.close()
        until(lambda: not self.w.isVisible())
        self.temp.cleanup()

    def test_missing_photo_and_memory_opt_in(self):
        self.w.play.click()
        self.assertIsNone(self.w.video)
        self.assertIn("选择", self.w.message.text())
        file = self.root / "形象.png"
        cv2.imencode(".png", cover((640, 480)))[1].tofile(str(file))
        self.w.set_photo(file)
        self.assertFalse(self.settings.value("last_photo"))
        self.w.remember.setChecked(True)
        self.assertEqual(self.settings.value("last_photo"), str(file))
        self.w.clear_photo()
        self.assertFalse(self.settings.value("last_photo"))

    def test_declining_model_terms_never_opens_camera_or_starts_download(self):
        self.w.photo = "portrait.jpg"
        with patch("studio.window.QMessageBox.exec", return_value=0), patch(
            "studio.window.VideoSession"
        ) as session:
            self.w.begin(True)
            session.assert_not_called()
        self.assertIn("已取消", self.w.message.text())

    def test_camera_free_calibration_and_device_recovery(self):
        self.w.camera.setCurrentIndex(1)
        self.w.play.click()
        v = self.w.video
        until(lambda: v.last is not None)
        self.assertTrue(np.array_equal(v.last, v.waiting))
        v._virtual = Mock(side_effect=RuntimeError("Missing virtual webcam"))
        self.w.send.click()
        until(lambda: self.w.send.isEnabled())
        self.assertFalse(self.w.shared)
        self.assertIn("OBS", self.w.message.text())
        fake = Mock()
        v._virtual = lambda _: fake
        self.w.send.click()
        until(lambda: self.w.shared and fake.send.call_count >= 2)
        self.w.send.click()
        until(lambda: not self.w.shared)
        self.assertTrue(fake.close.called)
        self.assertTrue(np.array_equal(fake.send.call_args.args[0], v.waiting))
        self.w.halt.click()
        until(lambda: not self.w.video)
        self.assertFalse(self.w.play.isDown())

    def test_no_camera_leaves_only_the_card(self):
        self.w.discover = lambda: []
        self.w.refresh_camera.click()
        self.assertEqual(self.w.camera.count(), 1)
        self.assertIsNone(self.w.camera.currentData())
        self.w.test_card.click()
        until(lambda: self.w.video.last is not None)
        self.assertFalse(self.w.video.sharing.is_set())
        self.assertFalse(self.w.sound.activated)
        self.assertTrue(np.array_equal(self.w.video.last, self.w.video.waiting))

    def test_voice_route_requires_distinct_physical_input(self):
        s = self.w.sound
        s.ready = True
        data = {
            "inputs": [
                dict(id="loop", name="CABLE Output", default=True),
                dict(id="physical", name="Headset Mic", default=False),
            ],
            "outputs": [dict(id="v", name=LINE, default=False)],
            "samples": [],
            "models": [{"id": "tone", "name": "Tone"}],
        }
        s.update_list(data)
        self.assertIsNone(s.source.currentData())
        self.assertEqual(s.source.findData("loop"), -1)
        self.assertFalse(s.run_btn.isEnabled())
        s.source.setCurrentIndex(s.source.findData("physical"))
        self.assertTrue(s.run_btn.isEnabled())
        data["outputs"] = [dict(id="other", name=LINE, default=False)]
        s.update_list(data)
        self.assertIsNone(s.sink.currentData())
        self.assertFalse(s.run_btn.isEnabled())
        with patch("studio.sound.sys.platform", "win32"):
            self.assertTrue(call_output("CABLE Input (VB-Audio Virtual Cable)"))
            self.assertFalse(call_output("CABLE Output (VB-Audio Virtual Cable)"))
        with patch("studio.sound.sys.platform", "darwin"):
            self.assertTrue(call_output("BlackHole 2ch"))
            self.assertTrue(call_output("VB-Cable"))
            self.assertFalse(call_output("BlackHole 16ch"))

    def stub_camera(self):
        # A diagnostic card deliberately cannot start voice. Exercise linking
        # through the real session with a synthetic physical-camera adapter.
        file = self.root / "test.png"
        frame = cover((640, 480))
        cv2.imencode(".png", frame)[1].tofile(str(file))
        self.w.set_photo(file)
        self.settings.setValue(TERMS_KEY, True)
        cap = Mock()
        def read():
            time.sleep(.008)
            return True, frame
        cap.read.side_effect = read
        model = Mock(provider="CPU")
        model.process.return_value = frame
        sink = Mock()
        def factory(*args):
            return VideoSession(*args, camera_factory=lambda _: cap,
                                virtual_factory=lambda _: sink, engine_factory=lambda: model)
        self.enterContext(patch("studio.window.VideoSession", side_effect=factory))
        return sink

    def voice_stub(self):
        s = self.w.sound
        engine = Mock()
        engine.status.return_value = dict(
            ready=True, state="stopped", models_rev=0, error="", level_db=-100, proc_ms=0, message="ready"
        )
        engine.inventory.return_value = {
            "inputs": [dict(id="mic", name="Headset Mic", default=True)],
            "outputs": [dict(id="virtual", name=LINE, default=False)],
            "samples": [],
            "models": [{"id": "tone", "name": "Tone"}],
        }
        s.worker.engine = engine
        self.w.local_voice = True
        return engine

    def linked_engine(self):
        engine = self.voice_stub()
        s = self.w.sound
        s.activate()
        until(lambda: s.run_btn.isEnabled())
        self.assertFalse(engine.start.called)
        self.stub_camera()
        self.w.play.click()
        until(lambda: self.w.video and self.w.video.last is not None)
        return engine

    def test_restored_camera_and_voice_start_with_one_click_and_stop_together(self):
        self.w.remember.setChecked(True)
        self.stub_camera()
        self.settings.setValue(MODE_KEY, BOTH)
        self.w.close()
        self.w = Studio(self.root, prefs=self.settings, discover=lambda: [("Cam", (1, 1))])
        self.w.show()
        engine = self.voice_stub()
        engine.start.side_effect = lambda *_: engine.status.return_value.update(state="running")
        engine.stop.side_effect = lambda: engine.status.return_value.update(state="stopped")
        self.assertFalse(self.w.sound.activated)
        self.assertTrue(self.w.photo)
        self.w.send.click()
        until(lambda: self.w.joined and not self.w.video.hold.is_set())
        engine.start.assert_called_once_with("tone", "mic", "virtual", 0)
        self.w.halt.click()
        until(lambda: not self.w.video and engine.stop.called and not self.w.audio_active)
        self.assertTrue(self.w.modes.button(VOICE).isEnabled())

    def test_missing_voice_device_leaves_both_streams_off(self):
        self.stub_camera()
        engine = self.voice_stub()
        engine.inventory.return_value["outputs"] = []
        self.w.send.click()
        until(lambda: self.w.fix.isVisible())
        self.assertIn("虚拟声卡", self.w.message.text())
        self.assertFalse(self.w.video)
        engine.start.assert_not_called()
        self.assertEqual(self.w.stack.currentIndex(), 1)

    def test_voice_only_button_starts_without_camera_or_photo(self):
        self.w.modes.button(VOICE).click()
        self.assertFalse(self.w.play.isVisible())
        self.assertFalse(self.w.sound.activated)
        self.assertEqual(self.settings.value(MODE_KEY), VOICE)
        engine = self.voice_stub()
        engine.start.side_effect = lambda *_: engine.status.return_value.update(state="running")
        engine.stop.side_effect = lambda: engine.status.return_value.update(state="stopped")
        with patch("studio.window.VideoSession") as session:
            self.w.send.click()
            until(lambda: self.w.sound.state == "running")
            self.assertTrue(self.w.send.isEnabled())
            self.w.send.click()
            until(lambda: engine.stop.called and self.w.sound.state == "stopped")
            session.assert_not_called()
        self.assertFalse(self.w.photo)
        self.assertEqual(engine.start.call_count, 1)

    def test_preflight_cancellation_never_starts_late(self):
        from threading import Event
        gate = Event()
        self.stub_camera()
        engine = self.voice_stub()
        engine.prepare.side_effect = lambda: gate.wait(1)
        self.w.send.click()
        self.assertTrue(self.w.waiting_voice)
        self.w.send.click()
        gate.set()
        until(lambda: not self.w.sound.pending)
        self.assertFalse(self.w.waiting_voice)
        self.assertTrue(self.w.modes.button(FACE).isEnabled())
        self.assertFalse(self.w.video)
        engine.start.assert_not_called()

    def test_face_only_never_loads_voice(self):
        self.w.modes.button(FACE).click()
        self.stub_camera()
        self.w.send.click()
        until(lambda: self.w.shared)
        self.assertFalse(self.w.sound.activated)
        self.assertFalse(self.w.video.hold.is_set())
        self.w.halt.click()
        until(lambda: not self.w.video)

    def test_test_card_never_starts_audio_and_restores_camera(self):
        engine = self.voice_stub()
        self.w.test_card.click()
        until(lambda: self.w.video.last is not None)
        self.w.video._virtual = lambda _: Mock()
        self.w.send.click()
        until(lambda: self.w.shared)
        self.assertFalse(self.w.sound.activated)
        self.w.halt.click()
        until(lambda: not self.w.video)
        self.assertEqual(self.w.camera.currentText(), "Cam")
        engine.start.assert_not_called()

    def test_old_preferences_keep_explicit_video_only_choice(self):
        self.settings.setValue("join", False)
        self.assertEqual(mode_index(self.settings), FACE)
        self.settings.setValue(MODE_KEY, VOICE)
        self.assertEqual(mode_index(self.settings), VOICE)
        self.settings.setValue(MODE_KEY, "invalid")
        self.assertEqual(mode_index(self.settings), BOTH)

    def test_repair_after_unavailable_obs_reopens_setup_and_preserves_photo(self):
        self.stub_camera()
        self.w.modes.button(FACE).click()
        self.w.play.click()
        until(lambda: self.w.video.last is not None)
        photo = self.w.photo
        self.w.video._virtual = Mock(side_effect=RuntimeError("Not found"))
        self.w.send.click()
        until(lambda: self.w.fix.isVisible())
        with patch.object(self.w, "setup_components") as setup:
            self.w.fix.click()
            until(lambda: setup.called)
        self.assertIsNone(self.w.video)
        self.assertEqual(self.w.photo, photo)

    def test_linked_voice_starts_only_after_virtual_device_opens(self):
        engine = self.linked_engine()
        engine.start.side_effect = lambda *_: engine.status.return_value.update(state="loading")
        self.w.send.click()
        until(lambda: engine.start.called)
        engine.start.assert_called_once_with("tone", "mic", "virtual", 0)
        self.assertTrue(self.w.video.hold.is_set())
        engine.status.return_value.update(state="running")
        until(lambda: not self.w.video.hold.is_set())
        self.assertIn("双路输出中", self.w.message.text())
        self.w.play.click()
        until(lambda: engine.stop.called)

    def test_voice_start_failure_closes_linked_output(self):
        engine = self.linked_engine()
        engine.start.side_effect = RuntimeError("音色加载失败")
        self.w.send.click()
        until(lambda: engine.start.called and not self.w.shared and self.w.send.isEnabled())
        self.assertFalse(self.w.video.sharing.is_set())
        self.assertTrue(self.w.video.hold.is_set())
        self.assertFalse(self.w.joined)
        self.assertIn("变声", self.w.message.text())

    def test_voice_drop_closes_linked_output(self):
        engine = self.linked_engine()
        engine.start.side_effect = lambda *_: engine.status.return_value.update(state="running")
        self.w.send.click()
        until(lambda: self.w.joined and not self.w.video.hold.is_set())
        engine.status.return_value.update(state="error", error="语音服务中断")
        until(lambda: not self.w.shared and engine.stop.called)
        self.assertFalse(self.w.video.sharing.is_set())
        self.assertTrue(self.w.video.hold.is_set())

    def test_switch_to_sample_and_cancel(self):
        s = self.w.sound
        data = {
            "inputs": [],
            "outputs": [],
            "models": [],
            "samples": [
                {"id": "demo", "name": "Model", "bytes": 250, "progress": {"bytes": 125, "total": 250}}
            ],
        }
        s.update_list(data)
        self.assertEqual(s.select_sample()["id"], "demo")
        s.wanted_sample = "demo"
        s.update_list(data)
        self.assertIn("50%", s.download.text())
        data["models"] = [{"name": "Local", "id": "m1"}]
        data["samples"][0]["model_id"] = "m1"
        s.update_list(data)
        self.assertEqual(s.current_model(), "m1")
        self.assertIsNone(s.wanted_sample)

    def simulated_video(self, processed):
        file = self.root / "photo.png"
        cv2.imencode(".png", cover((640, 480)))[1].tofile(str(file))
        cap = Mock()

        def read():
            time.sleep(0.004)
            frame = np.full((480, 640, 3), 255, np.uint8)
            frame[1, 1, 0] = cap.read.call_count % 256
            return True, frame

        cap.read.side_effect = read
        model = Mock(provider="CPU", status="No face")
        model.process.return_value = processed
        sink = Mock()
        v = VideoSession(
            self.root,
            str(file),
            (1, 0),
            camera_factory=lambda _: cap,
            virtual_factory=lambda _: sink,
            engine_factory=lambda: model,
        )
        return v, cap, sink

    def test_waiting_for_voice_hides_valid_video_but_preserves_preview(self):
        frame = np.full((480, 640, 3), 42, np.uint8)
        v, cap, sink = self.simulated_video(frame)
        v.hold.set()
        v.sharing.set()
        v.start()
        try:
            until(lambda: sink.send.call_count > 3)
            self.assertTrue(np.array_equal(v.last, marked(frame, v.size)))
            self.assertTrue(all(np.array_equal(c.args[0], v.waiting) for c in sink.send.call_args_list))
            v.hold.clear()
            expected = marked(frame, v.size)
            until(lambda: np.array_equal(sink.send.call_args.args[0], expected))
            self.assertTrue(np.array_equal(v.last, expected))
        finally:
            v.stop()
            v.wait(3000)
        self.assertTrue(cap.release.called)
        self.assertTrue(sink.close.called)

    def test_missing_face_outputs_only_cover(self):
        v, cap, sink = self.simulated_video(None)
        v.sharing.set()
        v.start()
        try:
            until(lambda: sink.send.call_count > 3)
        finally:
            v.stop()
            v.wait(3000)
        for call in sink.send.call_args_list:
            self.assertTrue(np.array_equal(call.args[0], v.waiting))
        self.assertTrue(cap.release.called)
        self.assertTrue(sink.close.called)

    def test_fit_and_watermark_do_not_modify_input(self):
        original = np.zeros((480, 640, 3), np.uint8)
        result = marked(original, (960, 540))
        self.assertEqual(result.shape, (540, 960, 3))
        self.assertTrue(result.any())
        self.assertFalse(original.any())

    def test_download_integrity(self):
        import hashlib

        file = self.root / "stub"
        file.write_bytes(b"abc")
        self.assertTrue(verify(file, 3, hashlib.sha256(b"abc").hexdigest()))
        self.assertFalse(verify(file, 3, "corrupt"))
