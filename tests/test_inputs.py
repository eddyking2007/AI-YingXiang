"""Device probes with no real permission request, microphone, or camera."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from studio import inputs
from studio.window import Studio
from studio.models import TERMS_KEY

app = QApplication.instance() or QApplication([])


class InputTests(TestCase):
    def test_no_camera_does_not_open_fallback(self):
        with patch("studio.inputs.video.open_camera") as opening:
            with self.assertRaisesRegex(RuntimeError, "实体摄像头"):
                inputs.probe_camera(None)
            opening.assert_not_called()

    def test_camera_reads_short_stream_then_releases_even_on_error(self):
        cap = Mock()
        with patch("studio.inputs.video.open_camera", return_value=cap):
            cap.read.return_value = (True, np.ones((4,4,3), dtype=np.uint8))
            self.assertEqual(inputs.probe_camera((0, 1200)), 12)
            cap.release.assert_called_once()
            cap.read.side_effect = RuntimeError("断开")
            with self.assertRaisesRegex(RuntimeError, "断开"):
                inputs.probe_camera((0, 1200))
            self.assertEqual(cap.release.call_count, 2)

    def test_level_only_silence_no_signal_and_error(self):
        for data, success in [((12000,.125), True), ((48000, 0), False), ((0,0.1), False), ((10,float("nan")),False)]:
            job = inputs.Probe(inputs.MIC, None)
            result = []
            job.result.connect(lambda ok, msg: result.append((ok, msg)))
            with patch("studio.inputs.probe_microphone", return_value=data):
                job.run()
            self.assertEqual(result[0][0], success)
            if success:
                self.assertIn("dBFS", result[0][1])

    def test_panel_entry_does_not_capture_and_denial_is_retryable(self):
        with patch("studio.inputs.authorization", return_value="待授权"), patch(
            "studio.inputs.request_access", side_effect=PermissionError("摄像头未授权")
        ) as access, patch("studio.inputs.Probe") as job:
            d = inputs.InputChecks(None,(0,1200))
            access.assert_not_called()
            d.actions[inputs.CAMERA].click()
            self.assertFalse(d.results[inputs.CAMERA][0])
            self.assertTrue(d.actions[inputs.MIC].isEnabled())
            self.assertTrue(d.actions[inputs.CAMERA].isEnabled())
            job.assert_not_called()
            d.close()

    def test_manual_and_foreground_refresh_restore_lost_camera_and_refresh_voice(self):
        with TemporaryDirectory() as temp:
            prefs=QSettings(str(Path(temp)/'test.ini'), QSettings.IniFormat)
            cams=[("选中的摄像头", (2,1200))]
            w=Studio(Path(temp),prefs=prefs,discover=lambda:cams)
            w.show()
            try:
                with patch.object(w.sound,"refresh_devices", return_value=False) as scan, patch.object(
                    w,"isActiveWindow",return_value=True
                ), patch("studio.window.QApplication.activeModalWidget", return_value=None):
                    cams[:]=[("其他摄像头",(0,1200))]
                    w.reload_btn.click()
                    self.assertIsNone(w.camera.currentData())
                    self.assertIn("已刷新",w.message.text())
                    cams.append(("选中的摄像头",(3,1200)))
                    w.returned()
                    self.assertEqual(w.camera.currentText(),"选中的摄像头")
                    self.assertEqual(scan.call_count,2)
                    self.assertFalse(w.sound.activated)
                    self.assertFalse(w.video)
            finally:
                w.close()

    def test_denied_camera_blocks_session_after_consent(self):
        with TemporaryDirectory() as temp:
            prefs=QSettings(str(Path(temp)/'test.ini'), QSettings.IniFormat)
            prefs.setValue(TERMS_KEY, True)
            w=Studio(Path(temp),prefs=prefs,discover=lambda:[("Cam",(0,1200))])
            w.photo="test-file.jpg"
            with patch("studio.window.request_access",side_effect=PermissionError("摄像头未授权")), patch(
                "studio.window.VideoSession"
            ) as session:
                w.play.click()
                session.assert_not_called()
                self.assertIn("未授权", w.message.text())
            w.close()
