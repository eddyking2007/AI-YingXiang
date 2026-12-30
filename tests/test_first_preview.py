"""First local preview, with a tiny verified model fixture and synthetic devices."""

import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMimeData, QPointF, QSettings, Qt, QUrl
from PySide6.QtGui import QDropEvent, QImage

from studio.inputs import CAMERA
from studio.models import TERMS_KEY
from studio.modes import BOTH, FACE, VOICE
from studio.setup import Setup
from studio.video import VideoSession
from studio.visuals import STYLE
from studio.window import Studio
from tests.test_window_recovery import Devices, app, until


class FirstPreviewTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.prefs = QSettings(str(self.root / "prefs.ini"), QSettings.IniFormat)
        self.prefs.setValue("quality_choice", 0)
        self.model = self.root / "runtime/models/synthetic.onnx"
        self.model.parent.mkdir(parents=True)
        data = b"synthetic fixture"
        self.model.write_bytes(data)
        self.enterContext(patch.dict("studio.models.FILES", {
            self.model.name: (len(data), sha256(data).hexdigest()),
        }, clear=True))
        self.enterContext(patch("studio.setup.drivers.detect", return_value={}))
        self.enterContext(patch("studio.setup.drivers.installed", return_value={}))
        self.enterContext(patch("studio.setup.drivers.fetch", return_value=None))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network")))
        self.photo = str(self.root / "测试.png")
        image = QImage(80, 80, QImage.Format_RGB32)
        image.fill(0x88CCEE)
        self.assertTrue(image.save(self.photo))
        self.picker = self.enterContext(patch("studio.window.QFileDialog.getOpenFileName",
                                              return_value=(self.photo, "")))
        self.permission = self.enterContext(patch("studio.window.request_access"))
        self.cameras = [("测试摄像头", (4, 7), "camera-1")]
        self.device = Devices()
        self.camera = Mock(return_value=self.device)
        self.virtual = Mock(side_effect=AssertionError("unexpected virtual output"))

        def session(*args):
            return VideoSession(*args, camera_factory=self.camera, virtual_factory=self.virtual,
                                engine_factory=lambda: self.device)

        self.sessions = self.enterContext(patch("studio.window.VideoSession", side_effect=session))
        self.w = Studio(self.root, prefs=self.prefs, discover=lambda: self.cameras)
        self.w.setStyleSheet(STYLE)
        self.w.resize(944, 660)
        self.w.show()
        app.processEvents()

    def tearDown(self):
        self.w.close()
        until(lambda: not self.w.isVisible())
        self.virtual.assert_not_called()
        self.assertFalse(self.w.sound.activated)

    def prepare(self):
        def choose(dialog):
            dialog.show()
            until(lambda: not dialog.job)
            self.assertTrue(dialog.try_face.isVisible())
            dialog.try_face.click()
            until(lambda: not dialog.isVisible())
            self.assertEqual(dialog.result(), Setup.LOCAL_PREVIEW)
            return dialog.result()

        with patch.object(Setup, "exec", choose):
            self.w.setup_components()
        app.processEvents()

    def test_pick_once_after_local_setup_opens_only_the_selected_camera(self):
        for mode in (BOTH, FACE):
            with self.subTest(mode=mode):
                self.w.select_mode(mode)
                self.prepare()
                quick = self.w.first_preview
                self.assertTrue(quick.isVisible())
                self.assertEqual(quick.objectName(), "primary")
                self.assertIn("选照片并预览", quick.text())
                self.assertIn("开启相机", quick.text())
                self.assertIn("仅在本机", self.w.message.text())
                self.assertFalse(self.w.play.isVisible())
                self.assertEqual(self.w.send.text(), "仅选照片")
                self.assertEqual(self.w.send.objectName(), "quiet")
                self.assertGreaterEqual(quick.width(), quick.sizeHint().width())
                self.assertLess(quick.geometry().right(), self.w.send.x())
                self.assertTrue(self.w.rect().contains(quick.geometry()))
                self.assertLessEqual(self.w.message.heightForWidth(self.w.message.width()), self.w.message.height())
                self.permission.assert_not_called()
                quick.click()
                until(lambda: self.w.preview.source is not None)
                self.assertIn("开启相机", self.picker.call_args.args[1])
                self.permission.assert_called_once_with(CAMERA)
                self.camera.assert_called_once_with((4, 7))
                self.assertEqual(self.w.photo, self.photo)
                self.assertFalse(self.prefs.value("last_photo"))
                self.assertFalse(self.w.video.sharing.is_set())
                self.assertFalse(quick.isVisible())
                self.assertEqual(self.w.play.text(), "结束预览")
                self.w.play.click()
                until(lambda: self.w.video is None)
                self.w.clear_photo()
                self.assertFalse(quick.isVisible())
                self.permission.reset_mock()
                self.camera.reset_mock()

    def test_photo_tip_does_not_block_preview_or_survive_a_replacement(self):
        self.device.photo_advice = "照片里眼睛看不清，建议换睁眼正脸照。"
        self.w.select_mode(FACE)
        self.prepare()
        self.w.first_preview.click()
        tip = self.w.photo_tip
        # The preview timer can render a frame before Qt delivers the queued advice.
        until(lambda: self.w.preview.source is not None and tip.text() == self.device.photo_advice)
        self.assertEqual(tip.text(), self.device.photo_advice)
        self.assertEqual(tip.toolTip(), "测试.png")
        self.assertLessEqual(tip.heightForWidth(tip.width()), tip.height())
        self.assertFalse(self.w.video.sharing.is_set())
        self.assertFalse(self.prefs.value("last_photo"))
        self.w.play.click()
        until(lambda: self.w.video is None)
        self.w.set_photo(self.photo)
        self.assertEqual(tip.text(), "测试.png")
        self.w.clear_photo()
        self.assertEqual(tip.toolTip(), "")

    def test_manual_picker_and_drop_still_only_select(self):
        for source in ("send", "pick", "drop"):
            with self.subTest(source=source):
                self.prepare()
                if source == "drop":
                    mime = QMimeData()
                    mime.setUrls([QUrl.fromLocalFile(self.photo)])
                    event = QDropEvent(QPointF(), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
                    self.w.dropEvent(event)
                    self.assertTrue(event.isAccepted())
                else:
                    getattr(self.w, source).click()
                self.assertEqual(self.w.photo, self.photo)
                self.assertTrue(self.w.play.isVisible())
                self.assertEqual(self.w.play.text(), "开始预览")
                self.assertFalse(self.w.first_preview.isVisible())
                self.permission.assert_not_called()
                self.sessions.assert_not_called()
                self.w.clear_photo()

    def test_cancel_or_bad_image_can_retry_and_rejected_face_never_opens_camera(self):
        self.prepare()
        broken = self.root / "broken.png"
        broken.write_bytes(b"not an image")
        for path in ("", str(broken)):
            self.picker.return_value = (path, "")
            self.w.first_preview.click()
            self.assertFalse(self.w.photo)
            self.assertTrue(self.w.first_preview.isVisible())
            self.permission.assert_not_called()
            self.sessions.assert_not_called()
        self.assertIn("无法读取照片", self.w.message.text())
        self.picker.return_value = (self.photo, "")
        self.device.set_source = Mock(side_effect=ValueError("照片中未检测到单人脸"))
        self.w.first_preview.click()
        until(lambda: not self.w.video)
        self.assertIn("单人脸", self.w.message.text())
        self.camera.assert_not_called()

    def test_preference_alone_card_voice_tab_and_audio_activity_never_offer_shortcut(self):
        self.w.prefer_preview(True)
        self.w.output_label()
        self.assertFalse(self.w.first_preview.isVisible())
        self.prepare()
        self.w.camera.setCurrentIndex(self.w.camera.count() - 1)
        self.assertFalse(self.w.first_preview.isVisible())
        self.w.camera.setCurrentIndex(0)
        self.assertTrue(self.w.first_preview.isVisible())
        self.w.tab(1, activate=False)
        self.assertFalse(self.w.first_preview.isVisible())
        self.w.tab(0)
        with patch.object(self.w.sound, "state", "running"):
            self.w.output_label()
            self.assertFalse(self.w.first_preview.isVisible())
        self.w.select_mode(VOICE)
        self.assertFalse(self.w.first_preview.isVisible())
        self.permission.assert_not_called()

    def test_changed_or_removed_models_cannot_launch_a_download(self):
        self.prepare()
        self.model.unlink()
        self.w.first_preview.click()
        self.assertFalse(self.w.first_preview.isVisible())
        self.picker.assert_not_called()
        self.permission.assert_not_called()

    def test_no_camera_does_not_offer_a_shortcut_or_start_a_test_card(self):
        self.cameras.clear()
        self.prepare()
        self.assertTrue(self.w.using_card)
        self.assertFalse(self.w.first_preview.isVisible())
        self.assertIn("实体摄像头", self.w.message.text())
        self.permission.assert_not_called()
        self.sessions.assert_not_called()

    def test_existing_photo_still_waits_for_an_explicit_preview(self):
        self.w.set_photo(self.photo)
        self.prepare()
        self.assertFalse(self.w.first_preview.isVisible())
        self.assertEqual(self.w.play.text(), "开始预览")
        self.assertEqual(self.w.play.objectName(), "primary")
        self.picker.assert_not_called()
        self.permission.assert_not_called()
        self.sessions.assert_not_called()

    def test_window_closing_during_selection_never_opens_camera(self):
        self.prepare()

        def close(*_):
            self.w.close()
            return self.photo, ""

        self.picker.side_effect = close
        self.w.first_preview.click()
        self.assertFalse(self.w.photo)
        self.permission.assert_not_called()
        self.sessions.assert_not_called()

    def test_picker_rechecks_mode_device_terms_and_audio_before_requesting_access(self):
        for change in (
            lambda: self.w.camera.setCurrentIndex(self.w.camera.count() - 1),
            lambda: self.w.select_mode(FACE),
            lambda: self.prefs.setValue(TERMS_KEY, False),
            lambda: setattr(self.w.sound, "pending", "start"),
        ):
            self.w.select_mode(BOTH)
            self.w.camera.setCurrentIndex(0)
            self.prepare()
            self.assertTrue(self.w.first_preview.isVisible())
            def choose(*_):
                change()
                return self.photo, ""

            self.picker.side_effect = choose
            self.w.first_preview.click()
            self.assertFalse(self.w.photo)
            self.permission.assert_not_called()
            self.sessions.assert_not_called()
            self.w.sound.pending = ""

    def test_permission_denial_keeps_photo_for_manual_retry(self):
        self.prepare()
        self.permission.side_effect = RuntimeError("相机权限被拒绝")
        self.w.first_preview.click()
        self.assertEqual(self.w.photo, self.photo)
        self.assertIn("权限被拒绝", self.w.message.text())
        self.assertEqual(self.w.play.text(), "开始预览")
        self.sessions.assert_not_called()

    def test_permission_dialog_cannot_switch_to_another_camera_or_model(self):
        self.prepare()
        self.permission.side_effect = lambda _: self.cameras.__setitem__(0, ("测试摄像头", (4, 7), "other"))
        self.w.first_preview.click()
        self.assertIn("摄像头已变化", self.w.message.text())
        self.sessions.assert_not_called()
        self.w.clear_photo()
        self.w.camera.setCurrentIndex(0)
        self.w.camera.activated.emit(0)
        self.prepare()
        self.permission.side_effect = lambda _: self.model.write_bytes(b"changed")
        self.w.first_preview.click()
        self.assertIn("已变化", self.w.message.text())
        self.sessions.assert_not_called()
