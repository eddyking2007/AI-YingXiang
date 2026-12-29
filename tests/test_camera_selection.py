"""Qt preview restart and camera selection with only synthetic devices."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from studio.inputs import CAMERA, InputChecks
from studio.modes import FACE
from studio.video import camera_devices, cameras
from studio.window import Studio
from tests import test_window_recovery as recovery


class CameraSelectionTests(TestCase):
    def setUp(self):
        self.demo = recovery.WindowRecoveryTests()
        self.addCleanup(self.demo.doCleanups)
        self.demo.setUp()
        self.addCleanup(self.demo.tearDown)
        self.w = self.demo.w
        self.w.select_mode(FACE)
        self.devices = [("测试相机", (0, 0))]
        self.w.discover = lambda: self.devices

    def usb_pair(self):
        self.left = SimpleNamespace(name="USB Camera", index=0, path="synthetic-left-device")
        self.right = SimpleNamespace(name="USB Camera", index=1, path="synthetic-right-device")
        self.records = [self.left, self.right]
        module = SimpleNamespace(enumerate_cameras=lambda backend: self.records)
        self.enterContext(patch.dict(sys.modules, {"cv2_enumerate_cameras": module}))
        self.w.discover = camera_devices
        self.w.refresh_camera.click()
        self.w.camera.setCurrentIndex(1)
        self.w.camera.activated.emit(1)

    def test_same_name_device_follows_its_own_identity_after_index_swap(self):
        self.usb_pair()
        self.demo.preview()
        selected = self.w.prefs.value("camera_id")
        self.assertTrue(selected)
        self.assertEqual(self.w.video.spec[0], 1)
        self.left.index, self.right.index = 1, 0
        self.records.reverse()
        self.demo.choose_quality(1)
        recovery.until(lambda: self.w.video is None or self.w.preview.source is not None)
        self.assertIsNotNone(self.w.video)
        self.assertEqual(self.w.video.spec[0], 0)
        self.assertEqual(self.w.prefs.value("camera_id"), selected)
        self.assertFalse(self.w.video.sharing.is_set())
        self.w.prefs.sync()
        self.assertNotIn(self.right.path.encode(), Path(self.w.prefs.fileName()).read_bytes())
        self.assertNotIn(self.right.path, self.w.camera.currentText())

    def test_same_name_same_index_replacement_cannot_reopen(self):
        self.usb_pair()
        self.demo.preview()
        self.records[1] = SimpleNamespace(name=self.right.name, index=1, path="synthetic-new-device")
        self.demo.choose_quality(1)
        recovery.until(lambda: self.w.video is None or self.w.preview.source is not None)
        self.assertIsNone(self.w.video)
        self.assertIsNone(self.w.camera.currentData())
        self.assertEqual(self.demo.sessions.call_count, 1)
        self.records[:] = [self.left]
        self.w.refresh_camera.click()
        self.assertIsNone(self.w.camera.currentData())
        self.right.index = 2
        self.records.append(self.right)
        self.w.refresh_camera.click()
        self.assertEqual(self.w.camera.currentData()[0], 2)

    def test_relaunch_never_substitutes_a_missing_saved_device(self):
        self.usb_pair()
        self.records[:] = [self.right]
        self.w.refresh_camera.click()
        self.demo.preview()
        self.w.play.click()
        recovery.until(lambda: self.w.video is None)
        self.records[:] = [self.left]
        reopened = Studio(self.demo.root, prefs=self.w.prefs, discover=camera_devices)
        self.addCleanup(reopened.close)
        self.assertIsNone(reopened.camera.currentData())
        self.records.append(self.right)
        reopened.refresh_camera.click()
        self.assertEqual(reopened.camera.currentData()[0], self.right.index)

    def test_explicit_new_choice_wins_when_disconnected_camera_returns(self):
        self.usb_pair()
        self.records[:] = [self.left]
        self.w.refresh_camera.click()
        self.assertIsNone(self.w.camera.currentData())
        self.w.camera.setCurrentIndex(0)
        self.w.camera.activated.emit(0)
        self.records.insert(0, self.right)
        self.w.refresh_all(quiet=True)
        self.assertEqual(self.w.camera.currentData()[0], self.left.index)
        self.demo.preview()
        self.assertEqual(self.w.video.spec[0], self.left.index)

    def test_input_panel_must_not_receive_an_unplugged_device_index(self):
        self.usb_pair()
        self.left.index = self.right.index
        self.records[:] = [self.left]
        with patch("studio.window.InputChecks") as panel:
            panel.return_value.results = {}
            self.w.check_inputs()
            self.assertIsNone(panel.call_args.args[1])
        self.assertIsNone(self.w.camera.currentData())

    def test_input_probe_rechecks_identity_after_permission_prompt(self):
        self.usb_pair()

        def replace_camera(kind):
            self.records[1] = SimpleNamespace(name=self.right.name, index=1, path="other-device")

        def test_camera(panel):
            self.assertEqual(panel.spec[0], 1)
            panel.actions[CAMERA].click()
            self.assertFalse(panel.results[CAMERA][0])
            self.assertIn("摄像头已变化", panel.fields[CAMERA].text())

        with (patch.object(InputChecks, "exec", test_camera), patch("studio.inputs.Probe") as probe,
              patch("studio.inputs.authorization", return_value="待授权"),
              patch("studio.inputs.request_access", side_effect=replace_camera)):
            self.w.check_inputs()
            probe.assert_not_called()

    def test_input_probe_follows_selected_device_when_indices_swap(self):
        self.usb_pair()

        def test_camera(panel):
            self.left.index, self.right.index = 1, 0
            panel.actions[CAMERA].click()

        with (patch.object(InputChecks, "exec", test_camera), patch("studio.inputs.Probe") as probe,
              patch("studio.inputs.authorization", return_value="已授权"), patch("studio.inputs.request_access")):
            self.w.check_inputs()
            self.assertEqual(probe.call_args.args[1][0], self.right.index)
            probe.return_value.start.assert_called_once()

    def test_legacy_name_and_two_field_device_list_remain_supported(self):
        self.usb_pair()
        self.records[:] = [self.left, SimpleNamespace(name="OBS Virtual Camera", index=1)]
        self.w.prefs.setValue("camera", self.left.name)
        reopened = Studio(self.demo.root, prefs=self.w.prefs, discover=camera_devices)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.camera.currentData()[0], self.left.index)
        self.assertEqual(cameras(), [(self.left.name, reopened.camera.currentData())])

    def test_same_name_cameras_keep_explicit_choice_across_refresh(self):
        self.devices[:] = [("USB Camera", (0, 0)), ("USB Camera", (1, 0))]
        self.w.refresh_camera.click()
        picker = self.w.camera
        picker.setCurrentIndex(1)
        picker.activated.emit(1)
        self.w.refresh_all(quiet=True)
        self.assertEqual(picker.currentData(), (1, 0))
        self.assertNotEqual(picker.itemText(0), picker.itemText(1))
        self.devices.reverse()
        self.w.refresh_camera.click()
        self.assertEqual(picker.currentData(), (1, 0))
        self.demo.preview()
        self.assertEqual(self.w.video.spec, (1, 0))

    def test_quality_switch_rechecks_the_camera_before_automatic_restart(self):
        self.demo.preview()
        self.devices[:] = [("替代相机", (0, 0))]
        self.demo.choose_quality(1)
        recovery.until(lambda: self.w.video is None or self.w.preview.source is not None)
        self.assertIsNone(self.w.video)
        self.assertEqual(self.demo.sessions.call_count, 1)
        self.assertIsNone(self.w.camera.currentData())
        self.assertIn("摄像头", self.w.message.text())
        self.devices.append(("测试相机", (2, 0)))
        self.w.refresh_camera.click()
        self.assertEqual(self.w.camera.currentData(), (2, 0))
        self.w.play.click()
        recovery.until(lambda: self.w.preview.source is not None)
        self.assertEqual(self.w.video.size, (960, 540))
        self.assertEqual(self.w.preview.source[270, 480, 0], 110)
        self.assertEqual(self.w.video.spec, (2, 0))
        self.assertFalse(self.w.video.sharing.is_set())

    def test_changed_index_requires_confirmation_before_opening(self):
        self.demo.preview()
        self.devices[:] = [("替代相机", (0, 0)), ("测试相机", (2, 0))]
        self.demo.choose_quality(1)
        recovery.until(lambda: self.w.video is None or self.w.preview.source is not None)
        self.assertIsNone(self.w.video)
        self.assertEqual(self.w.camera.currentData(), (2, 0))
        self.assertEqual(self.demo.sessions.call_count, 1)

    def test_stale_device_cannot_start_output_or_fall_back_to_sharing_card(self):
        self.devices.clear()
        self.w.send.click()
        self.assertIsNone(self.w.video)
        self.demo.sessions.assert_not_called()
        self.assertFalse(self.w.shared)
        self.assertTrue(self.w.send.isEnabled())
