"""Exercise the sound page with isolated settings and a fake audio service."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest import TestCase
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from studio.sound import Sound
from studio.voice import VoiceEngine, _snapshot
from studio.vcclient import install_server

app = QApplication.instance() or QApplication([])
VIRTUAL = "VB-Cable" if sys.platform == "darwin" else "CABLE Input"


def inventory():
    return {
        "inputs": [{"id": "input", "name": "麦克风", "default": True}],
        "outputs": [{"id": "output", "name": VIRTUAL}, {"id": "ear", "name": "耳机"}],
        "models": [{"id": "first", "name": "音色一"}],
        "samples": [],
    }


def wait_for(condition):
    end = time.monotonic() + 3
    while not condition():
        app.processEvents()
        if time.monotonic() > end:
            raise TimeoutError("audio service did not respond")
        time.sleep(0.01)
    app.processEvents()


class SoundTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.prefs = QSettings(str(self.root / "prefs.ini"), QSettings.IniFormat)
        self.sound = Sound(self.root, self.prefs)
        self.sound.worker.engine.close()
        self.engine = Mock()
        self.engine.prepare.return_value = {"ready": True, "error": ""}
        self.engine.status.return_value = {
            "state": "stopped", "ready": True, "error": "", "level_db": -120.0,
            "proc_ms": 0.0, "models_rev": 0, "message": "ready",
        }
        self.engine.inventory.return_value = inventory()
        self.sound.worker.engine = self.engine

    def tearDown(self):
        self.sound.close_audio()
        self.assertTrue(self.sound.worker.wait(2000))
        self.sound.close()
        app.processEvents()

    def test_cancel_pending_shared_preparation_then_explicit_retry(self):
        s = self.sound
        status = self.engine.status.return_value
        status.update(ready=False, total=190, message="正在下载")
        self.engine.prepare.return_value = status
        s.cancel_preparation()
        self.engine.cancel_preparation.assert_not_called()
        s.activate()
        s.cancel_preparation()
        wait_for(lambda: not s.pending)
        self.engine.cancel_preparation.assert_called_once()
        self.assertEqual(self.engine.prepare.call_count, 1)
        self.assertFalse(s.refresh_devices())
        self.assertIn("已停止准备", s.route_problem())
        self.assertEqual(s.refresh.text(), "重新检测")
        status.update(ready=True, message="ready")
        s.refresh.click()
        wait_for(lambda: not s.pending and s.ready)
        self.assertEqual(self.engine.prepare.call_count, 2)
        self.engine.start.assert_not_called()
        s.cancel_preparation()
        self.engine.cancel_preparation.assert_called_once()

    def test_load_list_is_explicit_and_recovers_without_starting_stream(self):
        s = self.sound
        self.assertIn(s.load.text(), s.notice.text())
        self.assertFalse(s.load.isHidden())
        self.assertFalse(s.activated)
        self.engine.prepare.side_effect = [RuntimeError("offline"), self.engine.prepare.return_value]
        s.load.click()
        wait_for(lambda: not s.pending)
        self.assertIn(s.refresh.text(), s.route_problem())
        self.assertFalse(s.refresh.isHidden())
        self.assertTrue(s.load.isHidden())
        s.refresh.click()
        wait_for(lambda: not s.pending)
        self.assertEqual(s.route_problem(), "")
        self.assertTrue(s.run_btn.isEnabled())
        self.engine.start.assert_not_called()

    def test_foreground_without_local_components_never_activates_service(self):
        self.assertFalse(self.sound.refresh_devices())
        self.assertFalse(self.sound.activated)
        self.assertEqual(self.engine.mock_calls, [])
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected download")):
            with self.assertRaisesRegex(RuntimeError, "引擎缺失"):
                install_server(self.root, tag="macos-arm64", cached_only=True)

    def test_foreground_rescans_unchanged_revision_and_keeps_stream_idle(self):
        s = self.sound
        data = inventory()
        data["outputs"] = []
        data["models"] = []
        data["samples"] = [{"name": "示例音色", "id": "demo"}]
        self.engine.inventory.return_value = data
        with patch("studio.sound.can_scan_offline", return_value=True):
            self.assertTrue(s.refresh_devices())
        wait_for(lambda: not s.pending)
        self.engine.prepare.assert_called_once_with(cached_only=True)
        self.assertIn("变声未启动", s.notice.text())
        self.assertIsNone(s.sink.currentData())
        data["outputs"] = inventory()["outputs"]
        s.refresh.click()
        wait_for(lambda: not s.pending)
        self.assertEqual(s.sink.currentData(), "output")
        self.assertEqual(self.engine.inventory.call_count, 2)
        self.engine.prepare.assert_called_once_with(cached_only=True)
        self.engine.download_sample.assert_not_called()
        self.engine.start.assert_not_called()
        s.reload()
        wait_for(lambda: not s.pending)
        self.engine.prepare.assert_called_with()

    def test_foreground_never_interrupts_an_existing_stream_or_download(self):
        s = self.sound
        for state in ("loading", "running", "starting"):
            s.state = state
            self.assertFalse(s.refresh_devices())
        s.state = "stopped"
        s.pending = "start"
        self.assertFalse(s.refresh_devices())
        s.pending = ""
        s.wanted_sample = "demo"
        self.assertFalse(s.refresh_devices())
        self.assertEqual(self.engine.mock_calls, [])

    def test_mac_duplex_virtual_devices_are_not_physical_mics(self):
        s = self.sound
        s.ready = True
        data = inventory()
        virtual = [
            {"id": "remote", "name": "OrayVirtualAudioDevice"},
            {"id": "vb", "name": "VB-Cable"},
        ]
        data["inputs"].extend(virtual)
        data["outputs"] = virtual
        with patch("studio.sound.sys.platform", "darwin"):
            s.update_list(data)
            self.assertEqual(s.source.count(), 2)
            self.assertEqual(s.source.currentData(), "input")
            self.assertEqual(s.sink.currentData(), "vb")
            self.assertEqual(s.route_problem(), "")
            self.assertNotIn("remote", [s.sink.itemData(i) for i in range(s.sink.count())])

    def test_engine_rejects_virtual_input_before_selecting_a_voice(self):
        engine = VoiceEngine(self.root)
        self.addCleanup(engine.close)
        devices = [{"id": "vb", "name": "VB-Cable", "input": "48k", "output": "48k"}]
        with patch.object(engine, "status", return_value={"ready": True, "state": "stopped"}), \
                patch.object(engine, "_request", return_value={"devices": devices}) as request:
            with self.assertRaisesRegex(ValueError, "实体麦克风"):
                engine.start("tone", "vb", "ear")
            request.assert_called_once_with("GET", "audio/devices")

    def test_device_conflict_reports_actionable_endpoint(self):
        shared = {"state": "ready", "bytes": 1, "total": 1}
        info = _snapshot({
            "state": "error", "device_error": {"kind": "device_busy", "direction": "output"},
            "shared_models": {"hubert": shared, "astraf0": shared},
        })
        self.assertIn("输出设备", info["error"])
        self.assertIn("占用", info["error"])

    def test_import_before_activation_selects_the_explicitly_imported_voice(self):
        s = self.sound
        self.prefs.setValue("model", "first")
        self.engine.inventory.return_value["models"].append({"id": "new"})
        self.engine.import_model.return_value = "new"
        audio = self.root / "本地.pth"
        with patch("studio.sound.QFileDialog.getOpenFileName", return_value=("", "")):
            s.importer.click()
            self.assertFalse(s.activated)
        with patch("studio.sound.QFileDialog.getOpenFileName", return_value=(str(audio), "")):
            s.importer.click()
        wait_for(lambda: not s.pending)
        self.engine.import_model.assert_called_once_with(audio)
        self.assertEqual(s.current_model(), "new")
        self.engine.start.assert_not_called()

    def test_repeated_refresh_does_not_substitute_missing_tone_or_devices(self):
        s = self.sound
        s.ready = True
        self.prefs.setValue("model", "missing")
        data = inventory()
        data["selected"] = "first"
        s.update_list(data)
        self.assertTrue(s.missing_model())
        self.assertIn("上次音色", s.notice.text())
        self.assertIsNone(s.current_model())
        self.assertFalse(s.run_btn.isEnabled())
        data["inputs"][0]["id"] = "other-input"
        data["outputs"][0]["id"] = "other-output"
        for _ in range(3):
            s.update_list(data)
            self.assertIsNone(s.current_model())
            self.assertIsNone(s.source.currentData())
            self.assertIsNone(s.sink.currentData())
        restored = inventory()
        restored["models"].append({"id": "missing"})
        s.update_list(restored)
        self.assertEqual(s.current_model(), "missing")
        self.assertEqual(s.route_problem(), "")
        self.assertEqual(self.engine.mock_calls, [])

    def test_unavailable_model_microphone_and_driver_each_give_the_next_action(self):
        s = self.sound
        s.ready = True
        data = inventory()
        data["models"] = []
        data["inputs"] = []
        data["outputs"] = []
        s.update_list(data)
        self.assertIn("音色", s.route_problem())
        data["models"] = inventory()["models"]
        s.update_list(data)
        self.assertIn("麦克风", s.route_problem())
        data["inputs"] = inventory()["inputs"]
        s.update_list(data)
        self.assertIn("虚拟声卡", s.route_problem())
        self.assertIn("安装与检测", s.notice.text())
        self.assertFalse(s.run_btn.isEnabled())

    def test_ambiguous_or_identical_routes_need_an_explicit_choice(self):
        s = self.sound
        s.ready = True
        data = inventory()
        data["outputs"].append({"id": "second", "name": VIRTUAL})
        data["outputs"].append({"id": "input", "name": "耳麦"})
        s.update_list(data)
        self.assertIsNone(s.sink.currentData())
        self.assertIn("请选择", s.route_problem(wechat=False))
        s.sink.setCurrentIndex(s.sink.findData("input"))
        self.assertIn("同一设备", s.route_problem())
        self.assertFalse(s.run_btn.isEnabled())
        s.sink.setCurrentIndex(s.sink.findData("second"))
        self.assertEqual(s.route_problem(), "")

    def test_manual_reset_survives_automatic_preflight_scan(self):
        self.prefs.setValue("inputs", "input")
        s = self.sound
        s.ready = True
        s.update_list(inventory())
        s.source.setCurrentIndex(0)
        s.update_list(inventory())
        self.assertIsNone(s.source.currentData())
        self.assertIn("麦克风", s.route_problem())
        s.source.setCurrentIndex(1)
        self.assertEqual(s.route_problem(), "")

    def test_audition_requires_consent_and_preserves_the_saved_wechat_route(self):
        s = self.sound
        self.prefs.setValue("outputs", "output")
        s.ready = True
        s.update_list(inventory())
        s.sink.setCurrentIndex(s.sink.findData("ear"))
        self.assertIn("试听", s.notice.text())
        self.assertIn("微信", s.route_problem())
        self.assertEqual(s.route_problem(wechat=False), "")
        with patch.object(s, "action") as action, patch("studio.sound.QMessageBox.question") as ask:
            ask.return_value = QMessageBox.No
            s.toggle()
            action.assert_not_called()
            ask.return_value = QMessageBox.Yes
            s.toggle()
            action.assert_called_once_with("start", "first", "input", "ear", 0)
        self.assertEqual(self.prefs.value("outputs"), "output")

    def test_download_that_disappears_releases_the_controls(self):
        s = self.sound
        s.activate()
        wait_for(lambda: not s.pending)
        s.wanted_sample = "expired"
        s.action("download_sample", "expired")
        wait_for(lambda: not s.pending)
        self.assertIsNone(s.wanted_sample)
        self.assertIn("移除", s.fail_note)
        self.assertTrue(s.refresh.isEnabled())
        self.assertFalse(s.run_btn.isEnabled())

    def test_retry_recycles_failed_process_but_preserves_unfinished_download(self):
        service = VoiceEngine(self.root)
        self.addCleanup(service.close)
        service._online = True
        with patch.object(service, "_alive", return_value=True), patch.object(service, "status") as status, \
                patch.object(service, "_shutdown") as shutdown, \
                patch("studio.voice.install_server", side_effect=RuntimeError("new engine")):
            status.return_value = {"error": "offline", "ready": False}
            self.assertEqual(service.prepare(), status.return_value)
            shutdown.assert_not_called()
            status.return_value = {"error": "device unavailable", "ready": True}
            with self.assertRaisesRegex(RuntimeError, "new engine"):
                service.prepare()
            shutdown.assert_called_once()
