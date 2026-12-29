"""Exercise the desktop update button without accessing the network or a real profile."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
import time
from unittest import TestCase
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from studio import updates, releases, __version__
from studio.window import Studio

app = QApplication.instance() or QApplication([])


def wait_for(test):
    end = time.monotonic() + 5
    while not test():
        app.processEvents()
        time.sleep(0.005)
        if time.monotonic() > end:
            raise TimeoutError("Qt update did not finish")


class UpdateControlTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.settings = QSettings(str(self.root / "prefs.ini"), QSettings.IniFormat)
        self.settings.setValue("quality_choice", 1)
        self.model = self.root / "runtime/models/fixture"
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(b"local model")
        self.client = Studio(self.root, prefs=self.settings, discover=lambda: [])
        self.client.resize(944, 660)
        self.client.show()
        self.control = self.client.updates
        self.control.cache = self.root / "updates"
        self.release = releases.Release("1.2.3", releases.MAC_INSTALLER, "test", 32, "a" * 64)
        self.package = self.control.cache / "update-fixture" / self.release.name
        self.installed = self.enterContext(patch.object(updates, "installed", return_value=True))
        self.enterContext(patch.object(updates, "consume_result", return_value=None))
        self.check = self.enterContext(patch.object(releases, "check_latest", return_value=self.release))
        self.download = self.enterContext(patch.object(releases, "download", side_effect=self.stage))
        self.mac = self.enterContext(patch.object(updates, "launch_macos"))
        self.win = self.enterContext(patch.object(updates, "launch_windows"))

    def stage(self, release, cache, progress, cancelled):
        self.package.parent.mkdir(parents=True, exist_ok=True)
        self.package.write_bytes(b"installer")
        progress(100)
        return self.package

    def available(self):
        self.control.startup()
        wait_for(lambda: self.control.phase == "available")
        self.check.assert_called_once_with(__version__)
        self.download.assert_not_called()
        self.assertIn(self.release.version, self.control.text())

    def tearDown(self):
        self.client.close()
        wait_for(lambda: not self.client.isVisible())
        self.assertEqual(self.settings.value("quality_choice", type=int), 1)
        self.assertEqual(self.model.read_bytes(), b"local model")

    def test_current_version_and_offline_startup_do_not_interrupt(self):
        old = self.client.message.text()
        self.check.side_effect = [releases.ReleaseError("无法连接 GitHub"), releases.ReleaseError("断网"), None]
        self.control.startup()
        wait_for(lambda: self.control.phase == "idle")
        self.assertEqual(old, self.client.message.text())
        self.control.click()
        wait_for(lambda: self.control.phase == "idle")
        self.assertIn("断网", self.client.message.text())
        self.control.click()
        wait_for(lambda: self.control.phase == "idle")
        self.assertIn("暂未发现更新", self.client.message.text())
        self.assertIn(__version__, self.control.text())
        self.download.assert_not_called()

    def test_source_never_installs(self):
        self.installed.return_value = False
        self.available()
        with patch("studio.updates.QDesktopServices.openUrl") as web:
            self.control.click()
            self.assertEqual(web.call_args[0][0].toString(), releases.RELEASES_URL)
        self.download.assert_not_called()

    def test_one_click_mac(self):
        self.run_update("darwin", self.mac)
        self.win.assert_not_called()

    def test_one_click_windows(self):
        self.release = releases.Release("1.2.3", releases.WINDOWS_INSTALLER, "test", 32, "b" * 64)
        self.package = self.package.with_name(self.release.name)
        self.check.return_value = self.release
        self.run_update("win32", self.win)
        self.mac.assert_not_called()

    def run_update(self, system, caller):
        self.available()
        threads = []
        caller.side_effect = lambda *args: threads.append(get_ident())
        with patch.object(updates.sys, "platform", system):
            self.control.click()
            wait_for(lambda: not self.client.isVisible())
        self.assertEqual(self.control.phase, "handoff")
        self.download.assert_called_once()
        caller.assert_called_once_with(self.package, self.release.sha256, self.release.version)
        self.assertNotIn(get_ident(), threads)
        self.assertTrue(self.package.exists())

    def test_cancel_even_when_download_just_finished(self):
        self.available()
        self.control.click()
        self.control.click()
        wait_for(lambda: self.control.phase == "available")
        self.assertIn("取消", self.client.message.text())
        self.assertFalse(self.package.exists())
        self.mac.assert_not_called()
        self.win.assert_not_called()

    def test_busy_before_or_during_download_never_interrupts_call(self):
        self.available()
        self.client.waiting_voice = True
        self.control.click()
        self.download.assert_not_called()
        self.client.waiting_voice = False
        self.control.click()
        self.client.sound.state = "running"
        wait_for(lambda: self.control.phase == "available")
        self.assertIn("安装", self.control.text())
        self.mac.assert_not_called()
        self.win.assert_not_called()
        self.client.sound.state = "stopped"
        with patch.object(updates.sys, "platform", "darwin"):
            self.control.click()
            wait_for(lambda: not self.client.isVisible())
        self.download.assert_called_once()
        self.mac.assert_called_once()

    def test_installer_rejection_leaves_current_client_running(self):
        self.available()
        self.win.side_effect = self.mac.side_effect = releases.ReleaseError("包校验失败")
        self.control.click()
        wait_for(lambda: self.control.phase == "idle")
        self.assertTrue(self.client.isVisible() and self.client.isEnabled())
        self.assertIn("校验失败", self.client.message.text())
        self.assertFalse(self.package.exists())

    def test_close_when_check_pending(self):
        resume = Event()
        self.check.side_effect = lambda _: resume.wait(3) and self.release
        self.control.startup()
        self.client.close()
        wait_for(lambda: not self.client.isVisible())
        resume.set()
        self.download.assert_not_called()

    def test_prune_leaves_unknown_and_recent_files(self):
        self.package.parent.mkdir(parents=True)
        self.package.touch()
        unrelated = self.package.parent / "private.txt"
        unrelated.touch()
        updates._prune(self.control.cache)
        self.assertTrue(self.package.exists())
        os.utime(self.package.parent, (1, 1))
        updates._prune(self.control.cache)
        self.assertFalse(self.package.exists())
        self.assertTrue(unrelated.exists())
