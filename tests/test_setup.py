"""Exercise first-use flows without capturing devices or downloading external files."""
import os
import sys
from unittest import TestCase
from unittest.mock import patch
import tempfile
from pathlib import Path
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from studio.window import Studio
from studio.setup import Setup, SAMPLE, VOICE_KEY, VOICE_TERMS
import main

app = QApplication.instance() or QApplication([])


def until(fn):
    timeout = time.monotonic() + 4
    while not fn():
        app.processEvents()
        if time.monotonic() >= timeout:
            raise TimeoutError("setup worker did not finish")
        time.sleep(0.01)
    app.processEvents()


class SetupTests(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        prefs = QSettings(str(self.root / "test.ini"), QSettings.IniFormat)
        self.studio = Studio(self.root, prefs=prefs, discover=lambda: [])
        self.studio.show()

    def make(self, **detected):
        check = patch("studio.setup.drivers.detect", return_value=detected)
        check.start()
        self.addCleanup(check.stop)
        self.dialog = Setup(self.studio)
        self.dialog.show()
        until(lambda: not self.dialog.job)
        return self.dialog

    def tearDown(self):
        if hasattr(self, "dialog"):
            self.dialog.reject()
            until(lambda: not self.dialog.job)
        self.studio.close()
        until(lambda: not self.studio.isVisible())

    def test_installed_cache_is_separate_from_code(self):
        with patch.object(main, "ROOT", self.root), patch.object(sys, "frozen", False, create=True):
            self.assertEqual(main.data_root(), self.root)
            (self.root / ".installed").touch()
            with patch.object(main.QStandardPaths, "writableLocation", return_value=str(self.root / "profile")):
                self.assertEqual(main.data_root(), self.root / "profile")

    def test_offline_card_needs_no_permissions_or_downloads(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network")):
            d = self.make()
            self.assertFalse(self.studio.sound.activated)
            d.demo.click()
            until(lambda: self.studio.video and self.studio.video.last is not None)
            self.assertIsNone(self.studio.video.spec)
            self.assertFalse(self.studio.video.sharing.is_set())

    def test_decline_starts_no_tasks(self):
        d = self.make(obs=True, cable=True)
        self.assertFalse(d.boxes["obs"].isChecked())
        with patch.object(d, "consent", return_value=False), patch.object(d, "run_tasks") as run:
            d.start.click()
            run.assert_not_called()
        self.assertFalse(self.studio.sound.activated)

    def test_only_requested_driver_is_downloaded_not_opened(self):
        d = self.make(obs=True)
        for key in ("voice", "face"):
            d.boxes[key].setChecked(False)
        pkg = self.root / "test.pkg"
        pkg.touch()
        with patch("studio.setup.drivers.fetch", return_value=pkg) as fetch, patch(
            "studio.setup.QDesktopServices.openUrl", return_value=True
        ) as launch:
            d.start.click()
            until(lambda: not d.job)
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual(fetch.call_args.args[0], "vbmac" if sys.platform == "darwin" else "cable")
            launch.assert_not_called()
            self.assertEqual(d.outcome["cable"], "installer")
            d.actions["cable"].click()
            launch.assert_called_once()

    def test_bad_network_can_retry_without_opening_installer(self):
        d = self.make(cable=True)
        d.boxes["voice"].setChecked(False)
        d.boxes["face"].setChecked(False)
        with patch("studio.setup.drivers.fetch", side_effect=OSError("network disconnected")):
            d.start.click()
            until(lambda: not d.job)
        self.assertTrue(d.start.isEnabled())
        self.assertTrue(d.actions["obs"].isHidden())
        self.assertEqual(d.outcome["obs"], "error")
        self.assertIn("network disconnected", d.states["obs"].toolTip())

    def test_reopen_restores_verified_installer_then_hides_it_when_removed(self):
        package = self.root / "obs-installer"
        package.touch()
        with patch("studio.setup.drivers.fetch", return_value=package) as fetch:
            d = self.make(cable=True)
            self.assertTrue(fetch.call_args.kwargs["offline"])
            self.assertTrue(d.actions["obs"].isVisible())
            self.assertFalse(d.boxes["obs"].isChecked())
            self.assertFalse(self.studio.sound.activated)
            package.unlink()
            fetch.return_value = None
            d.rescan.click()
            until(lambda: not d.job)
            self.assertTrue(d.actions["obs"].isHidden())
            self.assertNotIn("obs", d.paths)

    def test_voice_sample_requires_matching_terms_and_user_choice(self):
        d = self.make()
        sound = self.studio.sound
        sound.ready = True
        sound.samples = [{"id": SAMPLE, "terms_url": VOICE_TERMS}]
        with patch.object(sound, "action") as request:
            d.voice_step()
            request.assert_not_called()
            d.prefs.setValue(VOICE_KEY, True)
            sound.samples[0]["terms_url"] = "https://invalid.example/changed"
            d.voice_step()
            request.assert_not_called()
            sound.samples[0]["terms_url"] = VOICE_TERMS
            d.voice_step()
            request.assert_called_once_with("download_sample", SAMPLE)
