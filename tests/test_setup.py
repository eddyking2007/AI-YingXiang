"""Exercise first-use flows without capturing devices or downloading external files."""
import os
import sys
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch
import tempfile
import zipfile
from pathlib import Path
import time
from threading import Event

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from studio.window import Studio
from studio import drivers
from studio.setup import (
    PREVIEW_KEY, RESUME_KEY, SAMPLE, VOICE_KEY, VOICE_TERMS, WIZARD_KEY, Setup,
    has_local_voice, should_show_setup,
)
from studio.modes import BOTH, FACE, VOICE, MODE_KEY
from studio.models import FILES, TERMS_KEY, TERMS
import main

app = QApplication.instance() or QApplication([])


def voice_file(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    sizes = {"hubert_base.pt": 189507909, "astraf0.pt": 4335412}
    with path.open("wb") as stream:
        stream.truncate(sizes.get(path.name, 1))


def until(fn):
    timeout = time.monotonic() + 4
    while not fn():
        app.processEvents()
        if time.monotonic() >= timeout:
            raise TimeoutError("setup worker did not finish")
        time.sleep(0.01)
    app.processEvents()


def switch_mode(dialog, mode):
    dialog.mode.group.button(mode).click()
    until(lambda: not dialog.job)


class SetupTests(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        prefs = QSettings(str(self.root / "test.ini"), QSettings.IniFormat)
        self.studio = Studio(self.root, prefs=prefs, discover=lambda: [])
        self.studio.show()
        self.installation = self.enterContext(patch("studio.setup.drivers.installed", return_value={}))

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

    def test_local_preview_primary_button_and_restart(self):
        from PySide6.QtGui import QImage
        photo = self.root / "sample.png"
        img = QImage(80, 80, QImage.Format_RGB32)
        img.fill(0x88CCEE)
        self.assertTrue(img.save(str(photo)))
        for mode in (BOTH, FACE):
            settings = str(self.root / f"preview-{mode}.ini")
            for first in (True, False):
                prefs = QSettings(settings, QSettings.IniFormat)
                if first:
                    prefs.setValue(MODE_KEY, mode)
                window = Studio(self.root, prefs=prefs, discover=lambda: [("Mock Cam", (4, 7), "mock-uri")])
                self.addCleanup(window.close)
                if first:
                    with patch("studio.window.Setup") as wizard:
                        wizard.LOCAL_PREVIEW = wizard.return_value.exec.return_value = Setup.LOCAL_PREVIEW
                        window.setup_components()
                    window.set_photo(photo)
                    window.remember.setChecked(True)
                self.assertEqual(window.photo, str(photo))
                self.assertEqual(window.mode, mode)
                self.assertIsNone(window.video)
                self.assertFalse(window.sound.activated)
                self.assertEqual(window.play.objectName(), "primary")
                self.assertEqual(window.send.objectName(), "quiet")
                with patch.object(window, "begin") as begin, patch.object(window, "setup_components") as setup:
                    window.play.click()
                    begin.assert_called_once_with(False)
                    setup.assert_not_called()
                if not first:
                    window.select_mode(mode)
                    self.assertEqual(window.send.objectName(), "primary")
                window.close()

    def test_local_preview_from_combined_mode_prepares_only_face(self):
        d = self.make()
        self.assertEqual(d.mode.currentIndex(), BOTH)
        self.assertTrue(d.try_face.isVisible())
        self.assertIn("同意换脸条款", d.try_face.text())
        self.assertGreaterEqual(d.try_face.width(), d.try_face.sizeHint().width())
        with (patch("studio.setup.models.prepare") as download,
              patch.object(d.sound, "activate") as voice,
              patch("studio.setup.drivers.fetch") as driver):
            d.try_face.click()
            until(lambda: not d.job and not d.isVisible())
            download.assert_called_once()
            driver.assert_not_called()
            voice.assert_not_called()
        self.assertEqual(d.result(), Setup.LOCAL_PREVIEW)
        self.assertTrue(d.prefs.value(TERMS_KEY, False, type=bool))
        self.assertFalse(d.prefs.contains(VOICE_KEY))
        self.assertFalse(d.prefs.contains(RESUME_KEY))
        self.assertIsNone(self.studio.video)
        self.assertEqual(self.studio.mode, BOTH)

    def test_custom_face_alone_returns_to_local_preview_without_reopening_setup(self):
        from PySide6.QtGui import QImage

        photo = self.root / "sample.png"
        image = QImage(80, 80, QImage.Format_RGB32)
        image.fill(0x88CCEE)
        self.assertTrue(image.save(str(photo)))
        window = self.studio
        window.discover = lambda: [("Mock Cam", (4, 7), "mock-uri")]
        window.refresh_cams()
        window.camera.setCurrentIndex(0)

        def customize(dialog):
            dialog.show()
            until(lambda: not dialog.job)
            dialog.customize.click()
            for key in dialog.required:
                if key != "face":
                    dialog.boxes[key].click()
            self.assertIn("换脸预览", dialog.start.text())
            self.assertTrue(dialog.try_face.isHidden())
            dialog.start.click()
            until(lambda: not dialog.job)
            self.assertEqual(dialog.result(), Setup.LOCAL_PREVIEW)
            return dialog.result()

        for mode in (BOTH, FACE):
            for cached, agreed in ((False, False), (True, False), (True, True)):
                window.clear_photo()
                window.prefer_preview(False)
                window.prefs.setValue(MODE_KEY, mode)
                window.prefs.setValue(TERMS_KEY, agreed)
                with (self.subTest(mode=mode, cached=cached, agreed=agreed),
                      patch.object(Setup, "exec", customize),
                      patch("studio.setup.drivers.detect", return_value={}),
                      patch("studio.setup.drivers.fetch", return_value=None) as driver,
                      patch("studio.setup.models.verify", return_value=cached),
                      patch("studio.setup.models.prepare") as download,
                      patch.object(window.sound, "activate") as voice,
                      patch.object(window, "begin") as begin):
                    window.setup_components()
                    self.assertEqual(download.call_count, int(not cached))
                    self.assertTrue(all(c.kwargs.get("offline") for c in driver.call_args_list))
                    self.assertTrue(window.prefs.value(TERMS_KEY, type=bool))
                    self.assertFalse(window.prefs.contains(VOICE_KEY))
                    self.assertFalse(window.prefs.contains(RESUME_KEY))
                    self.assertFalse(window.prefs.contains(PREVIEW_KEY))
                    self.assertEqual(window.mode, mode)
                    window.set_photo(photo)
                    begin.assert_not_called()
                    self.assertEqual(window.play.objectName(), "primary")
                    self.assertEqual(window.send.objectName(), "quiet")
                    with patch.object(window, "setup_components") as reopened:
                        window.play.click()
                        begin.assert_called_once_with(False)
                        reopened.assert_not_called()
                    voice.assert_not_called()

    def test_full_setup_with_only_face_missing_keeps_call_mode_on_resume(self):
        self.studio.prefs.setValue(RESUME_KEY, True)
        with (patch("studio.setup.has_local_voice", return_value=True),
              patch("studio.setup.models.prepare") as download):
            dialog = self.make(obs=True, cable=True)
            self.assertEqual(dialog.selected(), {"face"})
            self.assertNotIn("预览", dialog.start.text())
            dialog.start.click()
            until(lambda: not dialog.job)
            download.assert_called_once()
        self.assertEqual(dialog.result(), QDialog.Accepted)
        self.assertFalse(dialog.prefs.contains(PREVIEW_KEY))
        self.assertFalse(dialog.prefs.contains(RESUME_KEY))

    def test_preview_requires_visible_terms_and_never_downloads_cached_model(self):
        d = self.make()
        d.receive("face", "cached", "")
        d.refresh()
        with patch.object(d, "run_tasks") as run:
            d.terms.hide()
            d.try_face.click()
            self.assertTrue(d.isVisible())
            self.assertFalse(d.prefs.contains(TERMS_KEY))
            d.try_face.click()
            self.assertEqual(d.result(), Setup.LOCAL_PREVIEW)
            run.assert_not_called()

    def test_preview_error_retry_stays_face_only_and_voice_mode_hides_shortcut(self):
        d = self.make()
        switch_mode(d, VOICE)
        self.assertFalse(d.try_face.isVisible())
        switch_mode(d, FACE)
        with (patch("studio.setup.models.prepare", side_effect=[OSError("离线"), None]) as download,
              patch("studio.setup.drivers.fetch") as driver):
            d.try_face.click()
            until(lambda: not d.job)
            self.assertTrue(d.isVisible())
            self.assertEqual(d.selected(), {"face"})
            self.assertIn("离线", d.note.text())
            d.start.click()
            until(lambda: not d.job)
            self.assertEqual(d.result(), Setup.LOCAL_PREVIEW)
            self.assertEqual(download.call_count, 2)
            driver.assert_not_called()

    def test_preview_error_survives_return_during_and_after_download(self):
        d = self.make()
        started, release = Event(), Event()

        def offline(*_):
            started.set()
            release.wait(2)
            raise OSError("网络已断开")

        with (patch("studio.setup.models.prepare", side_effect=offline) as download,
              patch("studio.setup.drivers.fetch") as installer,
              patch.object(d.sound, "activate") as voice):
            d.try_face.click()
            try:
                until(started.is_set)
                d.check_on_return()
                self.assertTrue(d.scan_pending)
            finally:
                release.set()
            until(lambda: not d.job)
            self.assertIn("网络已断开", d.note.text())
            d.check_on_return()
            until(lambda: not d.job)
            self.assertEqual(d.outcome["face"], "error")
            self.assertIn("网络已断开", d.note.text())
            self.assertIn("重试", d.start.text())
            self.assertEqual(d.selected(), {"face"})
            download.assert_called_once()
            download.side_effect = None
            d.start.click()
            until(lambda: not d.job)
            self.assertEqual(d.result(), Setup.LOCAL_PREVIEW)
            self.assertEqual(download.call_count, 2)
            installer.assert_not_called()
            voice.assert_not_called()

    def test_return_verification_replaces_an_old_preview_error_without_retry(self):
        d = self.make()
        with patch("studio.setup.models.prepare", side_effect=OSError("离线")) as download:
            d.try_face.click()
            until(lambda: not d.job)
            self.assertIn("离线", d.note.text())
            with patch("studio.setup.models.verify", return_value=True):
                d.check_on_return()
                until(lambda: not d.job)
            self.assertEqual(d.result(), Setup.LOCAL_PREVIEW)
            self.assertEqual(d.outcome["face"], "cached")
            download.assert_called_once()

    def test_unavailable_voice_keeps_separate_first_time_face_preview(self):
        sound = self.studio.sound
        sound.ready = sound.activated = True
        sound.samples = []
        d = self.make()
        self.assertEqual(d.mode.currentIndex(), BOTH)
        self.assertEqual(d.start.text(), "去声音页选择音色")
        self.assertTrue(d.try_face.isVisible())
        self.assertTrue(d.terms.isVisible())
        self.assertIn(TERMS, d.terms.text())
        self.assertNotIn(VOICE_TERMS, d.terms.text())
        with (patch("studio.setup.models.prepare") as download,
              patch("studio.setup.drivers.fetch") as installer,
              patch.object(sound, "action") as voice):
            d.terms.hide()
            d.try_face.click()
            download.assert_not_called()
            self.assertFalse(d.prefs.contains(TERMS_KEY))
            d.try_face.click()
            until(lambda: not d.job)
            self.assertEqual(d.result(), Setup.LOCAL_PREVIEW)
            self.assertTrue(d.prefs.value(TERMS_KEY, type=bool))
            self.assertFalse(d.prefs.contains(VOICE_KEY))
            self.assertEqual(self.studio.mode, BOTH)
            download.assert_called_once()
            installer.assert_not_called()
            voice.assert_not_called()

    def test_choosing_voice_does_not_consent_to_the_visible_face_terms(self):
        sound = self.studio.sound
        sound.ready = sound.activated = True
        sound.samples = []
        with patch("studio.setup.models.verify", return_value=True):
            d = self.make()
        self.assertTrue(d.try_face.isVisible() and d.terms.isVisible())
        with patch.object(d, "run_tasks") as work:
            d.start.click()
            self.assertEqual(d.result(), Setup.CHOOSE_VOICE)
            self.assertFalse(d.prefs.contains(TERMS_KEY))
            self.assertFalse(d.prefs.contains(VOICE_KEY))
            work.assert_not_called()

    def interrupted_preview(self):
        d = self.make()
        with patch("studio.setup.models.prepare", side_effect=OSError("离线")):
            d.try_face.click()
            until(lambda: not d.job)
        self.assertTrue(d.prefs.value(PREVIEW_KEY, type=bool))
        # A crash does not run reject(). Reopen the persisted state as a new process would.
        d.hide()
        self.studio.prefs = QSettings(d.prefs.fileName(), QSettings.IniFormat)
        self.assertTrue(should_show_setup(self.studio.prefs))

    def test_restart_continues_preview_without_adding_voice_or_drivers(self):
        self.interrupted_preview()
        with (patch("studio.setup.models.prepare") as download,
              patch("studio.setup.drivers.fetch", return_value=None) as driver,
              patch("studio.setup.has_local_voice") as local_voice,
              patch.object(self.studio.sound, "activate") as voice,
              patch("studio.setup.QDesktopServices.openUrl") as launch):
            d = self.make()
            self.assertEqual(d.selected(), {"face"})
            self.assertEqual(d.start.text(), "继续准备换脸预览")
            download.assert_not_called()
            d.start.click()
            until(lambda: not d.job)
            self.assertEqual(d.result(), Setup.LOCAL_PREVIEW)
            download.assert_called_once()
            driver.assert_not_called()
            drivers.detect.assert_not_called()
            local_voice.assert_not_called()
            voice.assert_not_called()
            launch.assert_not_called()
        self.assertFalse(d.prefs.contains(VOICE_KEY))
        self.assertFalse(d.prefs.contains(RESUME_KEY))
        self.assertFalse(d.prefs.contains(PREVIEW_KEY))
        # Later, opening full setup must reuse existing components and offer only missing ones.
        with (patch("studio.setup.models.verify", return_value=True),
              patch("studio.setup.has_local_voice", return_value=True)):
            full = self.make(obs=True)
            self.assertEqual(full.mode.currentIndex(), BOTH)
            self.assertEqual(full.selected(), {"cable"})

    def test_restart_after_last_preview_file_was_saved(self):
        self.studio.prefs.setValue(MODE_KEY, FACE)
        self.interrupted_preview()
        with (patch("studio.setup.models.verify", return_value=True),
              patch("studio.setup.models.prepare") as prepare,
              patch("studio.setup.drivers.fetch") as fetch,
              patch.object(self.studio.sound, "activate") as voice):
            d = self.make()
            self.assertEqual(d.result(), Setup.LOCAL_PREVIEW)
            self.assertFalse(d.prefs.contains(RESUME_KEY))
            self.assertFalse(d.prefs.contains(PREVIEW_KEY))
            self.assertEqual(d.prefs.value(MODE_KEY, type=int), FACE)
            prepare.assert_not_called()
            fetch.assert_not_called()
            voice.assert_not_called()

    def test_preview_resume_is_cleared_by_explicit_changes(self):
        prefs = self.studio.prefs
        prefs.setValue(TERMS_KEY, True)
        for action in ("cancel", "mode", "customize"):
            with self.subTest(action=action):
                prefs.setValue(RESUME_KEY, True)
                prefs.setValue(PREVIEW_KEY, True)
                prefs.setValue(MODE_KEY, BOTH)
                d = self.make()
                self.assertEqual(d.selected(), {"face"})
                if action == "cancel":
                    d.skip.click()
                elif action == "mode":
                    switch_mode(d, VOICE)
                    self.assertEqual(d.selected(), {"voice", "cable"})
                else:
                    d.customize.click()
                    d.boxes["obs"].click()
                    until(lambda: not d.job)
                    self.assertEqual(d.selected(), {"face", "obs"})
                self.assertFalse(prefs.contains(PREVIEW_KEY))
                self.assertFalse(prefs.contains(RESUME_KEY))
                d.reject()

    def test_old_resume_flag_keeps_normal_setup_scope(self):
        self.studio.prefs.setValue(RESUME_KEY, True)
        d = self.make()
        self.assertEqual(d.selected(), {"face", "voice", "obs", "cable"})
        self.assertFalse(d.preview_only)
        self.assertTrue(d.try_face.isVisible())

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
            self.assertTrue(d.actions["cable"].isHidden())
            self.assertIn("声卡安装包", d.start.text())
            with patch.object(sys, "platform", "darwin"):
                d.start.click()
            launch.assert_called_once()

    def windows_cable_dialog(self):
        self.studio.prefs.setValue(MODE_KEY, VOICE)
        self.enterContext(patch("studio.setup.MAC", False))
        self.enterContext(patch("studio.setup.has_local_voice", return_value=True))
        self.enterContext(patch.object(sys, "platform", "win32"))
        self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network")))
        launch = self.enterContext(patch("studio.setup.QDesktopServices.openUrl", return_value=True))
        package = self.root / "runtime/installers/cable.zip"
        package.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(package, "w") as bundle:
            bundle.writestr("VBCABLE_Setup_x64.exe", b"test installer")
            bundle.writestr("driver.inf", b"test driver")
        info = ("https://example.org/cable.zip", sha256(package.read_bytes()).hexdigest(), package.stat().st_size)
        self.enterContext(patch.dict(drivers._PACKAGES, {("win32", "cable"): info}))
        return self.make(), package, launch

    def test_windows_cable_rescans_only_check_zip_each_click_opens_new_exe(self):
        d, package, launch = self.windows_cable_dialog()
        d.rescan.click()
        until(lambda: not d.job)
        d.app_state(Qt.ApplicationInactive)
        d.app_state(Qt.ApplicationActive)
        until(lambda: not d.resume_scan.isActive() and not d.job)
        self.assertEqual(list(package.parent.iterdir()), [package])
        launch.assert_not_called()
        self.assertIn("声卡安装包", d.start.text())
        d.start.click()
        until(lambda: not d.job)
        launch.assert_called_once()
        first = Path(launch.call_args.args[0].toLocalFile())
        self.assertEqual(first.name, "VBCABLE_Setup_x64.exe")
        self.assertEqual(first.read_bytes(), b"test installer")
        self.assertEqual(d.paths["cable"], package)
        first.write_bytes(b"modified")
        d.actions["cable"].click()
        until(lambda: not d.job)
        self.assertEqual(launch.call_count, 2)
        second = Path(launch.call_args.args[0].toLocalFile())
        self.assertNotEqual(first, second)
        self.assertEqual(second.read_bytes(), b"test installer")

    def test_windows_cable_tampered_after_scan_never_opens(self):
        d, package, launch = self.windows_cable_dialog()
        package.write_bytes(b"other file")
        d.start.click()
        until(lambda: not d.job)
        launch.assert_not_called()
        self.assertEqual(d.outcome["cable"], "error")
        self.assertIn("校验失败", d.note.text())
        self.assertNotIn("cable", d.paths)
        self.assertTrue(d.start.isEnabled())

    def test_windows_cable_cancel_during_unpack_never_launches(self):
        d, package, launch = self.windows_cable_dialog()
        started, release = Event(), Event()
        exe = package.with_name("VBCABLE_Setup_x64.exe")
        exe.write_bytes(b"test installer")

        def delayed(path, cancelled):
            started.set()
            release.wait(2)
            return exe  # Even if the worker finishes just after cancellation.

        with patch.object(drivers, "windows_cable_installer", side_effect=delayed) as unpack:
            d.start.click()
            try:
                until(started.is_set)
                self.assertFalse(d.actions["cable"].isEnabled())
                self.assertFalse(d.start.isEnabled())
                d.skip.click()
            finally:
                release.set()
            until(lambda: not d.job)
            unpack.assert_called_once()
        launch.assert_not_called()
        self.assertFalse(d.isVisible())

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

    def check_mode(self, mode, expected):
        d = self.make()
        switch_mode(d, mode)
        self.assertEqual(d.selected(), expected)
        self.assertEqual({k for k, row in d.rows.items() if row.isVisible()}, expected)
        self.assertFalse(any(c.isVisible() for c in d.boxes.values()))
        if d.audio_driver:
            self.assertTrue(d.audio_driver.isHidden())
        packages = self.root / "verified"
        packages.touch()
        sound = self.studio.sound
        sound.ready = True
        d.prefs.setValue(TERMS_KEY, True)
        d.prefs.setValue(VOICE_KEY, True)
        with (
            patch("studio.setup.drivers.fetch", return_value=packages) as fetch,
            patch("studio.setup.models.prepare") as face,
            patch.object(sound, "activate") as voice,
            patch.object(sound, "current_model", return_value="local"),
            patch("studio.setup.QDesktopServices.openUrl") as launch,
        ):
            d.start.click()
            until(lambda: not d.job and not d.pending_voice)
            self.assertEqual(voice.call_count, int("voice" in expected))
            self.assertEqual(face.call_count, int("face" in expected))
            cable = "vbmac" if sys.platform == "darwin" else "cable"
            actual = [call.args[0] for call in fetch.call_args_list]
            self.assertCountEqual(actual, [cable if k == "cable" else k for k in expected & {"obs", "cable"}])
            launch.assert_not_called()
            self.assertNotIn("主界面", d.start.text())

    def test_combined_mode_prepares_both_routes(self):
        self.check_mode(BOTH, {"face", "voice", "obs", "cable"})

    def test_face_mode_never_starts_voice(self):
        self.check_mode(FACE, {"face", "obs"})

    def test_voice_mode_does_not_prepare_video(self):
        self.check_mode(VOICE, {"voice", "cable"})

    def test_device_enumeration_skips_the_other_route(self):
        for platform, audio_name, device in (
            ("darwin", "_mac_audio", "VB-Cable"),
            ("win32", "_windows_audio", "CABLE Input (VB-Audio Virtual Cable)"),
        ):
            with (
                self.subTest(platform=platform),
                patch.object(sys, "platform", platform),
                patch.object(drivers, "_cameras", return_value=["OBS Virtual Camera"]) as video,
                patch.object(drivers, audio_name, return_value=[device]) as audio,
            ):
                self.assertEqual(drivers.detect(("cable",)), {"cable": True})
                video.assert_not_called()
                audio.assert_called_once()
                self.assertEqual(drivers.detect(("obs",)), {"obs": True})
                video.assert_called_once()
                audio.assert_called_once()
                self.assertEqual(drivers.detect(), {"obs": True, "cable": True})

    def test_only_selected_route_inspects_installers_and_models(self):
        self.studio.prefs.setValue(MODE_KEY, VOICE)
        with (
            patch("studio.setup.models.verify", return_value=False) as verify,
            patch("studio.setup.drivers.fetch", return_value=None) as fetch,
            patch("studio.setup.has_local_voice", return_value=False) as voice,
        ):
            d = self.make()
            d.rescan.click()
            until(lambda: not d.job)
            self.assertEqual(set(d.outcome), {"cable", "voice"})
            self.assertEqual(drivers.detect.call_args.args[0], ("cable",))
            self.assertEqual(self.installation.call_args.args[0], ("cable",))
            cable = "vbmac" if sys.platform == "darwin" else "cable"
            self.assertEqual([call.args[0] for call in fetch.call_args_list], [cable, cable])
            verify.assert_not_called()
            voice.reset_mock()
            fetch.reset_mock()
            switch_mode(d, FACE)
            voice.assert_not_called()
            self.assertEqual(drivers.detect.call_args.args[0], ("obs",))
            self.assertEqual(self.installation.call_args.args[0], ("obs",))
            self.assertEqual(verify.call_count, len(FILES))
            fetch.assert_called_once()
            self.assertEqual(fetch.call_args.args[0], "obs")
            self.assertTrue(fetch.call_args.kwargs["offline"])
            drivers.detect.return_value = {"obs": True, "cable": True}
            switch_mode(d, BOTH)
            self.assertEqual(drivers.detect.call_args.args[0], ("obs", "cable"))
            self.assertEqual(d.selected(), {"face", "voice"})
            self.assertIn("2 / 4", d.summary_title.text())
            self.assertFalse(self.studio.sound.activated)

    def test_switch_during_scan_rechecks_last_mode_and_abandons_old_work(self):
        started, release = Event(), Event()

        def detect(keys):
            if len(keys) == 2:
                started.set()
                release.wait(2)
                return {}
            return {"cable": True}

        with (
            patch("studio.setup.drivers.detect", side_effect=detect) as check,
            patch("studio.setup.drivers.fetch") as installer,
            patch("studio.setup.models.verify") as verify,
        ):
            self.dialog = d = Setup(self.studio)
            d.show()
            try:
                until(started.is_set)
                self.assertTrue(d.mode.isEnabled())
                self.assertFalse(d.start.isEnabled())
                d.mode.group.button(FACE).click()
                d.mode.group.button(VOICE).click()
            finally:
                release.set()
            until(lambda: not d.job)
            self.assertEqual([call.args[0] for call in check.call_args_list], [("obs", "cable"), ("cable",)])
            self.assertEqual(d.selected(), {"voice"})
            self.assertIn("1 / 2", d.summary_title.text())
            self.assertNotIn(TERMS, d.terms.text())
            installer.assert_not_called()
            verify.assert_not_called()

    def test_custom_skip_and_mode_persistence(self):
        d = self.make()
        switch_mode(d, FACE)
        d.customize.click()
        self.assertTrue(d.boxes["obs"].isVisible())
        d.boxes["obs"].click()
        d.customize.click()
        self.assertEqual(d.selected(), {"face"})
        self.assertIn("跳过", d.states["obs"].text())
        self.assertEqual(d.prefs.value(MODE_KEY, type=int), FACE)
        d.reject()
        new = self.make()
        self.assertEqual(new.mode.currentIndex(), FACE)
        self.assertEqual(new.selected(), {"face", "obs"})

    def test_retry_only_failed_then_require_explicit_install_and_rescan(self):
        d = self.make()
        switch_mode(d, FACE)
        d.prefs.setValue(TERMS_KEY, True)
        package = self.root / "verified"
        package.touch()
        with (
            patch("studio.setup.drivers.fetch", side_effect=[OSError("network"), package]),
            patch("studio.setup.models.prepare") as prepare,
            patch("studio.setup.QDesktopServices.openUrl", return_value=True) as launch,
        ):
            d.start.click()
            until(lambda: not d.job)
            self.assertEqual(d.selected(), {"obs"})
            self.assertIn("network", d.note.text())
            d.start.click()
            until(lambda: not d.job)
            prepare.assert_called_once()
            self.assertEqual(d.outcome["obs"], "installer")
            self.assertIn("安装包", d.start.text())
            launch.assert_not_called()
            d.start.click()
            launch.assert_called_once()
            self.assertTrue(d.rescan.isVisible())
            self.assertEqual(d.rescan.text(), "重新检测")
        with (
            patch("studio.setup.drivers.detect", return_value={"obs": True}),
            patch("studio.setup.models.verify", return_value=True),
        ):
            d.rescan.click()
            until(lambda: not d.job)
            self.assertEqual(d.outcome["obs"], "detected")
            self.assertEqual(d.start.text(), "进入主界面")

    def test_installed_obs_opens_only_on_click_and_refreshes_after_activation(self):
        obs = self.root / "OBS.app"
        self.installation.return_value = {"obs": obs, "cable": True}
        with (
            patch("studio.setup.drivers.fetch") as fetch,
            patch("studio.setup.QDesktopServices.openUrl", return_value=True) as launch,
        ):
            d = self.make(cable=True)
            self.assertEqual(d.outcome["obs"], "installed")
            self.assertEqual(d.outcome["cable"], "detected")
            self.assertNotIn("obs", d.selected())
            self.assertIn("启动虚拟摄像头", d.note.text())
            self.assertEqual(d.actions["obs"].text(), "打开 OBS")
            launch.assert_not_called()
            d.actions["obs"].click()
            launch.assert_called_once()
            self.assertEqual(Path(launch.call_args.args[0].toLocalFile()), obs)
            self.assertIn("启动虚拟摄像头", d.note.text())
            with patch("studio.setup.drivers.detect", return_value={"obs": True, "cable": True}) as detect:
                d.app_state(Qt.ApplicationInactive)
                d.app_state(Qt.ApplicationActive)
                d.app_state(Qt.ApplicationActive)
                until(lambda: not d.job and d.outcome.get("obs") == "detected")
                detect.assert_called_once()
            fetch.assert_not_called()
            self.assertTrue(d.actions["obs"].isHidden())
            self.assertTrue(d.rescan.isVisible())

    def test_installed_audio_waits_for_restart_without_repeat_download(self):
        self.installation.return_value = {"cable": True}
        self.studio.prefs.setValue(MODE_KEY, VOICE)
        with patch("studio.setup.has_local_voice", return_value=True), patch("studio.setup.drivers.fetch") as fetch:
            d = self.make(obs=True)
            self.assertEqual(d.outcome["cable"], "installed")
            self.assertNotIn("cable", d.selected())
            self.assertIn("重启电脑", d.note.text())
            self.assertTrue(d.actions["cable"].isHidden())
            fetch.assert_not_called()
            with patch("studio.setup.drivers.detect", return_value={"obs": True, "cable": True}) as detect:
                d.rescan.click()
                self.assertIn("正在检测", d.checked.text())
                self.assertEqual(d.rescan.text(), "重新检测")
                self.assertFalse(d.rescan.isEnabled())
                d.scan()
                until(lambda: not d.job)
                detect.assert_called_once()
                self.assertEqual(d.start.text(), "进入主界面")
                self.assertIn("上次检测", d.checked.text())
                self.assertTrue(d.rescan.isEnabled())

    def test_installation_between_scan_and_download_prevents_redownload(self):
        d = self.make(cable=True)
        switch_mode(d, FACE)
        d.boxes["face"].setChecked(False)
        self.installation.return_value = {"obs": self.root / "OBS.app"}
        with patch("studio.setup.drivers.fetch") as fetch:
            d.start.click()
            until(lambda: not d.job)
            fetch.assert_not_called()
            self.assertEqual(d.outcome["obs"], "installed")
            self.assertEqual(d.start.text(), "打开 OBS")

    def test_cached_voice_preserves_local_choice_without_network_or_engine(self):
        folder = self.root / "runtime/voice"
        for item in ("macos-arm64/vcclient-server", "data/shared/hubert_base.pt", "data/shared/astraf0.pt",
                     "data/models/tone/meta.json", "data/models/tone/voice.pth"):
            path = folder / item
            voice_file(path)
        self.studio.prefs.setValue(MODE_KEY, VOICE)
        with (
            patch("studio.voice.system_tag", return_value="macos-arm64"),
            patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network")),
        ):
            d = self.make(cable=True)
            self.assertEqual(d.outcome["voice"], "local")
            self.assertEqual(d.start.text(), "进入主界面")
            self.assertFalse(self.studio.sound.activated)
            path.unlink()
            self.assertFalse(has_local_voice(self.root))
            d.rescan.click()
            until(lambda: not d.job)
            self.assertEqual(d.selected(), {"voice"})

    def test_missing_previously_selected_tone_prevents_automatic_replacement(self):
        d = self.make(cable=True)
        sound = self.studio.sound
        sound.ready = True
        sound.samples = [{"id": SAMPLE, "terms_url": VOICE_TERMS}]
        d.prefs.setValue(VOICE_KEY, True)
        with patch.object(sound, "missing_model", return_value=True), patch.object(sound, "action") as action:
            d.voice_step()
            action.assert_not_called()
            self.assertEqual(d.outcome["voice"], "choose")
            self.assertIn("重新选择", d.note.text())
            self.assertEqual(d.start.text(), "去声音页选择音色")

    def test_choose_voice_button_opens_working_sound_page_without_starting_media(self):
        sound = self.studio.sound
        self.studio.prefs.setValue("model", "old")
        self.studio.prefs.setValue(TERMS_KEY, True)
        sound.ready = sound.activated = True
        sound.update_list({"inputs": [], "outputs": [], "models": [{"id": "alternative"}], "samples": []})
        self.assertTrue(sound.missing_model())
        # Drive the real modal dialog and its main-window continuation.
        clicked = []
        timer = QTimer()
        deadline = time.monotonic() + 4

        def choose():
            wizard = self.studio.findChild(Setup)
            if not wizard:
                return
            if time.monotonic() > deadline:
                timer.stop()
                wizard.reject()
            elif not clicked and not wizard.job and wizard.start.text() == "去声音页选择音色":
                clicked.append(wizard.start.isEnabled())
                QTest.mouseClick(wizard.start, Qt.LeftButton)

        timer.timeout.connect(choose)
        self.enterContext(patch("studio.setup.drivers.detect", return_value={"obs": True, "cable": True}))
        with (
            patch("studio.setup.models.verify", return_value=True),
            patch("studio.window.request_access") as access,
            patch.object(sound, "action") as action,
        ):
            timer.start(20)
            try:
                self.studio.setup_btn.click()
            finally:
                timer.stop()
            self.assertEqual(clicked, [True])
            self.assertEqual(self.studio.mode, BOTH)
            self.assertIs(self.studio.stack.currentWidget(), sound)
            self.assertTrue(self.studio.tabs[1].isChecked())
            self.assertTrue(sound.models.isVisible() and sound.models.isEnabled())
            self.assertTrue(sound.importer.isEnabled())
            self.assertTrue(sound.missing_model())
            QTest.keyClick(sound.models, Qt.Key_Down)
            self.assertEqual(sound.current_model(), "alternative")
            d = self.make(obs=True, cable=True)
            self.assertEqual(d.outcome["voice"], "ready")
            self.assertEqual(d.start.text(), "进入主界面")
            self.assertFalse(d.prefs.contains(VOICE_KEY))
            action.assert_not_called()
            access.assert_not_called()
            self.assertIsNone(self.studio.video)

    def test_changed_terms_keep_installer_progress_and_never_retry_sample(self):
        prefs = self.studio.prefs
        prefs.setValue(MODE_KEY, VOICE)
        prefs.setValue(RESUME_KEY, True)
        sound = self.studio.sound
        sound.ready = True
        sound.samples = [{"id": SAMPLE, "terms_url": "https://invalid.example/changed"}]
        with (
            patch("studio.setup.drivers.fetch", return_value=self.root / "installer") as fetch,
            patch.object(sound, "action") as action,
        ):
            d = self.make()
            d.check_on_return()
            until(lambda: not d.job)
            self.assertTrue(d.actions["cable"].isVisible())
            self.assertEqual(d.start.text(), "去声音页选择音色")
            self.assertTrue(d.terms.isHidden())
            d.start.click()
            self.assertEqual(d.result(), Setup.CHOOSE_VOICE)
            self.assertTrue(prefs.value(RESUME_KEY, type=bool))
            self.assertFalse(prefs.contains(VOICE_KEY))
            self.assertTrue(all(call.kwargs["offline"] for call in fetch.call_args_list))
            action.assert_not_called()

    def test_voice_network_failure_still_retries(self):
        self.studio.prefs.setValue(MODE_KEY, VOICE)
        d = self.make(cable=True)
        d.sample_requested = True
        d.sound.ready = True
        d.sound.samples = [{"id": SAMPLE, "terms_url": VOICE_TERMS}]
        d.sound.fail_note = "网络异常"
        d.voice_step()
        self.assertEqual(d.outcome["voice"], "error")
        self.assertIn("重试", d.start.text())
        self.assertIn("网络异常", d.note.text())

    def test_sample_disappearing_during_a_download_redirects_after_recheck(self):
        self.studio.prefs.setValue(MODE_KEY, VOICE)
        d = self.make(cable=True)
        d.sample_requested = True
        d.sound.ready = True
        d.sound.samples = []
        d.sound.fail_note = "音色已从列表移除。请刷新后重新选择。"
        d.voice_step()
        self.assertEqual(d.outcome["voice"], "choose")
        d.check_on_return()
        until(lambda: not d.job)
        self.assertEqual(d.start.text(), "去声音页选择音色")

    def test_stop_during_shared_voice_preparation_reaches_the_audio_worker(self):
        self.studio.prefs.setValue(MODE_KEY, VOICE)
        d = self.make(cable=True)
        d.sound.activated = True
        with patch.object(d.sound.worker, "post") as post:
            d.start.click()
            until(lambda: not d.job)
            self.assertTrue(d.pending_voice)
            self.assertFalse(d.mode.isEnabled())
            self.assertIsNone(d.sound.wanted_sample)
            self.assertEqual(d.skip.text(), "停止准备")
            d.skip.click()
            self.assertEqual([call.args[0] for call in post.call_args_list], ["refresh", "cancel_preparation"])
            self.assertFalse(d.isVisible())
            self.assertFalse(d.pulse.isActive())
            self.assertFalse(d.prefs.contains(RESUME_KEY))

    def test_sample_finishes_once_and_is_recognized_on_rescan(self):
        d = self.make(cable=True)
        switch_mode(d, VOICE)
        sound = self.studio.sound
        sound.ready = True
        sample = {"id": SAMPLE, "terms_url": VOICE_TERMS, "name": "Test", "bytes": 100}
        inventory = {"inputs": [], "outputs": [], "samples": [sample], "models": []}
        sound.update_list(inventory)
        d.prefs.setValue(VOICE_KEY, True)
        with patch.object(sound, "activate"), patch.object(sound, "action") as action:
            d.start.click()
            until(lambda: not d.job and sound.wanted_sample == SAMPLE)
            d.voice_step()
            action.assert_called_once_with("download_sample", SAMPLE)
            inventory["models"].append({"id": "local"})
            sample["model_id"] = "local"
            sound.update_list(inventory)
            until(lambda: not d.pending_voice)
            self.assertEqual(d.outcome["voice"], "ready")
            self.assertEqual(d.result(), QDialog.Accepted)
            d = self.make(cable=True)
            self.assertEqual(d.start.text(), "进入主界面")
            action.assert_called_once()

    def test_three_modes_are_visible_and_terms_match_the_selected_features(self):
        d = self.make()
        self.assertLessEqual(d.height(), 625)
        self.assertLessEqual(d.width(), 900)
        self.assertTrue(all(b.isVisible() for b in d.mode.group.buttons()))
        self.assertIn(TERMS, d.terms.text())
        self.assertIn(VOICE_TERMS, d.terms.text())
        self.assertTrue(d.terms.openExternalLinks())
        self.assertEqual(d.start.text(), "同意并准备通话")
        self.assertIn("本机预览只需换脸模型", d.note.text())
        self.assertTrue(d.try_face.isVisible())
        self.assertEqual(d.try_face.parentWidget(), d.start.parentWidget())
        self.assertEqual(d.try_face.geometry().center().y(), d.start.geometry().center().y())
        self.assertLess(d.try_face.geometry().right(), d.start.geometry().left())
        self.assertFalse(d.try_face.autoDefault())
        for btn in (d.demo, d.skip, d.try_face, d.start):
            self.assertGreaterEqual(btn.width(), btn.sizeHint().width())
        switch_mode(d, FACE)
        self.assertTrue(d.demo.isVisible())
        self.assertEqual(d.selected(), {"face", "obs"})
        self.assertIn(TERMS, d.terms.text())
        self.assertNotIn(VOICE_TERMS, d.terms.text())
        switch_mode(d, VOICE)
        self.assertTrue(d.demo.isHidden())
        self.assertEqual(d.selected(), {"voice", "cable"})
        self.assertNotIn(TERMS, d.terms.text())
        self.assertIn(VOICE_TERMS, d.terms.text())
        d.skip.click()
        self.assertFalse(d.prefs.contains(VOICE_KEY))
        self.assertFalse(d.prefs.contains(TERMS_KEY))

    def test_face_only_one_click_no_voice_no_extra_confirmation(self):
        d = self.make(obs=True)
        switch_mode(d, FACE)
        with (patch("studio.setup.models.prepare") as download,
              patch.object(d.sound, "activate") as voice,
              patch("studio.setup.drivers.fetch") as driver):
            d.start.click()
            until(lambda: not d.job and not d.isVisible())
            download.assert_called_once()
            voice.assert_not_called()
            driver.assert_not_called()
        self.assertTrue(d.prefs.value(TERMS_KEY, type=bool))
        self.assertFalse(d.prefs.contains(VOICE_KEY))
        self.assertFalse(d.prefs.contains(RESUME_KEY))
        self.assertEqual(d.result(), QDialog.Accepted)

    def test_cached_face_only_accepts_terms_without_any_work(self):
        self.studio.prefs.setValue(MODE_KEY, FACE)
        with patch("studio.setup.models.verify", return_value=True):
            d = self.make(obs=True)
        self.assertEqual(d.start.text(), "同意并继续")
        with patch.object(d, "run_tasks") as work:
            d.start.click()
            work.assert_not_called()
        self.assertTrue(d.prefs.value(TERMS_KEY, type=bool))
        self.assertEqual(d.result(), QDialog.Accepted)

    def test_cached_models_are_not_all_counted_as_missing(self):
        with patch("studio.setup.models.verify", side_effect=[True, True, False]):
            d = self.make()
        missing = list(FILES.values())[-1][0]
        self.assertIn(f"{missing / 1e6:.0f} MB", d.states["face"].text())
        self.assertEqual(d.remaining_bytes, missing)

    def test_full_part_still_needs_confirmation_but_no_network_or_driver(self):
        payload = b"verified offline"
        models = {"face.onnx": (len(payload), sha256(payload).hexdigest())}
        folder = self.root / "runtime/models"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "face.part").write_bytes(payload)
        with (patch("studio.setup.models.FILES", models),
              patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network"))):
            d = self.make()
            self.assertEqual(d.remaining_bytes, 0)
            self.assertIn("待准备", d.states["face"].text())
            self.assertFalse(d.ready("face"))
            self.assertFalse((folder / "face.onnx").exists())
            self.assertFalse(d.prefs.contains(TERMS_KEY))
            with patch("studio.setup.drivers.fetch") as driver:
                d.try_face.click()
                until(lambda: not d.job)
                driver.assert_not_called()
            self.assertEqual(d.result(), Setup.LOCAL_PREVIEW)
            self.assertEqual((folder / "face.onnx").read_bytes(), payload)

    def test_network_jobs_overlap_without_auto_opening_an_installer(self):
        d = self.make()
        switch_mode(d, FACE)
        driver_started = Event()
        overlap = []

        def face(*_):
            overlap.append(driver_started.wait(2))

        def driver(*_):
            driver_started.set()
            return self.root / "obs"

        with (patch("studio.setup.models.prepare", side_effect=face),
              patch("studio.setup.drivers.fetch", side_effect=driver),
              patch("studio.setup.QDesktopServices.openUrl") as launch):
            d.start.click()
            until(lambda: not d.job)
            self.assertEqual(overlap, [True])
            self.assertTrue(d.isVisible())
            self.assertIn("摄像头安装包", d.start.text())
            self.assertTrue(d.actions["obs"].isHidden())
            self.assertIn("1 / 2", d.summary_title.text())
            launch.assert_not_called()

    def test_resume_after_external_install_and_explicit_skip(self):
        prefs = self.studio.prefs
        self.assertTrue(should_show_setup(prefs))
        prefs.setValue(WIZARD_KEY, True)
        self.assertFalse(should_show_setup(prefs))
        prefs.setValue(MODE_KEY, FACE)
        prefs.setValue(TERMS_KEY, True)
        package = self.root / "obs.dmg"
        package.touch()
        with (patch("studio.setup.models.verify", return_value=True),
              patch("studio.setup.drivers.fetch", return_value=package),
              patch("studio.setup.QDesktopServices.openUrl", return_value=True)):
            d = self.make()
            d.start.click()
            self.assertTrue(should_show_setup(prefs))
            self.assertTrue(d.start.isVisible())
            d.skip.click()
            self.assertFalse(should_show_setup(prefs))
            prefs.setValue(RESUME_KEY, True)
            resumed = self.make(obs=True)
            self.assertEqual(resumed.result(), QDialog.Accepted)
            self.assertFalse(should_show_setup(prefs))

    def test_unchanged_face_models_skip_foreground_rehash_but_removal_invalidates(self):
        folder = self.root / "runtime/models"
        folder.mkdir(parents=True)
        for key in FILES:
            target = folder / Path(key).name
            target.touch()
        with patch("studio.setup.models.verify", return_value=True) as verify:
            d = self.make(obs=True, cable=True)
            verify.reset_mock()
            d.check_on_return()
            until(lambda: not d.job)
            switch_mode(d, VOICE)
            switch_mode(d, FACE)
            verify.assert_not_called()
            target.unlink()
            verify.side_effect = lambda path, *_: path.exists()
            d.check_on_return()
            until(lambda: not d.job)
            self.assertEqual(verify.call_count, len(FILES))
            self.assertEqual(d.outcome["face"], "missing")

    def test_bundled_engine_reuses_existing_voice_without_starting_or_downloading(self):
        folder = self.root / "runtime/voice/data"
        for item in ("shared/hubert_base.pt", "shared/astraf0.pt", "models/tone/meta.json", "models/tone/voice.pth"):
            voice_file(folder / item)
        exe = self.root / "app-engine"
        exe.write_bytes(b"embedded")
        self.studio.prefs.setValue(MODE_KEY, VOICE)
        with (patch("studio.setup.vcclient.system_tag", return_value="macos-arm64"),
              patch("studio.setup.vcclient.bundled_server", return_value=exe),
              patch("studio.voice.system_tag", return_value="macos-arm64"),
              patch("studio.voice.bundled_server", return_value=exe),
              patch.object(self.studio.sound, "activate") as start):
            d = self.make(cable=True)
            self.assertEqual(d.outcome["voice"], "local")
            self.assertEqual(d.selected(), set())
            self.assertFalse(d.terms.isVisible())
            start.assert_not_called()

            exe.write_bytes(b"")
            self.assertFalse(has_local_voice(self.root))
            exe.write_bytes(b"embedded")
            (folder / "shared/astraf0.pt").write_bytes(b"truncated")
            self.assertFalse(has_local_voice(self.root))
            d.rescan.click()
            until(lambda: not d.job)
            self.assertEqual(d.selected(), {"voice"})

    def test_main_window_points_to_the_next_step_without_starting_media(self):
        self.studio.discover = lambda: [("Mock Cam", (0, 0))]
        with (patch("studio.window.Setup") as dialog,
              patch("studio.window.request_access") as access,
              patch.object(self.studio.sound, "refresh_devices") as refresh):
            dialog.return_value.exec.return_value = QDialog.Accepted
            dialog.return_value.skipped = set()
            self.studio.prefs.setValue(MODE_KEY, FACE)
            self.studio.setup_components()
            self.assertIn("测试卡", self.studio.message.text())
            self.studio.camera.setCurrentIndex(0)
            self.studio.setup_components()
            self.assertIn("选择照片", self.studio.message.text())
            self.assertIn("OBS Virtual Camera", self.studio.message.text())
            self.assertTrue(self.studio.prefs.value(WIZARD_KEY, type=bool))
            refresh.assert_not_called()
            self.studio.prefs.setValue(MODE_KEY, VOICE)
            with patch("studio.window.has_local_voice", return_value=True):
                self.studio.setup_components()
                refresh.assert_called_once_with()
                self.assertIn("开启微信变声", self.studio.message.text())
            access.assert_not_called()
            self.assertIsNone(self.studio.video)
            self.assertFalse(self.studio.audio_active)

    def test_confirming_only_face_terms_keeps_unfinished_installer_available(self):
        package = self.root / "obs.dmg"
        package.touch()
        self.studio.prefs.setValue(MODE_KEY, FACE)
        with (patch("studio.setup.models.verify", return_value=True),
              patch("studio.setup.drivers.fetch", return_value=package),
              patch("studio.setup.QDesktopServices.openUrl") as launch):
            d = self.make()
            self.assertEqual(d.start.text(), "同意并继续")
            d.start.click()
            self.assertTrue(d.isVisible())
            self.assertIn("摄像头安装包", d.start.text())
            self.assertTrue(d.terms.isHidden())
            launch.assert_not_called()
            with patch("studio.setup.drivers.detect", return_value={"obs": True}):
                d.rescan.click()
                until(lambda: not d.job)
                self.assertEqual(d.result(), QDialog.Accepted)
                self.assertFalse(d.isVisible())
