"""Installer and device tests. No online downloads, cameras or installation."""

import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
import zipfile

from studio import drivers


def reply(content, declared=None):
    response = io.BytesIO(content)
    response.geturl = lambda: "https://example.org/driver"
    response.headers = {} if declared is None else {"Content-Length": str(declared)}
    return response


def archive(*names):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as f:
        for name in names:
            f.writestr(name, b"test data")
    return buffer.getvalue()


class DeviceDetection(TestCase):
    def test_mac_installation_is_independent_of_virtual_devices(self):
        with (
            patch.object(drivers.sys, "platform", "darwin"),
            patch.object(Path, "is_file", autospec=True, side_effect=lambda path: path.as_posix() == "/Applications/OBS.app/Contents/MacOS/OBS"),
            patch.object(Path, "is_dir", autospec=True, side_effect=lambda path: path.name == "VBCable.driver"),
            patch.object(drivers, "_cameras", return_value=[]),
            patch.object(drivers, "_mac_audio", return_value=[]),
        ):
            self.assertEqual(drivers.installed(), {"obs": Path("/Applications/OBS.app"), "cable": True})
            self.assertEqual(drivers.detect(), {"obs": False, "cable": False})

    def test_windows_default_install_and_driver_store_service(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(drivers.sys, "platform", "win32"),
            patch.object(drivers, "_windows_registered", return_value=(None, True)) as registry,
            patch.dict(drivers.os.environ, {"ProgramFiles": folder, "ProgramW6432": folder, "SystemRoot": folder}),
        ):
            exe = Path(folder) / "obs-studio/bin/64bit/obs64.exe"
            exe.parent.mkdir(parents=True)
            exe.touch()
            self.assertEqual(drivers.installed(), {"obs": exe, "cable": True})
            exe.unlink()
            registry.return_value = (None, False)
            self.assertEqual(drivers.installed(), {"obs": None, "cable": False})

    def test_mac(self):
        with (
            patch.object(drivers.sys, "platform", "darwin"),
            patch.object(drivers, "_cameras", return_value=["OBS Virtual Camera"]),
            patch.object(drivers.subprocess, "check_output") as profiler,
        ):
            profiler.return_value = b'{"SPAudioDataType":[{"_items":[{"_name":"BlackHole 2ch"}]}]}'
            self.assertEqual(drivers.detect(), {"obs": True, "cable": True})
            profiler.return_value = b'{"SPAudioDataType":[{"_items":[{"_name":"VB-Cable"}]}]}'
            self.assertEqual(drivers.detect(), {"obs": True, "cable": True})
            profiler.return_value = b'{"SPAudioDataType":[{"_items":[{"_name":"BlackHole 16ch"}]}]}'
            self.assertEqual(drivers.detect(), {"obs": True, "cable": False})
            profiler.side_effect = OSError("unavailable")
            self.assertEqual(drivers.detect(), {"obs": True, "cable": False})

    def test_windows_output_name(self):
        with (
            patch.object(drivers.sys, "platform", "win32"),
            patch.object(drivers, "_cameras", side_effect=OSError),
            patch.object(drivers, "_windows_audio") as devices,
        ):
            devices.return_value = ["CABLE Output (VB-Audio Virtual Cable)"]
            self.assertEqual(drivers.detect(), {"obs": False, "cable": False})
            devices.return_value = ["CABLE Input (VB-Audio Virtual Cable)"]
            self.assertEqual(drivers.detect(), {"obs": False, "cable": True})


class DownloadTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.progress = Mock()
        self.urlopen = self.enterContext(patch.object(drivers.urllib.request, "urlopen"))
        self.enterContext(patch.object(drivers.sys, "platform", "win32"))

    def package(self, content=b"installer", name="obs.exe"):
        self.urlopen.side_effect = lambda *_a, **_kw: reply(content)
        info = ("https://example.org/" + name, hashlib.sha256(content).hexdigest(), len(content))
        self.enterContext(patch.dict(drivers._PACKAGES, {("win32", "obs"): info}))

    def fetch(self, cancelled=lambda: False):
        return drivers.fetch("obs", self.folder, self.progress, cancelled)

    def test_cache_and_repair(self):
        self.package()
        path = self.fetch()
        self.assertEqual(path.read_bytes(), b"installer")
        self.assertEqual(self.fetch(), path)
        self.urlopen.assert_called_once()
        path.write_bytes(b"corrupted")
        self.assertEqual(self.fetch().read_bytes(), b"installer")
        self.assertEqual(self.urlopen.call_count, 2)

    def test_offline_scan_never_downloads_or_returns_corrupt_cache(self):
        self.package()
        def scan():
            return drivers.fetch("obs", self.folder, self.progress, lambda: False, offline=True)
        self.assertIsNone(scan())
        path = self.folder / "obs.exe"
        path.write_bytes(b"installer")
        self.assertEqual(scan(), path)
        path.write_bytes(b"tampered")
        self.assertIsNone(scan())
        self.urlopen.assert_not_called()

    def test_integrity_retry_and_cleanup(self):
        self.package()
        self.urlopen.side_effect = [reply(b"tampered"), reply(b"tampered")]
        with self.assertRaisesRegex(RuntimeError, "校验失败"):
            self.fetch()
        self.assertEqual(list(self.folder.iterdir()), [])
        self.assertEqual(self.urlopen.call_count, 2)

    def test_declared_and_streamed_limits(self):
        self.package()
        self.urlopen.side_effect = [reply(b"", declared=100), reply(b"data" * 100)]
        with self.assertRaisesRegex(RuntimeError, "超过限制"):
            self.fetch()
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_cancellation_removes_partial(self):
        self.package()
        with self.assertRaises(InterruptedError):
            self.fetch(lambda: self.progress.called)
        self.urlopen.assert_called_once()
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_cable_uses_fresh_checked_archive(self):
        self.package(archive("VBCABLE_Setup_x64.exe", "driver.inf"), "cable.zip")
        path = self.fetch()
        self.assertEqual(path.name, "VBCABLE_Setup_x64.exe")
        self.assertTrue((path.parent / "driver.inf").is_file())
        path.write_bytes(b"modified after extraction")
        fresh = self.fetch()
        self.assertEqual(fresh.read_bytes(), b"test data")
        self.assertNotEqual(fresh, path)
        self.urlopen.assert_called_once()

    def test_unsafe_zip_is_rejected(self):
        self.package(archive("VBCABLE_Setup_x64.exe", "../outside.sys"), "cable.zip")
        with self.assertRaisesRegex(ValueError, "非法"):
            self.fetch()
        self.assertEqual([p.name for p in self.folder.iterdir()], ["cable.zip"])

    def test_mac_cable_picks_apple_silicon_image_only(self):
        old = "VBCable_MACDriver_Pack107.dmg"
        new = "VBCable_MACDriver_Pack108.dmg"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(old, b"Intel only")
            z.writestr(new, bytes(2366044))
        data = buf.getvalue()
        info = ("https://example.org/mac.zip", hashlib.sha256(data).hexdigest(), len(data))
        self.urlopen.return_value = reply(data)
        with (
            patch.object(drivers.sys, "platform", "darwin"),
            patch.dict(drivers._PACKAGES, {("darwin", "vbmac"): info}),
        ):
            dmg = drivers.fetch("vbmac", self.folder, self.progress, lambda: False)
        self.assertEqual(dmg.name, new)
        self.assertEqual(dmg.stat().st_size, 2366044)
        self.assertFalse((self.folder / old).exists())
