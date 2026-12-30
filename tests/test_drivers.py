"""Installer and device tests. No online downloads, cameras or installation."""

import hashlib
import io
import os
from pathlib import Path
import subprocess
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

    def package(self, content=b"installer", name="obs.exe", key="obs"):
        self.urlopen.side_effect = lambda *_a, **_kw: reply(content)
        info = ("https://example.org/" + name, hashlib.sha256(content).hexdigest(), len(content))
        self.enterContext(patch.dict(drivers._PACKAGES, {("win32", key): info}))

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

    def cable(self, *extra):
        self.package(archive("VBCABLE_Setup_x64.exe", "driver.inf", *extra), "cable.zip", "cable")
        return drivers.fetch("cable", self.folder, self.progress, lambda: False)

    def test_cable_scans_never_extract_and_click_uses_fresh_checked_archive(self):
        package = self.cable()
        self.assertEqual(package.name, "cable.zip")
        for _ in range(3):
            self.assertEqual(drivers.fetch("cable", self.folder, self.progress, lambda: False, offline=True),
                             package)
        self.assertEqual(list(self.folder.iterdir()), [package])
        path = drivers.windows_cable_installer(package, lambda: False)
        self.assertEqual(path.name, "VBCABLE_Setup_x64.exe")
        self.assertTrue((path.parent / "driver.inf").is_file())
        path.write_bytes(b"modified after extraction")
        fresh = drivers.windows_cable_installer(package, lambda: False)
        self.assertEqual(fresh.read_bytes(), b"test data")
        self.assertNotEqual(fresh, path)
        self.urlopen.assert_called_once()

    def test_cable_rechecks_content_on_click_and_rejects_old_exe(self):
        package = self.cable()
        old = drivers.windows_cable_installer(package, lambda: False)
        with self.assertRaisesRegex(ValueError, "未找到"):
            drivers.windows_cable_installer(old, lambda: False)
        data = package.read_bytes()
        package.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "校验失败"):
            drivers.windows_cable_installer(package, lambda: False)
        self.assertEqual(set(self.folder.iterdir()), {old.parent, package})
        self.urlopen.assert_called_once()

    def test_cancel_during_cable_extraction_cleans_up(self):
        package = self.cable()
        with self.assertRaises(InterruptedError):
            drivers.windows_cable_installer(package, lambda: any(self.folder.glob("VB-CABLE-*/*")))
        self.assertEqual(list(self.folder.iterdir()), [package])

    def test_unsafe_zip_is_rejected(self):
        package = self.cable("../outside.sys")
        with self.assertRaisesRegex(ValueError, "非法"):
            drivers.windows_cable_installer(package, lambda: False)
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
            patch.object(drivers, "_hdiutil") as command,
        ):
            dmg = drivers.fetch("vbmac", self.folder, self.progress, lambda: False)
        command.assert_not_called()
        self.assertEqual(dmg.name, new)
        self.assertEqual(dmg.stat().st_size, 2366044)
        self.assertFalse((self.folder / old).exists())


class MacCableTests(TestCase):
    """Simulate a private mount without invoking hdiutil, even on a Mac."""

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.image = bytes(2366044)
        self.package = b"test driver"
        self.volume = None
        self.zip = self.folder / "driver.zip"
        with zipfile.ZipFile(self.zip, "w", zipfile.ZIP_DEFLATED) as bundle:
            bundle.writestr("VBCable_MACDriver_Pack108.dmg", self.image)
        digest = hashlib.sha256(self.zip.read_bytes()).hexdigest()
        info = ("https://example.org/driver.zip", digest, self.zip.stat().st_size)
        self.enterContext(patch.object(drivers.sys, "platform", "darwin"))
        self.enterContext(patch.dict(drivers._PACKAGES, {("darwin", "vbmac"): info}))
        self.enterContext(patch.multiple(
            drivers, _VB_MAC_ZIP_SHA=digest, _VB_MAC_DMG_SHA=hashlib.sha256(self.image).hexdigest(),
            _VB_MAC_PKG_SIZE=len(self.package), _VB_MAC_PKG_SHA=hashlib.sha256(self.package).hexdigest(),
        ))
        self.enterContext(patch.object(type(self.folder), "is_mount", autospec=True,
                                       side_effect=lambda p: p == self.volume))
        self.command = self.enterContext(patch.object(drivers, "_hdiutil", side_effect=self.mount))
        self.network = self.enterContext(patch.object(drivers.urllib.request, "urlopen"))

    def mount(self, verb, *args):
        if verb == "attach":
            self.assertEqual(args[:-2], ("-readonly", "-nobrowse", "-noautoopen", "-mountpoint"))
            path, image = args[-2:]
            self.assertEqual(image.read_bytes(), self.image)
            self.assertNotEqual(image.parent, self.folder)
            self.assertEqual(list(path.iterdir()), [])
            if os.name == "posix":
                self.assertEqual(path.parent.stat().st_mode & 0o077, 0)
            self.volume = path
            (path / drivers._VB_MAC_PKG).write_bytes(self.package)
        else:
            self.assertEqual(verb, "detach")
            self.assertEqual(args[-1], self.volume)
            (self.volume / drivers._VB_MAC_PKG).unlink()
            self.volume = None

    def fetch(self, cancelled=lambda: False):
        return drivers.fetch("vbmac", self.folder, lambda text: None, cancelled, offline=True)

    def test_verified_installer_reused_without_archive_and_repaired_from_zip(self):
        result = self.fetch()
        self.assertEqual(result, self.folder / "vb-cable-installer.pkg")
        self.assertEqual(result.read_bytes(), self.package)
        self.assertIsNone(self.volume)
        first_mount = self.command.call_args_list[0].args[-2]
        self.assertFalse(first_mount.parent.exists())
        result.write_bytes(b"bad package")
        self.assertEqual(self.fetch().read_bytes(), self.package)
        self.assertNotEqual(first_mount, self.command.call_args_list[2].args[-2])
        self.zip.unlink()
        self.assertEqual(self.fetch(), result)
        self.assertEqual(self.command.call_count, 4)
        self.network.assert_not_called()

    def test_wrong_image_never_mounted(self):
        with patch.object(drivers, "_VB_MAC_DMG_SHA", "0" * 64), self.assertRaisesRegex(ValueError, "校验失败"):
            self.fetch()
        self.command.assert_not_called()
        self.assertEqual(list(self.folder.iterdir()), [self.zip])

    def test_rejects_modified_package_and_falls_back_to_verified_image(self):
        self.package = b"bad package"
        result = self.fetch()
        self.assertIsNone(self.volume)
        self.assertEqual(result.suffix, ".dmg")
        self.assertEqual(result.read_bytes(), self.image)
        self.assertFalse((self.folder / drivers._VB_MAC_PKG).exists())

    def test_attach_timeout_still_detaches_our_volume_and_falls_back(self):
        def timeout(verb, *args):
            self.mount(verb, *args)
            if verb == "attach":
                raise subprocess.TimeoutExpired("hdiutil", 25)
        self.command.side_effect = timeout
        self.assertEqual(self.fetch().suffix, ".dmg")
        self.assertIsNone(self.volume)
        self.assertEqual(self.command.call_count, 2)

    def test_cancel_after_attach_cleans_mount_without_offering_any_file(self):
        with self.assertRaises(InterruptedError):
            self.fetch(lambda: self.volume is not None)
        self.assertIsNone(self.volume)
        self.assertEqual(list(self.folder.iterdir()), [self.zip])

    def test_busy_mount_is_retried_only_at_our_new_private_path(self):
        def busy(verb, *args):
            if verb == "detach" and "-force" not in args:
                raise subprocess.CalledProcessError(1, "hdiutil")
            self.mount(verb, *args)
        self.command.side_effect = busy
        self.assertEqual(self.fetch().suffix, ".pkg")
        self.assertEqual(self.command.call_count, 3)
        self.assertIsNone(self.volume)
