"""Offline packaging and fresh-profile checks, with no microphone or network."""

from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from studio import vcclient as vc
from studio import voice


def digest(data):
    return sha256(data).hexdigest()


class VoiceBundleTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(vc, "ROOT", self.root))
        self.request = self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("network")))
        self.assets = self.root / "assets"
        self.cache = self.root / "runtime/voice"
        self.profile = self.root / "profile/runtime/voice"

    def release(self, tag):
        member = vc.ARTIFACTS[tag][2]
        files = {"LICENSE.txt": b"License", "THIRD-PARTY-LICENSES.txt": b"Notices",
                 member: b"Server for " + tag.encode()}
        raw = BytesIO()
        with ZipFile(raw, "w") as archive:
            prefix = f"vcclient-{vc.VERSION}-{tag}/"
            archive.writestr(prefix + "client-ui.exe", b"Not needed")
            for part, data in files.items():
                archive.writestr(prefix + part, data)
        source = raw.getvalue()
        spec = (digest(source), digest(files[member]), member)
        self.enterContext(patch.dict(vc.ARTIFACTS, {tag: spec}))
        self.enterContext(patch.dict(vc._NOTICES, {tag: (digest(b"License"), digest(b"Notices"))}))
        return source, {Path(k).name: v for k, v in files.items()}

    def stage(self, tag):
        _, files = self.release(tag)
        folder = self.cache / tag
        folder.mkdir(parents=True)
        for name, data in files.items():
            (folder / name).write_bytes(data)
        (folder / "private-info.txt").write_bytes(b"never distribute")
        (self.cache / "data").mkdir()
        (self.cache / "data/model.pth").write_bytes(b"local model")
        vc.bundle(self.assets, tag)
        self.assertEqual({p.name: p.read_bytes() for p in (self.assets / "vcclient").iterdir()}, files)

    def test_build_missing_cache_uses_verified_upstream_archive(self):
        tag = "windows-x86_64"
        raw, files = self.release(tag)
        response = BytesIO(raw)
        response.geturl = lambda: "https://release-assets.githubusercontent.com/artifact"
        self.request.side_effect = None
        self.request.return_value = response
        vc.bundle(self.assets, tag)
        self.assertEqual(self.request.call_count, 1)
        self.assertEqual(self.request.call_args.args[0],
                         f"https://github.com/w-okada/voice-changer/releases/download/v.{vc.VERSION}/"
                         f"vcclient-{vc.VERSION}-{tag}.zip")
        self.assertEqual({p.name: p.read_bytes() for p in (self.assets / "vcclient").iterdir()}, files)
        self.assertFalse(self.cache.exists())

    def test_installed_windows_takes_only_one_platform_and_preserves_data(self):
        tag = "windows-x86_64"
        self.stage(tag)
        (self.root / ".installed").touch()
        model = self.profile / "data" / "my-model.pth"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"custom voice")
        self.assertEqual(vc.bundled_server(tag), self.assets / "vcclient/vcclient-server.exe")
        self.assertIsNone(vc.bundled_server("macos-arm64"))
        engine = vc.install_server(self.profile, tag)
        self.assertEqual(engine.read_bytes(), b"Server for windows-x86_64")
        with patch.object(vc.shutil, "copyfile", side_effect=AssertionError("duplicate copy")):
            self.assertEqual(vc.install_server(self.profile, tag), engine)
        self.assertEqual(model.read_bytes(), b"custom voice")
        self.request.assert_not_called()

    def test_frozen_mac_finds_resources_and_can_initialize_offline(self):
        tag = "macos-arm64"
        self.assets = self.root / "Contents/Resources/assets"
        self.stage(tag)
        with patch.object(vc.sys, "frozen", True, create=True), patch.object(vc.sys, "platform", "darwin"), \
                patch.object(vc.sys, "executable", str(self.root / "Contents/MacOS/AI映像")):
            self.assertEqual(vc.bundled_server(tag), self.assets / "vcclient/vcclient-server")
            engine = vc.install_server(self.profile, tag, cached_only=True)
        self.assertEqual(engine.read_bytes(), b"Server for macos-arm64")
        self.assertTrue(os.access(engine, os.X_OK))
        self.assertFalse((self.profile / "data").exists())
        self.request.assert_not_called()

    def test_corrupt_bundle_fails_closed_with_no_partial_replacement(self):
        tag = "windows-x86_64"
        self.stage(tag)
        (self.root / ".installed").touch()
        folder = self.assets / "vcclient"
        extra = folder / "unexpected.txt"
        extra.touch()
        with self.assertRaises(RuntimeError):
            vc.verify_bundle(self.assets, tag)
        extra.unlink()
        for name in ("LICENSE.txt", "THIRD-PARTY-LICENSES.txt", "vcclient-server.exe"):
            with self.subTest(name=name):
                file = folder / name
                original = file.read_bytes()
                file.write_bytes(b"damaged")
                with self.assertRaisesRegex(RuntimeError, "校验失败"):
                    vc.install_server(self.profile, tag)
                self.assertEqual(list((self.profile / tag).iterdir()), [])
                file.write_bytes(original)
        self.request.assert_not_called()

    def test_engine_alone_is_not_enough_for_offline_detection(self):
        tag = "macos-arm64"
        self.stage(tag)
        (self.root / ".installed").touch()
        with patch.object(voice, "system_tag", return_value=tag), \
                patch.object(vc, "_valid", side_effect=AssertionError("no hashing on UI thread")):
            self.assertFalse(voice.can_scan_offline(self.root / "profile"))
            shared = self.profile / "data/shared"
            shared.mkdir(parents=True)
            for name, size in (("hubert_base.pt", 189507909), ("astraf0.pt", 4335412)):
                with (shared / name).open("wb") as file:
                    file.truncate(size)
            self.assertTrue(voice.can_scan_offline(self.root / "profile"))
