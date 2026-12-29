"""Offline tests for Real-ESRGAN lookup, packaging and explicit setup."""

from hashlib import sha256
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from studio import superres as sr


class SuperResolutionPackageTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = b"fixture"
        self.directory = self.root / "runtime/models"
        self.directory.mkdir(parents=True)
        self.model = self.directory / sr.NAME
        self.enterContext(patch.multiple(sr, ROOT=self.root, SIZE=len(self.data),
                                         SHA256=sha256(self.data).hexdigest()))
        self.urlopen = self.enterContext(patch("urllib.request.urlopen"))

    def response(self, data, url="https://test.invalid/model.onnx"):
        response = io.BytesIO(data)
        response.geturl = lambda: url
        self.urlopen.return_value = response

    def test_missing_or_modified_file_is_never_loaded_or_fetched(self):
        self.assertIsNone(sr.find_model(self.directory))
        self.model.write_bytes(self.data)
        self.assertEqual(sr.find_model(self.directory), self.model)
        self.model.write_bytes(b"changed")
        self.assertIsNone(sr.find_model(self.directory))
        self.urlopen.assert_not_called()

    def test_explicit_fetch_reuses_verified_cache_and_bundles_only_sr(self):
        self.response(self.data)
        self.assertEqual(sr.prepare(), self.model)
        (self.directory / "other.onnx").write_bytes(b"other")
        assets = self.root / "assets"
        sr.bundle(assets)
        self.assertEqual(list(assets.iterdir()), [assets / sr.NAME])
        self.assertEqual((assets / sr.NAME).read_bytes(), self.data)
        self.urlopen.assert_called_once()

    def test_bad_download_never_replaces_existing_file(self):
        self.model.write_bytes(b"old")
        for data, url in ((b"changed", sr.URL), (self.data + b"!", sr.URL), (self.data, "http://test.invalid")):
            self.response(data, url)
            with self.assertRaises(ValueError):
                sr.prepare()
            self.assertEqual(list(self.directory.iterdir()), [self.model])
            self.assertEqual(self.model.read_bytes(), b"old")

    def test_windows_installed_app_uses_verified_asset(self):
        (self.root / ".installed").touch()
        self.model.write_bytes(self.data)
        assets = self.root / "assets"
        sr.bundle(assets)
        self.assertEqual(sr.find_model(self.directory), assets / sr.NAME)
        (assets / sr.NAME).write_bytes(b"changed")
        self.assertIsNone(sr.find_model(self.directory))
        self.urlopen.assert_not_called()

    def test_frozen_mac_uses_contents_resources(self):
        contents = self.root / "App.app/Contents"
        self.model.write_bytes(self.data)
        assets = contents / "Resources/assets"
        sr.bundle(assets)
        with patch.object(sys, "frozen", True, create=True), patch.object(sys, "platform", "darwin"), \
                patch.object(sys, "executable", str(contents / "MacOS/App")):
            self.assertEqual(sr.find_model(self.directory), assets / sr.NAME)
            (assets / sr.NAME).unlink()
            self.assertIsNone(sr.find_model(self.directory))
        self.urlopen.assert_not_called()
